"""Hyperparameter optimization orchestration with Optuna."""

import copy
import json
import logging
import math
import shutil
from collections.abc import Callable, Mapping
from numbers import Real
from pathlib import Path
from typing import cast

import optuna

from spectro_nn.application.evaluator import Evaluator
from spectro_nn.application.gpu_health import (
    CudaContextLostError,
    CudaErrorKind,
    classify_cuda_error,
    cuda_context_healthy,
)
from spectro_nn.application.optimizer_search_space import SearchSpaceMixin
from spectro_nn.application.trainer import StepTimeBudgetError, Trainer
from spectro_nn.application.trainer_reporting import VALIDATION_TRACE_NAME
from spectro_nn.application.trainer_validation import OBJECTIVE_SELECTION_KEY
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.metrics.objective import (
    DEGENERATE_PENALTY_KEY,
    objective_penalties,
    objective_terms_from_organ_means,
    weights_mapping,
)
from spectro_nn.core.results import EvaluationResult, TrainingResult
from spectro_nn.io.grokking_trace import TRACE_NAME as GROKKING_TRACE_NAME
from spectro_nn.logging_setup import bind_log_context, unbind_log_context
from spectro_nn.ports.catalog_port import CatalogPort
from spectro_nn.ports.optimization_port import OptimizationPort
from spectro_nn.ports.tracking_port import TrackingPort
from spectro_nn.slurm_signals import (
    WorkerShutdownError,
    shutdown_requested,
)

logger = logging.getLogger(__name__)

TRIAL_TRACE_DIR = "trial_traces"
"""Where a trial's per-epoch traces survive the deletion of its output dir:
``<search output_dir>/trial_traces/trial_NNNNN/checkpoints/<trace>``. The
``checkpoints`` level mirrors a run dir, so ``spectro grok`` and the grokking
page read a trial's trace from that folder unchanged."""

_PRESERVED_TRIAL_TRACES = (VALIDATION_TRACE_NAME, GROKKING_TRACE_NAME)


def _trial_value(t: object, multi: bool) -> float | list[float]:
    """Scalar for single-objective, list of objectives for multi-objective."""
    return list(t.values) if multi else t.value


def _preserve_trial_traces(trial_dir: Path) -> None:
    """Copy a trial's per-epoch traces next to the search before it is deleted.

    ``trial_dir`` is ``<search output_dir>/trial_NNNNN``; the traces land in
    ``<search output_dir>/trial_traces/trial_NNNNN/checkpoints/``. Search
    trials never flush their metrics to the catalog, so without this copy a
    trial's term-by-term curves — needed to re-score a study under changed
    objective weights, and to read weight decay as compression or
    underfitting — vanish with the trial dir. Missing traces (a trial pruned
    before its first epoch) are skipped; a failed copy is logged, never
    raised.
    """
    destination = trial_dir.parent / TRIAL_TRACE_DIR / trial_dir.name / "checkpoints"
    for name in _PRESERVED_TRIAL_TRACES:
        source = trial_dir / "checkpoints" / name
        if not source.is_file():
            continue
        try:
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination / name)
        except OSError:
            logger.warning(
                "Could not preserve %s of %s; the trial's curves are lost with "
                "its output dir. The trial itself is unaffected.",
                name,
                trial_dir.name,
                exc_info=True,
            )


def _update_best_metrics(
    best_holder: dict[str, dict[str, float] | None],
    score: float,
    metrics: dict[str, float],
) -> None:
    """Keep the metrics of the lowest-OBJECTIVE trial seen so far.

    The rule used to be "highest VAA wins", which is wrong twice:

    * VAA is one evaluation metric, not the quantity the study minimises, so
      the holder tracked a different trial from the one ``best_params``
      describes -- and :meth:`Optimizer.run` writes both into ONE tracking
      run, pairing one trial's parameters with another trial's numbers to
      describe a model that never existed.
    * It latched. ``compute_vaa`` returns NaN for a cohort with no relevant
      voxels, and ``nan > x`` and ``x > nan`` are both False, so a NaN on the
      FIRST trial froze the holder there for the rest of the study.

    A multi-objective study has no scalar best, so the caller passes the
    objective sum -- the same representative :func:`_rank_key` uses for the
    summary, which keeps the two consistent.
    """
    current = best_holder["metrics"]
    if current is None or score < current.get("objective", float("inf")):
        best_holder["metrics"] = {"objective": float(score), **metrics}


def _rank_key(t: object, multi: bool) -> float:
    """Best-first sort key: the scalar value, or the objective sum.

    A multi-objective study has no single 'best', so the summary picks the
    min-sum trial as a representative operating point; the full Pareto set is
    preserved in ``ranking``.
    """
    return sum(t.values) if multi else t.value


class Optimizer(SearchSpaceMixin):
    """Hyperparameter optimization use-case using Optuna.

    Samples a trial config, trains and validates it through the Trainer, scores
    it on the study objective, and records the study's results.
    """

    def __init__(
        self,
        trainer: Trainer,
        evaluator: Evaluator,
        optimization_port: OptimizationPort,
        tracking_port: TrackingPort,
        catalog_port: "CatalogPort | None" = None,
    ) -> None:
        """Initialise the optimizer with dependencies.

        Args:
            trainer: Training use-case executor.
            evaluator: Evaluation use-case executor.
            optimization_port: Backend for optimization (e.g. Optuna).
            tracking_port: Backend for logging study results.
            catalog_port: Optional catalog to persist the search summary
                (best params + trial ranking) so the UI can display it.
        """
        self._trainer = trainer
        self._evaluator = evaluator
        self._optimization_port = optimization_port
        self._tracking_port = tracking_port
        self._catalog_port = catalog_port
        # Set when a trial hits an unrecoverable CUDA failure. The study is
        # stopped and `run` re-raises it so the worker exits non-zero; see
        # `_abort_on_context_loss`.
        self._context_lost: CudaContextLostError | None = None
        self._consecutive_preflight_prunes = 0

    @staticmethod
    def _cleanup_trial_artifacts(trial_config: ExperimentConfig) -> None:
        """Delete a finished trial's checkpoint dir.

        The final retrain starts from scratch, so no per-trial checkpoint is
        ever reused; removing them at trial end keeps search disk usage flat
        regardless of how many trials run. The per-epoch traces are copied out
        first (:func:`_preserve_trial_traces`) — a few hundred KB per trial,
        and the only record of the trial's curves term by term. Never raises —
        cleanup failure must not fail the trial.
        """
        output_dir = trial_config.data.output_dir
        if isinstance(output_dir, Path) and output_dir.exists():
            _preserve_trial_traces(output_dir)
            shutil.rmtree(output_dir, ignore_errors=True)

    def _write_study_summary(self, config: ExperimentConfig) -> None:
        """Persist a human-readable ranked summary of the search.

        Writes ``search_results.json`` to the base output dir with the best
        params/value and every completed trial sorted best-first.
        """
        study = getattr(self._optimization_port, "study", None)
        if study is None:
            return
        try:
            multi = len(getattr(study, "directions", [None])) > 1
            summary = self._build_study_summary(study, config, multi)
            out = config.data.output_dir / "search_results.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, default=str)
            logger.info("Wrote search summary to %s", out)
            self._log_summary_to_catalog(summary, study)
        except Exception:  # noqa: BLE001 - a summary write must not fail the study
            logger.warning("Failed to write study summary", exc_info=True)

    def _build_study_summary(
        self,
        study: object,
        config: ExperimentConfig,
        multi: bool,
    ) -> dict:
        """Build the ranked search summary dict (best-first over completed trials)."""
        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        completed.sort(key=lambda t: _rank_key(t, multi))
        best = completed[0] if completed else None
        return {
            "study_name": getattr(study, "study_name", config.optimization.study_name),
            "direction": ["minimize", "minimize"] if multi else "minimize",
            "multi_objective": multi,
            "objective_names": (
                ["recovery_penalty", "denoise_penalty"] if multi else None
            ),
            "objective_weights": (config.optimization.objective_weights.model_dump()),
            "n_trials": len(study.trials),
            "n_complete": len(completed),
            "best_value": _trial_value(best, multi) if best is not None else None,
            "best_params": dict(best.params) if best is not None else {},
            "ranking": [
                {
                    "number": t.number,
                    "value": _trial_value(t, multi),
                    "params": t.params,
                }
                for t in completed
            ],
        }

    def _log_summary_to_catalog(self, summary: dict, study: object) -> None:
        """Upsert the search summary as a catalog hyperparameter-search row.

        Best-effort: catalog trouble must never fail the search (the JSON
        summary on disk is the source of truth and can be re-imported).
        """
        if self._catalog_port is None:
            return
        try:
            trials = getattr(study, "trials", [])
            starts = [t.datetime_start for t in trials if t.datetime_start]
            ends = [t.datetime_complete for t in trials if t.datetime_complete]
            duration = (
                int((max(ends) - min(starts)).total_seconds())
                if starts and ends
                else None
            )
            ranking = summary.get("ranking") or []
            multi = bool(summary.get("multi_objective"))
            best_value = summary.get("best_value")
            # The catalog stores a scalar; collapse the Pareto representative's
            # objective vector to its sum for display.
            if multi and isinstance(best_value, list):
                best_value = sum(best_value)
            objective_metric = (
                "Pareto[recovery_penalty, denoise_penalty] (minimize)"
                if multi
                else "weighted recovery + denoise penalty (minimize)"
            )
            self._catalog_port.log_hp_search(
                search_name=str(summary["study_name"]),
                search_config=json.dumps(
                    {"objective_weights": summary.get("objective_weights")}
                ),
                objective_metric=objective_metric,
                n_trials=summary.get("n_trials"),
                best_trial_id=ranking[0]["number"] if ranking else None,
                best_params=summary.get("best_params") or None,
                best_value=best_value,
                search_duration_seconds=duration,
                trials_metadata=ranking or None,
            )
            logger.info(
                "Registered HP search '%s' in the catalog", summary["study_name"]
            )
        except Exception:  # noqa: BLE001 - tracking must not break the search
            logger.warning("Failed to register HP search in catalog", exc_info=True)

    def run(self, config: ExperimentConfig) -> dict[str, float]:
        """Execute hyperparameter optimization.

        Runs an Optuna study that suggests hyperparameters, trains a model
        with those parameters, evaluates it, and optimises the objective
        (e.g. minimizing validation loss or maximising Dice score).

        Args:
            config: Validated experiment configuration. The ``optimization``
                section controls the study (number of trials, etc.).

        Returns:
            Dict of best hyperparameter values found during the study.
        """
        assert config.optimization.enabled, "Optimization is not enabled in config"

        # Mutable holder so the trial callback can record the best metrics seen
        # across trials (the study runs each trial via a separate call).
        best_holder: dict[str, dict[str, float] | None] = {"metrics": None}

        # Run the study; write the summary regardless of how the run ends
        # (timeout, n_trials cap, or exception) so the journal is always
        # summarised even when workers are killed or best_params raises.
        best_params: dict[str, float] = {}
        try:
            best_params = self._optimization_port.optimize(
                lambda trial: self._objective(trial, config, best_holder),
                n_trials=config.optimization.n_trials,
                timeout=config.optimization.timeout_seconds,
            )
        finally:
            self._write_study_summary(config)

        # A lost CUDA context cannot be recovered in-process: surface it as a
        # non-zero exit so the SLURM wrapper relaunches this worker, instead of
        # reporting a "successful" search whose remaining trials all failed on
        # a dead GPU. The summary above is already written, so nothing that the
        # worker did accomplish is lost.
        if self._context_lost is not None:
            raise self._context_lost

        # Log results
        potentially_study = getattr(self._optimization_port, "study", None)
        study_name = (
            potentially_study.study_name
            if potentially_study is not None
            else config.optimization.study_name
        )
        self._tracking_port.start_run(
            run_name=f"optuna-{study_name}",
            tags={"phase": "optimization"},
        )
        params_dict: dict[str, str | float | int | bool] = dict(best_params)
        self._tracking_port.log_params(params_dict)
        best_metrics = best_holder["metrics"]
        if best_metrics:
            self._tracking_port.log_metrics(best_metrics, step=0)
        self._tracking_port.end_run()

        return best_params

    def _make_on_epoch_end(
        self,
        trial_obj: optuna.Trial,
        trial_number: int,
        pruning_enabled: bool,
    ) -> Callable[[int, float], None]:
        """Build the per-epoch pruning/shutdown callback for one trial."""

        def on_epoch_end(step: int, metric: float) -> None:
            if shutdown_requested():
                logger.info(
                    "[trial %d] shutdown requested — recording trial as "
                    "failed at step=%d  metric=%.6f",
                    trial_number,
                    step,
                    metric,
                )
                # Deliberately NOT reported and NOT pruned: an interrupt says
                # nothing about this configuration's quality, and TPE samples
                # from COMPLETE + PRUNED trials. Failing the trial keeps the
                # interruption out of the sampler's model entirely.
                raise WorkerShutdownError(
                    f"trial {trial_number} interrupted by shutdown request "
                    f"at step {step}"
                )
            logger.info(
                "[trial %d] epoch_step=%d  prune_metric=%.6f",
                trial_number,
                step,
                metric,
            )
            if not pruning_enabled:
                return
            trial_obj.report(metric, step=step)
            if trial_obj.should_prune():
                logger.info(
                    "[trial %d] pruned (early stop) at step=%d  metric=%.6f",
                    trial_number,
                    step,
                    metric,
                )
                raise optuna.exceptions.TrialPruned()

        return on_epoch_end

    def _train_trial(
        self,
        trial: optuna.Trial,
        trial_config: ExperimentConfig,
        trial_number: int,
        on_epoch_end: Callable[[int, float], None],
    ) -> TrainingResult:
        """Train one trial, converting a CUDA OOM into a pruned trial.

        A too-large sampled architecture can exhaust GPU memory; treat that as
        a pruned trial (keeping the worker alive) rather than letting the OOM
        crash the whole search worker. A driver-level fault is the opposite
        case — the context is gone for good, so it is raised as
        :class:`CudaContextLostError` and ends the worker instead of quietly
        turning every later trial into a prune or a FAILED trial.
        """
        try:
            return self._trainer.run(trial_config, on_epoch_end=on_epoch_end)
        except RuntimeError as exc:
            kind = classify_cuda_error(exc)
            if kind is CudaErrorKind.UNRELATED:
                raise
            if kind is CudaErrorKind.CONTEXT_LOST:
                raise CudaContextLostError(
                    f"[trial {trial_number}] unrecoverable CUDA failure during "
                    f"training: {exc}"
                ) from exc
            if kind is CudaErrorKind.HOST_OOM:
                # The HOST ran out of RAM. Let it propagate: Optuna records the
                # trial FAILED, which is excluded from the sampler entirely —
                # the policy slurm_signals.py already states for extraneous
                # failures. Pruning it instead put a data point in TPE's
                # `above` bucket for a reason unrelated to the hyperparameters,
                # and _tag_infeasible_oom wrote "this architecture does not fit
                # in GPU memory" into the shared journal for an architecture
                # that fits perfectly — which then drove the permanent filters
                # clamp below.
                logger.error(
                    "[trial %d] HOST ran out of RAM (not the GPU) — failing "
                    "the trial so it is excluded from the sampler, and NOT "
                    "recording an architecture-infeasibility point: %s",
                    trial_number,
                    exc,
                )
                raise
            logger.warning(
                "[trial %d] CUDA OOM — pruning trial and freeing memory",
                trial_number,
            )
            device = self._trial_device(trial_config)
            if not cuda_context_healthy(device):
                raise CudaContextLostError(
                    f"[trial {trial_number}] CUDA context is dead after an "
                    f"apparent OOM during training: {exc}"
                ) from exc
            # Drop the OOM traceback before raising. TrialPruned's __context__
            # still points at this exception even with `from None`, so its
            # traceback would otherwise keep Trainer.run's frames — and the
            # tens-of-GB CacheDataset + autograd graph they hold — reachable
            # until Optuna finishes handling the prune, defeating the finally's
            # gc.collect() and leaking RAM into the next trial.
            exc.__traceback__ = None
            self._tag_infeasible_oom(trial, device, trial_config)
            raise optuna.exceptions.TrialPruned() from None

    def _resolve_eval_result(
        self,
        train_result: TrainingResult,
        trial_config: ExperimentConfig,
    ) -> EvaluationResult:
        """Return validation metrics from the trainer, or a fresh evaluation."""
        eval_result = train_result.val_metrics
        has_numeric_val_metrics = (
            eval_result is not None
            and isinstance(getattr(eval_result, "vaa", None), Real)
            and isinstance(getattr(eval_result, "dice", None), Real)
            and isinstance(getattr(eval_result, "ssim", None), Real)
        )
        if not has_numeric_val_metrics:
            # The objective is a validation quantity. Evaluator.run has no
            # default split for exactly this reason: the held-out test split
            # must never feed a hyperparameter decision.
            eval_result = self._evaluator.run(trial_config, split="val")
        if eval_result is None:
            msg = (
                "Validation metrics are required for optimization objective, "
                "but both Trainer and Evaluator returned no metrics"
            )
            raise RuntimeError(msg)
        return cast(EvaluationResult, eval_result)

    def _compute_penalties(
        self,
        eval_result: EvaluationResult,
        config: ExperimentConfig,
    ) -> tuple[float, float]:
        """Return ``(recovery_penalty, denoise_penalty)`` for a trial.

        Both are the weighted sums ``core.metrics.objective`` defines — the
        same arithmetic the trainer applies to every validation pass, so the
        score a trial finishes with is the axis its checkpoints were selected
        and pruned on. The evaluator supplies ``objective_terms``; a result
        written before that field existed is scored from its cohort organ
        means by the legacy adapter, under the identical weights.

        Every term is an evaluation metric, never a loss component: PVCLoss
        short-circuits a term to exactly 0.0 whenever its weight is <= 0, so
        scoring on ``loss_false_hotspot`` once let a trial that sampled that
        weight to 0 collect the ``false_positive`` term for free.
        """
        weights = weights_mapping(config.optimization.objective_weights)
        terms = getattr(eval_result, "objective_terms", None)
        if not isinstance(terms, Mapping):
            terms = objective_terms_from_organ_means(
                getattr(eval_result, "organ_metrics_mean", None),
                degenerate_case_penalty=weights[DEGENERATE_PENALTY_KEY],
            )
        return objective_penalties(terms, weights)

    def _objective(
        self,
        trial: object,
        config: ExperimentConfig,
        best_holder: dict[str, dict[str, float] | None],
    ) -> float | tuple[float, float]:
        """Optuna objective: suggest params, train, validate, return penalty.

        Returns a scalar penalty in single-objective mode, or a
        ``(recovery_penalty, denoise_penalty)`` tuple when
        ``optimization.multi_objective`` selects a Pareto search. Lower is
        better; a perfect model (RC == 1 everywhere, zero NMAE) scores 0.0.
        """
        trial_obj = cast(optuna.Trial, trial)
        trial_number = int(getattr(trial_obj, "number", -1))
        bind_log_context(trial=trial_number)
        logger.info("[trial %d] started", trial_number)

        trial_config = copy.deepcopy(config)
        # Isolate each trial's checkpoints/artifacts so trials never collide or
        # trip the overwrite guard. Normalisation stats stay in the shared base
        # dir (computed once by the data adapter); this only redirects outputs.
        trial_config.data.output_dir = (
            config.data.output_dir / f"trial_{trial_number:05d}"
        )
        # The catalog records finished models. A trial is not one: its
        # checkpoint is deleted by `_cleanup_trial_artifacts` as soon as the
        # trial ends, so registering it would leave a model row pointing at a
        # file that no longer exists — one per trial, thousands per search.
        # The trial itself stays fully recorded in the Optuna journal, in
        # search_results.json, and in the search's catalog summary row.
        trial_config.tracking.register_model = False
        # Nothing ever reads a trial's resume bundle: `_cleanup_trial_artifacts`
        # deletes the checkpoint dir as soon as the trial ends, and a preempted
        # worker marks its trial PRUNED rather than resuming it, so the bundle
        # is pure write amplification here — ~3x the parameter bytes, every
        # epoch, from every array worker into the same filesystem. `best_model`
        # is unaffected; the objective still reads it.
        trial_config.training.resume_checkpoint_every = 0
        self._suggest_and_apply_search_space(trial_obj, trial_config)
        # Objective uses post-training validation metrics (VAA and RC).
        trial_config.evaluation.val_after_training = True
        trial_config.evaluation.final_test_after_training = False

        # Optuna does not support intermediate reporting / pruning for
        # multi-objective studies; skip both when running a Pareto search.
        pruning_enabled = not config.optimization.multi_objective
        on_epoch_end = self._make_on_epoch_end(trial_obj, trial_number, pruning_enabled)

        # Every trial writes a checkpoint to its own output_dir; delete the
        # trial's artifacts on exit (complete, pruned, or OOM) so search disk
        # usage stays flat, and free GPU memory between trials.
        try:
            # Two gates, cheapest first. The guard is arithmetic on the
            # probe-fitted closed form — microseconds, no GPU touched — and
            # publishes its overshoot as an Optuna constraint so the sampler
            # learns the region is out of bounds without ever scoring it.
            # Pre-flight then catches whatever the model does not describe
            # (an unfitted depth, a drifted allocator) by actually allocating.
            self._memory_guard_check(trial_obj, trial_config, trial_number)
            self._preflight_memory_check(trial_obj, trial_config, trial_number)
            train_result = self._train_trial(
                trial_obj, trial_config, trial_number, on_epoch_end
            )
            eval_result = self._resolve_eval_result(train_result, trial_config)
            recovery_penalty, denoise_penalty = self._compute_penalties(
                eval_result, config
            )

            # Record both penalty groups on every trial, even in single-
            # objective mode: this keeps the recovery/denoise trade-off visible
            # (Pareto scatter, thesis plots) and lets the study be re-ranked
            # under different weights without re-running.
            trial_obj.set_user_attr("recovery_penalty", float(recovery_penalty))
            trial_obj.set_user_attr("denoise_penalty", float(denoise_penalty))
            # Every aggregate term as well, so the journal alone can re-rank
            # the study under other weights — the catalog is not always within
            # reach of the machine that reads the journal.
            objective_terms = getattr(eval_result, "objective_terms", None)
            if isinstance(objective_terms, Mapping):
                trial_obj.set_user_attr(
                    "objective_terms",
                    {name: float(value) for name, value in objective_terms.items()},
                )

            final_eval_objective = recovery_penalty + denoise_penalty
            # The post-training pass on best_model.pt — one raw validation,
            # kept for diagnostics next to the smoothed value scored below.
            trial_obj.set_user_attr("final_eval_objective", float(final_eval_objective))

            # Optuna minimizes these. Multi-objective keeps the groups apart
            # for a Pareto search; single-objective scores the trial on the
            # smoothed selection value whenever that series is the objective.
            if config.optimization.multi_objective:
                objective_value: float | tuple[float, float] = (
                    recovery_penalty,
                    denoise_penalty,
                )
            else:
                objective_value = self._selection_scored_value(
                    train_result, final_eval_objective, trial_number
                )

            _update_best_metrics(
                best_holder,
                sum(objective_value)
                if isinstance(objective_value, tuple)
                else objective_value,
                {
                    "dice": eval_result.dice,
                    "ssim": eval_result.ssim,
                    "vaa": eval_result.vaa,
                    "train_loss": train_result.train_loss,
                },
            )

            logger.info(
                "[trial %d] completed  train_loss=%.6f  val_vaa=%.6f  objective=%s",
                trial_number,
                train_result.train_loss,
                eval_result.vaa,
                objective_value,
            )
            return objective_value
        except StepTimeBudgetError as exc:
            self._tag_slow_step(trial_obj, exc, trial_number)
            raise optuna.exceptions.TrialPruned() from exc
        except CudaContextLostError as exc:
            self._abort_on_context_loss(trial_obj, exc)
            raise
        finally:
            self._cleanup_trial_artifacts(trial_config)
            self._free_cuda_memory()
            unbind_log_context("trial")

    @staticmethod
    def _selection_scored_value(
        train_result: TrainingResult, final_eval_objective: float, trial_number: int
    ) -> float:
        """The single-objective value of a finished trial.

        ``best_model.pt`` is chosen on the MEDIAN of the last
        ``evaluation.selection_smoothing_window`` validation passes, but the
        post-training evaluation of that checkpoint is one raw pass — the very
        number the smoothing exists to distrust. On search_loss_v8b the best
        trial's raw pass read 1.194 against a smoothed minimum of 1.277 while
        every other finished trial sat within 0.013 of its own; scoring the raw
        pass crowned one lucky validation and put the winner's curse back at
        the level of the final ranking.

        When selection ran on ``val/objective`` — the same terms, weights and
        inference as the final score — the trial value is that smoothed
        selection value: exactly the number the pruner ranked the trial on. The
        raw pass stays on the trial as ``final_eval_objective``. Any other
        selection series is a loss, not the objective, so the raw evaluation
        remains the value.
        """
        selection = getattr(train_result, "best_selection_metric", None)
        key = getattr(train_result, "selection_metric_key", None)
        if (
            key == OBJECTIVE_SELECTION_KEY
            and isinstance(selection, Real)
            and math.isfinite(selection)
        ):
            logger.info(
                "[trial %d] value = smoothed selection objective %.6f "
                "(raw post-training pass on best_model.pt: %.6f)",
                trial_number,
                selection,
                final_eval_objective,
            )
            return float(selection)
        return float(final_eval_objective)
