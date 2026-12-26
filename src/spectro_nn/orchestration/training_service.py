"""Top-level service wiring adapters, trainer, evaluator, and pipeline."""

import logging
from pathlib import Path

import numpy as np
import optuna

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
from spectro_nn.adapters.optuna_adapter import OptunaAdapter
from spectro_nn.application.evaluator import Evaluator
from spectro_nn.application.optimizer import Optimizer
from spectro_nn.application.optimizer_feasibility import trial_constraints
from spectro_nn.application.trainer import Trainer
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.result_metrics import serialize_evaluation_metrics
from spectro_nn.core.results import EvaluationResult, TrainingResult
from spectro_nn.io.model_io import load_checkpoint
from spectro_nn.orchestration.pipeline import TrainingPipeline
from spectro_nn.ports.catalog_port import CatalogPort
from spectro_nn.ports.tracking_port import TrackingPort

logger = logging.getLogger(__name__)


def _derive_model_id(config: ExperimentConfig) -> str:
    """Pick the catalog model id: explicit run_name, else output_dir basename."""
    return config.tracking.run_name or Path(config.data.output_dir).name


def _make_sqlite_adapter(config: ExperimentConfig) -> TrackingPort:
    """Construct the catalog tracking adapter; raises if the workstation/DB fail."""
    from spectro_db.io.paths import current_workstation
    from spectro_nn.adapters.sqlite_catalog_adapter import (
        SqliteCatalogAdapter,
    )
    from spectro_nn.adapters.sqlite_tracking_adapter import (
        SqliteTrackingAdapter,
    )

    machine = current_workstation()
    return SqliteTrackingAdapter(
        SqliteCatalogAdapter(workstation=machine),
        model_id=_derive_model_id(config),
        training_machine=machine,
        allow_overwrite=config.tracking.allow_overwrite,
    )


def _make_catalog_adapter() -> CatalogPort | None:
    """Build a catalog adapter for search-summary logging, or ``None``.

    Defensive like the tracking construction: a missing workstation config
    must never block an optimization run — the on-disk
    ``search_results.json`` remains importable later.
    """
    try:
        from spectro_nn.adapters.sqlite_catalog_adapter import (
            SqliteCatalogAdapter,
        )

        return SqliteCatalogAdapter()
    except Exception as exc:  # noqa: BLE001 - never block the search
        logger.warning(
            "Catalog unavailable (%s); the HP search summary will only be "
            "written to search_results.json.",
            exc,
        )
        return None


class _NullTrackingAdapter:
    """No-op ``TrackingPort`` used when the catalog cannot initialise.

    Keeps training running when the catalog backend is unavailable (e.g.
    ``SPECTRO_WORKSTATION`` unset): every logging call is silently dropped so
    tracking setup never blocks a run. The on-disk ``output_dir`` still holds
    checkpoints/metrics and can be imported into the catalog later.
    """

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        pass

    def set_tags(self, tags: dict[str, str]) -> None:
        pass

    def log_params(self, params: dict[str, str | float | int | bool]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        pass

    def log_artifact(self, local_path: Path, artifact_path: str | None = None) -> None:
        pass

    def log_image(self, image: np.ndarray, artifact_file: str) -> None:
        pass

    def end_run(self) -> None:
        pass


def make_tracking_adapter(config: ExperimentConfig) -> TrackingPort:
    """Build the spectro_db catalog tracking adapter for this run.

    Built defensively: if the catalog cannot initialise (e.g.
    ``SPECTRO_WORKSTATION`` unset), a warning is logged and a no-op tracker is
    returned instead of failing — training is never blocked by tracking setup.
    The run's ``output_dir`` still holds checkpoints/metrics for later import.
    """
    try:
        return _make_sqlite_adapter(config)
    except Exception as exc:  # noqa: BLE001 - never block training
        logger.warning(
            "Catalog tracking disabled for this run (%s); metrics are not "
            "registered. Set SPECTRO_WORKSTATION to enable catalog logging.",
            exc,
        )
        return _NullTrackingAdapter()


def _build_optuna_sampler(config: ExperimentConfig) -> optuna.samplers.BaseSampler:
    """Create a configured Optuna sampler from optimization settings."""
    if config.optimization.multi_objective:
        # TPE/Random are single-objective; NSGA-II drives the Pareto search.
        return optuna.samplers.NSGAIISampler()
    if config.optimization.sampler == "random":
        return optuna.samplers.RandomSampler()
    # constant_liar: while a trial is still RUNNING on another worker, treat
    # its in-progress params as if they'd returned the worst observed value
    # instead of ignoring them. Without this, concurrent SLURM-array workers
    # sharing the JournalStorage study can suggest near-duplicate points
    # because TPE only conditions on COMPLETE trials. No effect for a
    # single-worker run.
    #
    # multivariate: model the joint distribution over params instead of one
    # marginal per param, so TPE can learn interactions (e.g. lr x loss
    # weights) rather than treating every axis as independent.
    # group=True (requires multivariate) keeps a separate marginal group per
    # observed parameter subset, the right handling for this study's many
    # conditional/optional params that appear in only some trials.
    #
    # constraints_func: on when either infeasibility guard is armed. It
    # publishes a trial's overshoot past the VRAM budget AND past the per-step
    # wall-clock budget, which sends infeasible trials to TPE's infeasible
    # bucket — ranked by overshoot, never mixed into the model of the
    # objective. That is what lets the search space stay wide: the bounds no
    # longer have to be shrunk until their worst corner fits, so every axis
    # remains a real axis whose importance can still be read off.
    guards_armed = (
        config.optimization.memory_guard.enabled
        or config.optimization.max_step_seconds > 0.0
    )
    constraints_func = trial_constraints if guards_armed else None
    return optuna.samplers.TPESampler(
        constant_liar=True,
        multivariate=True,
        group=True,
        constraints_func=constraints_func,
    )


def _build_optuna_pruner(
    config: ExperimentConfig,
) -> optuna.pruners.BasePruner | None:
    """Create a configured Optuna pruner from optimization settings."""
    pruner_name = config.optimization.pruner

    # Optuna cannot prune multi-objective studies; force the pruner off.
    if config.optimization.multi_objective:
        if pruner_name != "none":
            logger.warning(
                "pruner=%s ignored: pruning is unsupported for multi-objective "
                "studies. Running without a pruner.",
                pruner_name,
            )
        return None

    if pruner_name == "none":
        return None

    if pruner_name == "hyperband":
        max_resource: int | str = (
            config.optimization.max_resource
            if config.optimization.max_resource is not None
            else "auto"
        )
        return optuna.pruners.HyperbandPruner(
            min_resource=config.optimization.min_resource,
            max_resource=max_resource,
            reduction_factor=config.optimization.reduction_factor,
        )

    if pruner_name == "asha":
        return optuna.pruners.SuccessiveHalvingPruner(
            min_resource=config.optimization.min_resource,
            reduction_factor=config.optimization.reduction_factor,
            min_early_stopping_rate=config.optimization.min_early_stopping_rate,
        )

    return optuna.pruners.MedianPruner()


class TrainingService:
    """Default adapter wiring the full training and evaluation stack.

    Constructs the canonical set of adapters (NIfTI data, catalog tracking,
    Optuna optimisation) and threads them through the application pipeline.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        """Initialise the service from a validated experiment configuration.

        Args:
            config: Fully validated :class:`ExperimentConfig` loaded from YAML.
        """
        data_adapter = NiftiAdapter.from_config(config)
        # Only rank 0 tracks; non-main DDP ranks get a no-op tracker so metrics
        # are logged once, not once per GPU.
        from spectro_nn.application.distributed import (
            is_main_process,
        )

        tracking_adapter = (
            make_tracking_adapter(config)
            if is_main_process()
            else _NullTrackingAdapter()
        )
        self._tracking_adapter = tracking_adapter
        # Evaluator is created first so it can be injected into Trainer
        evaluator = Evaluator(data_port=data_adapter)
        self._evaluator = evaluator
        from spectro_nn.adapters.dataset_inspector import (
            NpzDatasetInspector,
        )

        trainer = Trainer(
            data_port=data_adapter,
            tracking_port=tracking_adapter,
            evaluator=evaluator,
            dataset_check_port=NpzDatasetInspector(),
        )
        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=OptunaAdapter(
                study_name=config.optimization.study_name,
                directions=(
                    ["minimize", "minimize"]
                    if config.optimization.multi_objective
                    else None
                ),
                storage=config.optimization.storage,
                load_if_exists=config.optimization.load_if_exists,
                sampler=_build_optuna_sampler(config),
                pruner=_build_optuna_pruner(config),
            ),
            tracking_port=tracking_adapter,
            catalog_port=_make_catalog_adapter(),
        )
        self._pipeline = TrainingPipeline(
            trainer=trainer,
            evaluator=evaluator,
            optimizer=optimizer,
        )

    def train(self, config: ExperimentConfig, resume: bool = False) -> TrainingResult:
        """Run training through the orchestration pipeline."""
        return self._pipeline.run_training(config, resume=resume)

    def evaluate(self, config: ExperimentConfig) -> EvaluationResult:
        """Run standalone evaluation by loading a configured checkpoint."""
        checkpoint_dir = config.evaluation.checkpoint_dir
        if checkpoint_dir is None:
            checkpoint_dir = config.data.output_dir / "checkpoints"

        checkpoint_name = config.evaluation.checkpoint_name
        if checkpoint_name is None:
            for candidate in ("best_model", "final_model"):
                if (checkpoint_dir / f"{candidate}.pt").exists():
                    checkpoint_name = candidate
                    break
            if checkpoint_name is None:
                pts = sorted(checkpoint_dir.glob("*.pt"))
                if not pts:
                    msg = (
                        f"No .pt checkpoints found in {checkpoint_dir}. "
                        "Set evaluation.checkpoint_dir and "
                        "evaluation.checkpoint_name in config."
                    )
                    raise ValueError(msg)
                checkpoint_name = pts[-1].stem

        model = build_model(config.model, patch_size=config.training.patch_size)
        model = load_checkpoint(
            model,
            load_dir=checkpoint_dir,
            filename=checkpoint_name,
        )
        loss_fn = CompositeLoss(config.losses)

        self._tracking_adapter.start_run(
            run_name=f"eval-{config.model.name}",
            tags={
                "phase": "standalone_evaluation",
                "model": str(config.model.name),
                "checkpoint_name": checkpoint_name,
            },
        )
        try:
            result = self._evaluator.run(
                config,
                split="test",
                model=model,
                loss_fn=loss_fn,
                save_inference=config.evaluation.save_inference_outputs,
            )
            metrics = {"eval_vaa5": result.vaa}
            metrics.update(serialize_evaluation_metrics("eval", result))
            if result.loss_metrics is not None:
                metrics.update(
                    {
                        f"eval/{name}": value
                        for name, value in result.loss_metrics.items()
                    }
                )
            self._tracking_adapter.log_metrics(metrics)
        finally:
            self._tracking_adapter.end_run()

        return result

    def optimize(self, config: ExperimentConfig) -> dict[str, float]:
        """Run optimization through the orchestration pipeline."""
        return self._pipeline.run_optimization(config)
