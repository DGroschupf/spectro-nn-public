"""Trial feasibility for the Optimizer: memory, step time and CUDA health.

Infeasible trials are pruned before or during training and published as Optuna
constraint violations, never as bad objective values.
"""

import gc
import logging

import optuna
import torch

from spectro_nn.application import distributed as dist
from spectro_nn.application.gpu_health import (
    CudaContextLostError,
    CudaErrorKind,
    classify_cuda_error,
    cuda_context_healthy,
)
from spectro_nn.application.trainer import StepTimeBudgetError, Trainer
from spectro_nn.config.experiment import ExperimentConfig, MemoryGuardConfig
from spectro_nn.core.memory_model import LevelFit
from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.optimizers import OptimizerSpec, build_optimizer

logger = logging.getLogger(__name__)


# Trials pruned for being too large for GPU memory are tagged with this
# user_attr (see _preflight_memory_check / _train_trial), so
# _memory_safe_filters_high can tell an infeasible-architecture prune apart
# from a Hyperband performance prune when scanning study history.
_INFEASIBLE_OOM_ATTR = "infeasible_oom"

# Paired with _INFEASIBLE_OOM_ATTR: the failing worker's total GPU memory, so
# an OOM on a small-VRAM machine (e.g. a workstation used to pre-explore the
# space) never clamps a bigger-VRAM machine (e.g. a cluster node) that could
# have fit it. See _memory_safe_filters_high.
_INFEASIBLE_OOM_VRAM_ATTR = "infeasible_oom_vram_gb"

# The full architecture point that OOMed: {"filters", "blocks", "patch",
# "batch"}. Recorded separately from trial.params because patch/batch are absent
# from params whenever the study does not search them, yet they dominate the
# footprint either way.
_INFEASIBLE_OOM_POINT_ATTR = "infeasible_oom_point"

# Axes GPU memory is monotone non-decreasing in, recorded on every OOM-pruned
# trial so _memory_safe_filters_high can compare architectures by dominance
# instead of by a scalar footprint proxy. Activations at UNet level l scale as
# filters * patch**3 / 4**l and parameters as (filters * 2**l)**2, so adding
# depth, width, patch, or batch can only ever add memory — which is the single
# assumption the dominance test needs.
_INFEASIBLE_OOM_AXES = ("filters", "blocks", "patch", "batch")


# Backstop for a sticky GPU failure that neither the message classifier nor
# the health probe recognises: no plausible search space prunes this many
# architectures in a row in pre-flight, so such a streak means the GPU, not
# the sampler. The worker exits and the run_search*.sh restart loop brings up
# a fresh process with a fresh CUDA context.
_MAX_CONSECUTIVE_PREFLIGHT_PRUNES = 50


# Published on every trial the memory guard evaluates. The violation is what
# `trial_constraints` hands Optuna: <= 0 feasible, > 0 GB over budget.
_GUARD_PREDICTED_ATTR = "memory_guard_predicted_gb"
_GUARD_VIOLATION_ATTR = "memory_guard_violation_gb"

# Published on a trial whose training step blew the wall-clock budget. Seconds
# over ``optimization.max_step_seconds``; absent means the trial never tripped
# it, which the constraint reads as feasible.
_SLOW_STEP_VIOLATION_ATTR = "slow_step_violation_s"
_SLOW_STEP_ELAPSED_ATTR = "slow_step_elapsed_s"


def trial_constraints(trial: optuna.trial.FrozenTrial) -> tuple[float, ...]:
    """Optuna ``constraints_func``: every way a trial can be infeasible.

    Two components, both ``<= 0`` when feasible:

    1. GB over the memory guard's budget — the architecture does not fit.
    2. Seconds over ``optimization.max_step_seconds`` — the architecture fits
       but its backward pass is pathologically slow on this CUDA/cuDNN build
       (see ``OptimizationConfig.max_step_seconds`` for the measurement).

    Both are infeasibility, not badness, which is why neither is expressed as a
    poor objective value: TPE ranks constraint-violating trials in a separate
    bucket by their overshoot and never mixes them into the model of the
    objective (``optuna.samplers._tpe.sampler._split_trials``). An
    unbuildable — or unrunnable — architecture has no score, and inventing one
    would corrupt the surface the search is trying to learn.

    Trials predating either guard carry neither attr and report 0.0 on both.
    """
    return (
        float(trial.user_attrs.get(_GUARD_VIOLATION_ATTR, 0.0)),
        float(trial.user_attrs.get(_SLOW_STEP_VIOLATION_ATTR, 0.0)),
    )


def _memory_guard(config: ExperimentConfig) -> MemoryGuardConfig | None:
    """The guard settings, or ``None`` when this config does not carry them.

    An ``isinstance`` check rather than ``getattr``: the guard multiplies
    numbers out of these fields, so a stand-in object that merely *has* the
    attributes would produce a prediction with no meaning behind it. Only a
    real, validated ``MemoryGuardConfig`` is allowed to block a trial.
    """
    guard = getattr(getattr(config, "optimization", None), "memory_guard", None)
    return guard if isinstance(guard, MemoryGuardConfig) else None


def _predicted_peak_gb(config: ExperimentConfig) -> float | None:
    """Peak training allocation the closed form predicts for *config*.

    ``None`` when the guard is off, or when it holds no fit for this trial's
    depth — a depth the probe never fitted cannot be judged, and blocking it on
    an extrapolation would delete a region the study may need.
    """
    guard = _memory_guard(config)
    if guard is None or not guard.enabled or guard.budget_gb is None:
        return None
    model_cfg = getattr(config.model, str(config.model.name), None)
    blocks = getattr(model_cfg, "num_blocks", None)
    filters = getattr(model_cfg, "num_filters", None)
    if blocks is None or filters is None:
        return None
    level = guard.levels.get(int(blocks))
    if level is None:
        return None
    depth, height, width = _probe_patch_shape(config)
    # The fit is in cubic patches; a non-cubic crop enters through its volume,
    # which is the only thing the activation term actually depends on.
    effective_patch = float(depth * height * width) ** (1.0 / 3.0)
    fit = LevelFit(
        param_coef=level.param_coef,
        act_coef=level.act_coef,
        act_base=level.act_base,
        n_points=0,
        max_abs_error_gb=0.0,
        max_rel_error=0.0,
    )
    return fit.peak_gb(
        filters=int(filters),
        patch=effective_patch,
        batch=int(config.training.batch_size),
    )


def _probe_patch_shape(config: ExperimentConfig) -> tuple[int, int, int]:
    """The spatial shape one training step allocates, per crop geometry."""
    cropping = getattr(config, "cropping", None)
    if cropping is not None and cropping.enabled and cropping.strategy != "none":
        shape = getattr(cropping, "memory_patch_size", None)
        # Only a real 3-tuple of positive extents describes an allocation; a
        # config that cannot supply one falls back to the cubic training patch
        # rather than fabricating a shape.
        if (
            isinstance(shape, tuple)
            and len(shape) == 3
            and all(isinstance(n, int) and n > 0 for n in shape)
        ):
            return shape
    edge = int(config.training.patch_size)
    return (edge, edge, edge)


class FeasibilityMixin:
    """Decide whether a sampled trial can run here, and record why not."""

    _consecutive_preflight_prunes: int
    """Pre-flight prunes in a row; past the limit the GPU counts as unusable."""
    _context_lost: CudaContextLostError | None
    """The CUDA failure that stopped the study; ``run`` re-raises it."""

    @staticmethod
    def _trial_device(trial_config: ExperimentConfig) -> torch.device:
        """Return the device a trial runs on, honouring the distributed rank."""
        ctx = dist.get_context()
        if ctx.enabled:
            return ctx.device
        return torch.device(trial_config.runtime.device)

    @staticmethod
    def _current_vram_gb(device: torch.device) -> float | None:
        """Total GPU memory for `device`, or None when it can't be compared.

        Only CUDA reports a queryable hardware ceiling; MPS/CPU workers fall
        back to None, which _memory_safe_filters_high treats as "can't rule
        this out" rather than silently exempting them from the clamp.
        """
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(device).total_memory / 2**30

    @classmethod
    def _tag_infeasible_oom(
        cls,
        trial: optuna.Trial,
        device: torch.device,
        trial_config: ExperimentConfig | None = None,
    ) -> None:
        """Record an OOM prune plus the failing machine's VRAM, for the clamp.

        Also records the full (filters, blocks, patch, batch) point that failed.
        Reading those back off ``trial.params`` is not enough: patch and batch
        are only in ``params`` when the study searches them, yet they dominate
        the footprint either way, so an OOM logged without them would be
        compared against candidates at a different patch size as if the patch
        were equal.
        """
        trial.set_user_attr(_INFEASIBLE_OOM_ATTR, True)
        vram_gb = cls._current_vram_gb(device)
        if vram_gb is not None:
            trial.set_user_attr(_INFEASIBLE_OOM_VRAM_ATTR, vram_gb)
        if trial_config is None:
            return
        model_cfg = getattr(trial_config.model, str(trial_config.model.name), None)
        point = {
            "filters": getattr(model_cfg, "num_filters", None),
            "blocks": getattr(model_cfg, "num_blocks", None),
            "patch": trial_config.training.patch_size,
            "batch": trial_config.training.batch_size,
        }
        if all(value is not None for value in point.values()):
            trial.set_user_attr(_INFEASIBLE_OOM_POINT_ATTR, point)

    @staticmethod
    def _free_cuda_memory() -> None:
        """Release cached GPU memory between trials to limit fragmentation."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _memory_guard_check(
        self,
        trial: optuna.Trial,
        trial_config: ExperimentConfig,
        trial_number: int,
    ) -> None:
        """Skip a trial the closed form already rules out, and say by how much.

        The prediction is recorded on every guarded trial, feasible or not, so
        a finished study carries the memory cost of each architecture next to
        its score — the search doubles as the measurement.
        """
        predicted = _predicted_peak_gb(trial_config)
        if predicted is None:
            return
        guard = _memory_guard(trial_config)
        budget = float(guard.budget_gb) if guard and guard.budget_gb else 0.0
        trial.set_user_attr(_GUARD_PREDICTED_ATTR, float(predicted))
        violation = float(predicted) - budget
        trial.set_user_attr(_GUARD_VIOLATION_ATTR, violation)
        if violation <= 0.0:
            return
        # Same point the dominance clamp reads, so a guarded study and an
        # unguarded one leave the same trail.
        self._tag_infeasible_oom(trial, self._trial_device(trial_config), trial_config)
        logger.info(
            "[trial %d] skipped by memory guard: predicted %.1f GB > budget "
            "%.1f GB (over by %.1f GB). Not scored — recorded as an Optuna "
            "constraint violation.",
            trial_number,
            predicted,
            budget,
            violation,
        )
        raise optuna.exceptions.TrialPruned()

    @staticmethod
    def _tag_slow_step(
        trial: optuna.Trial,
        exc: StepTimeBudgetError,
        trial_number: int,
    ) -> None:
        """Record a step-time overshoot so ``trial_constraints`` can read it.

        The trial is pruned rather than scored: it fits in memory and would
        train correctly, it is simply unrunnable at this speed on this build.
        Publishing the overshoot as a constraint keeps TPE from treating the
        region as merely bad — see ``trial_constraints``.
        """
        trial.set_user_attr(_SLOW_STEP_VIOLATION_ATTR, float(exc.overshoot_s))
        trial.set_user_attr(_SLOW_STEP_ELAPSED_ATTR, float(exc.elapsed_s))
        logger.warning(
            "[trial %d] step %d took %.1f s against a %.1f s budget "
            "(over by %.1f s) — not scored, recorded as an Optuna constraint "
            "violation. The architecture fits in memory; its backward pass is "
            "pathologically slow on this CUDA/cuDNN build.",
            trial_number,
            exc.step,
            exc.elapsed_s,
            exc.budget_s,
            exc.overshoot_s,
        )

    def _preflight_memory_check(
        self,
        trial: optuna.Trial,
        trial_config: ExperimentConfig,
        trial_number: int,
    ) -> None:
        """Prune architectures that cannot fit in GPU memory before training.

        depth x filters is multiplicative — the U-Net bottleneck carries
        ``base_features * 2**depth`` channels (unet3d.py:108) — so a point
        OOMs only on the *joint* of filters, depth, patch, and batch. Learning
        that inside ``Trainer.run`` wastes ~90s of dataloader/worker startup
        per failed trial. Instead build just the model on the sampled config
        and push one dummy batch through forward + backward +
        ``optimizer.step()``. The Adam step is required: Adam allocates its
        exp-avg / exp-avg-sq state (2x the params) on the first step, part of
        the real footprint. An OOM here prunes the trial in ~1-2s, before any
        dataloader spins up; any non-OOM failure propagates unchanged so it is
        still recorded as a real failure.
        """
        device = self._trial_device(trial_config)
        # No GPU memory ceiling to probe on CPU, and building the model there
        # is slow and pointless — let the real training path handle it.
        if device.type != "cuda":
            return

        model: torch.nn.Module | None = None
        optimizer: torch.optim.Optimizer | None = None
        dummy: torch.Tensor | None = None
        prediction: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        try:
            # Build directly on the GPU. `build_model(...).to(device)` first
            # materialises every parameter on the CPU, and a giant sampled arch
            # (e.g. filters=256, depth=7 -> a 256*2**7-channel bottleneck) is
            # tens of GB of CPU tensors before the move. When the subsequent
            # GPU allocation OOMs, that CPU copy is what accumulated across
            # pruned trials (host RAM climbed 65 -> 339 GB while every trial was
            # pruned in pre-flight and never loaded any data). Allocating under
            # the device context never creates the CPU copy at all.
            with torch.device(device):
                model = build_model(
                    trial_config.model,
                    patch_size=trial_config.training.patch_size,
                )
            optimizer = build_optimizer(
                model,
                OptimizerSpec(
                    learning_rate=trial_config.training.learning_rate,
                    name=trial_config.training.optimizer_type,
                    weight_decay=trial_config.training.weight_decay,
                    skip_norm_and_bias=(
                        trial_config.training.weight_decay_skip_norm_and_bias
                    ),
                ),
            )

            # The probe must allocate what TRAINING will allocate, and under
            # cropping.patch_geometry='z_slider' that is not a cube: the crop
            # keeps the volume's full in-plane extent and slides only in z, so
            # a cubic dummy at z=160 would ask for 4.1 Mvox against a real
            # 6.7 Mvox and wave through trials that OOM once data arrives.
            # memory_patch_size is the cost-side view (never -1) — see
            # CroppingConfig.
            depth, height, width = _probe_patch_shape(trial_config)
            dummy = torch.randn(
                trial_config.training.batch_size,
                trial_config.model.in_channels,
                depth,
                height,
                width,
                device=device,
            )

            use_amp = trial_config.training.use_amp and device.type == "cuda"
            amp_dtype = Trainer._resolve_amp_dtype(trial_config)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                prediction = model(dummy)
                # A synthetic scalar loss stands in for CompositeLoss: the probe
                # only needs the full backward graph + grads, and the composite
                # loss's own tensors are small next to the conv activation stack
                # that dominates the footprint (its organ terms would also need
                # meaningful seg labels the probe cannot fabricate).
                loss = prediction.float().pow(2).mean()
            loss.backward()
            optimizer.step()
            # CUDA kernels are async: an OOM / illegal access in the fwd/bwd
            # above can otherwise surface at some *later* op as an uncatchable
            # SIGSEGV (seen: probe crash exit 139) instead of a catchable
            # error. Synchronise here so any such failure is raised inside this
            # try, where it becomes a clean prune rather than a worker crash.
            torch.cuda.synchronize(device)
            # The probe ran end to end, so the context is healthy and the
            # architecture fits: any earlier prune streak was about size, not
            # about the GPU.
            self._consecutive_preflight_prunes = 0
        except RuntimeError as exc:
            # torch.cuda.OutOfMemoryError is a RuntimeError subclass, and so is
            # every driver-level fault, so only the message tells "this arch is
            # too large" (prune) apart from "this GPU is gone" (fatal). See
            # gpu_health.classify_cuda_error.
            kind = classify_cuda_error(exc)
            if kind is CudaErrorKind.UNRELATED:
                # A real code bug — never silently swallowed as a prune.
                raise
            if kind is CudaErrorKind.CONTEXT_LOST:
                raise CudaContextLostError(
                    f"[trial {trial_number}] unrecoverable CUDA failure in "
                    f"pre-flight: {exc}"
                ) from exc
            if kind is CudaErrorKind.HOST_OOM:
                # Host RAM, not GPU capacity — see the note in _train_trial.
                # Must not count toward the consecutive-prune backstop either:
                # a memory-pressured node would otherwise look like a dead GPU.
                logger.error(
                    "[trial %d] HOST ran out of RAM in pre-flight (not the "
                    "GPU) — failing the trial rather than recording an "
                    "architecture-infeasibility point: %s",
                    trial_number,
                    exc,
                )
                raise
            self._consecutive_preflight_prunes += 1
            logger.warning(
                "[trial %d] pre-flight failure (filters/depth/patch/batch too "
                "large) — pruning before training: %s",
                trial_number,
                exc,
            )
            # An OOM message is also what a freshly poisoned context reports,
            # so confirm the GPU still works before accepting this as a prune.
            # Without it a dead GPU prunes every remaining trial in
            # milliseconds and the worker exits 0 with a study full of fakes.
            if not cuda_context_healthy(device):
                raise CudaContextLostError(
                    f"[trial {trial_number}] CUDA context is dead after an "
                    f"apparent OOM: {exc}"
                ) from exc
            if self._consecutive_preflight_prunes > _MAX_CONSECUTIVE_PREFLIGHT_PRUNES:
                raise CudaContextLostError(
                    f"{self._consecutive_preflight_prunes} consecutive "
                    f"pre-flight prunes without a single trial training — "
                    f"treating the GPU as unusable. Last error: {exc}"
                ) from exc
            # Drop the traceback before raising: TrialPruned's __context__ still
            # points at this exception even with `from None`, and its traceback
            # would otherwise keep this frame (and any large tensors it built)
            # reachable until Optuna finishes the prune, defeating the finally's
            # gc.collect().
            exc.__traceback__ = None
            self._tag_infeasible_oom(trial, device, trial_config)
            raise optuna.exceptions.TrialPruned() from None
        finally:
            # Drop every probe allocation before the real training path builds
            # its own model, so the probe never eats into the training budget.
            del model, optimizer, dummy, prediction, loss
            self._free_cuda_memory()

    def _abort_on_context_loss(
        self, trial_obj: optuna.Trial, exc: CudaContextLostError
    ) -> None:
        """Stop the study and remember the fault so ``run`` can re-raise it.

        The Optuna adapter runs the study with ``catch=(Exception,)`` so that
        one bad trial never takes the worker down. That is right for a trial
        failure and wrong for a dead GPU: without an explicit stop, the worker
        would keep pulling trials that can only fail. ``study.stop()`` ends the
        loop after this trial (recorded FAILED, so no orphaned RUNNING trial is
        left in the shared journal) and the stored exception makes ``run``
        exit non-zero, which is what the run_search*.sh restart loop watches
        for — a fresh process gets a fresh CUDA context and resumes the study.
        """
        logger.critical(
            "CUDA context lost — stopping this worker so it can be restarted "
            "with a fresh context: %s",
            exc,
        )
        self._context_lost = exc
        study = getattr(trial_obj, "study", None)
        if study is not None:
            study.stop()
