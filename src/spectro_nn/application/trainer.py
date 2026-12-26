"""Training use-case orchestration with data loading, model training, and tracking."""

import gc
import logging
import math
import time
from collections.abc import Callable, Iterable, Sized
from pathlib import Path
from typing import cast

import torch

# MONAI's DataLoader, not torch's: it installs a ``worker_init_fn`` that
# re-seeds every ``Randomizable`` transform per worker from the worker's own
# torch seed, and seeds them from the torch generator when ``num_workers=0``.
# ``Randomizable.R`` is a class-level ``np.random.RandomState`` that a plain
# torch DataLoader copies unchanged into every forked worker, so all workers
# would draw the same crop sequence and none of it would follow
# ``runtime.seed``.
from monai.data.dataloader import DataLoader
from monai.data.utils import pad_list_data_collate
from torch import Tensor, optim
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import (
    Dataset,
    DistributedSampler,
    IterableDataset,
)

from spectro_nn import slurm_signals
from spectro_nn.application import distributed as dist
from spectro_nn.application.evaluator import Evaluator
from spectro_nn.application.trainer_artifacts import RunArtifactsMixin
from spectro_nn.application.trainer_reporting import EpochReportingMixin
from spectro_nn.application.trainer_state import _batch_lesion_map, _model_input
from spectro_nn.application.worker_runtime import (
    configure_dataloader_workers,
    dataloader_worker_init,
)
from spectro_nn.config.experiment import (
    CroppingConfig,
    ExperimentConfig,
    LRScheduler,
    LRSchedulerConfig,
)
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.optimizers import (
    OptimizerSpec,
    build_optimizer,
)
from spectro_nn.core.results import TrainingResult
from spectro_nn.core.schedulers import SchedulerSpec, build_scheduler
from spectro_nn.io.model_io import (
    read_checkpoint_state_dict,
)
from spectro_nn.logging_setup import bind_log_context, unbind_log_context
from spectro_nn.ports.data_port import DataPort
from spectro_nn.ports.dataset_check_port import DatasetCheckPort
from spectro_nn.ports.tracking_port import TrackingPort

logger = logging.getLogger(__name__)


class StepTimeBudgetError(RuntimeError):
    """One training step took longer than ``optimization.max_step_seconds``.

    Raised out of the batch loop so a search can drop the trial after a couple
    of steps instead of after a full epoch. Carries the numbers the caller
    needs to publish the overshoot as an Optuna constraint.

    Not an error in the usual sense: the architecture is fine and fits in
    memory, its backward pass is simply pathological on this CUDA/cuDNN build.
    See ``OptimizationConfig.max_step_seconds`` for the measurement behind it.
    """

    def __init__(self, step: int, elapsed_s: float, budget_s: float) -> None:
        self.step = step
        self.elapsed_s = elapsed_s
        self.budget_s = budget_s
        self.overshoot_s = elapsed_s - budget_s
        super().__init__(
            f"training step {step} took {elapsed_s:.1f} s, over the "
            f"{budget_s:.1f} s budget by {self.overshoot_s:.1f} s"
        )


def _step_time_budget(config: ExperimentConfig) -> tuple[float, int]:
    """``(budget_seconds, warmup_steps)``; a budget of 0.0 means "no limit".

    Enforced only in the single-process path. Under DDP/FSDP a raise on one
    rank while the others sit in a collective is a hang, not a pruned trial —
    and the search launches one GPU per array task anyway, so the guard covers
    the case it was built for.
    """
    optimization = getattr(config, "optimization", None)
    budget = float(getattr(optimization, "max_step_seconds", 0.0) or 0.0)
    if budget <= 0.0 or dist.get_context().enabled:
        return 0.0, 0
    warmup = int(getattr(optimization, "step_time_warmup_steps", 0) or 0)
    return budget, warmup


class _RepeatedEpochDataset(Dataset):
    """Visit every patient ``repeats`` times per epoch, with a fresh crop each.

    Wraps rather than duplicating: index ``i`` maps to ``base[i % len(base)]``,
    so the underlying (possibly cached) dataset is untouched and its
    deterministic prefix is still cached exactly once. Only the random crop
    differs between visits, which is the entire point.

    Deliberately not ``RandCropByPosNegLabeld(num_samples=k)``: that returns k
    crops per item, and ``pad_list_data_collate`` flattens them, so a DataLoader
    asked for ``batch_size`` patients would hand the model ``batch_size * k``
    patches — silently multiplying the very allocation the memory guard prices.
    Repeating at the index level leaves batch semantics exactly as configured.
    """

    def __init__(self, base: Dataset, repeats: int) -> None:
        self._base = base
        self._repeats = max(1, int(repeats))
        self._length = len(cast(Sized, base))

    def __len__(self) -> int:
        return self._length * self._repeats

    def __getitem__(self, index: int) -> object:
        return self._base[index % self._length]


def _repeat_epoch(dataset: object, config: ExperimentConfig) -> object:
    """Apply ``cropping.crops_per_patient``, when it asks for more than one."""
    cropping = getattr(config, "cropping", None)
    # isinstance, not getattr: this multiplies an epoch's length, so only a
    # real validated CroppingConfig is allowed to ask for it. A stand-in that
    # merely has the attribute would silently rescale the training budget.
    if not isinstance(cropping, CroppingConfig):
        return dataset
    repeats = cropping.crops_per_patient
    if repeats <= 1:
        return dataset
    if not isinstance(dataset, Dataset) or isinstance(dataset, IterableDataset):
        return dataset
    if not isinstance(dataset, Sized) or len(dataset) == 0:
        return dataset
    logger.info(
        "Patch %s is %.0f%% of the reference %d patch — visiting each patient "
        "%d times per epoch so epochs hold comparable data across patch sizes.",
        cropping.patch_size,
        100.0
        * math.prod(cropping.memory_patch_size)
        / (cropping.reference_patch_size or 1) ** 3,
        cropping.reference_patch_size or 0,
        repeats,
    )
    return _RepeatedEpochDataset(dataset, repeats)


def _iter_training_batches(
    train_dataset: object,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    sampler: object | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Iterable[dict[str, Tensor]], bool]:
    """Return train batches and whether dataset is non-empty.

    When ``sampler`` is a :class:`DistributedSampler` (DDP), it shards the
    dataset across ranks and owns shuffling, so the DataLoader must be built
    with ``shuffle=False``.

    ``generator`` is what keeps the shuffle independent of everything else in
    the process. Without it ``RandomSampler`` draws its per-epoch permutation
    from ``torch.random.default_generator`` — the same generator MONAI's
    DataLoader rewinds to its initial seed whenever one is constructed with
    ``num_workers=0``. Building the validation loader inside the epoch loop
    therefore froze the training batch order for the rest of the run, with a
    period of exactly ``validate_every_n_epochs``.
    """
    if isinstance(train_dataset, IterableDataset):
        return train_dataset, True

    if isinstance(train_dataset, Dataset):
        if isinstance(train_dataset, Sized) and len(train_dataset) == 0:
            return (), False

        configure_dataloader_workers(num_workers)
        return (
            DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=sampler is None,
                sampler=sampler,
                generator=generator,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=pad_list_data_collate,
                # The loader is iterated once per epoch for hundreds of
                # epochs; without this the worker pool is torn down and
                # respawned (and every NPZ re-opened cold) at each epoch
                # boundary.
                persistent_workers=num_workers > 0,
                worker_init_fn=dataloader_worker_init,
            ),
            True,
        )

    if isinstance(train_dataset, Sized) and len(train_dataset) == 0:
        return (), False

    return cast(Iterable[dict[str, Tensor]], train_dataset), True


class Trainer(EpochReportingMixin, RunArtifactsMixin):
    """Training use-case: orchestrates data loading, model training, and tracking."""

    def __init__(
        self,
        data_port: DataPort,
        tracking_port: TrackingPort,
        evaluator: Evaluator | None = None,
        dataset_check_port: DatasetCheckPort | None = None,
    ) -> None:
        self._data_port = data_port
        self._tracking_port = tracking_port
        self._evaluator = evaluator
        self._dataset_check_port = dataset_check_port
        self._cached_val_dataset = None
        self._cached_fast_val_dataset = None
        self._reference_loss_fn = None
        self._reference_loss_spec = None
        self._warned_reference_loss_lesion_map = False
        self._train_shuffle_generator = None
        self._grokking_trace_failed = False
        self._validation_trace_failed = False
        self._reset_run_state()

    @staticmethod
    def _build_scheduler(
        config: LRSchedulerConfig,
        optimizer: optim.Optimizer,
        num_epochs: int,
    ) -> optim.lr_scheduler.LRScheduler | None:
        """Construct a learning-rate scheduler from config, or return None.

        Adapts the Pydantic config to the plain ``SchedulerSpec`` that
        ``core.schedulers`` takes; the policy table lives there so this layer
        does not grow a branch per scheduler.
        """
        stype = config.scheduler_type
        if not isinstance(stype, LRScheduler):
            return None
        return build_scheduler(
            stype.value,
            optimizer,
            SchedulerSpec(
                num_epochs=num_epochs,
                warmup_epochs=config.warmup_epochs,
                step_size=config.step_size,
                gamma=config.gamma,
                milestones=config.milestones,
                max_lr_factor=config.max_lr_factor,
                pct_start=config.pct_start,
            ),
        )

    @staticmethod
    def _loader_num_workers(config: ExperimentConfig) -> int:
        """Return a safe DataLoader worker count from config."""
        workers = getattr(config.training, "num_workers", 0)
        return workers if isinstance(workers, int) and workers >= 0 else 0

    @staticmethod
    def _loader_pin_memory(config: ExperimentConfig) -> bool:
        """Enable pinned host memory for CUDA training when requested."""
        pin_memory = getattr(config.training, "pin_memory", True)
        return bool(pin_memory) and config.runtime.device == "cuda"

    @staticmethod
    def _effective_num_workers(dataset: object, configured: int) -> int:
        """Return 0 when dataset is a fully in-memory CacheDataset.

        Spawning worker processes that fork a large in-memory cache causes
        each worker to materialise its own copy of the cache under Python's
        reference-counting copy-on-write semantics, multiplying peak RAM by
        the worker count.  When data is already in RAM there is no I/O to
        parallelise, so num_workers=0 is both safer and equally fast.
        """
        cache_rate = getattr(dataset, "cache_rate", None)
        if isinstance(cache_rate, float) and cache_rate > 0.0:
            return 0
        return configured

    @staticmethod
    def _resolve_amp_dtype(config: ExperimentConfig) -> torch.dtype:
        """Resolve the autocast dtype, falling back to fp16 without bf16 HW."""
        if config.training.amp_dtype == "bfloat16":
            if not torch.cuda.is_available() or torch.cuda.is_bf16_supported():
                return torch.bfloat16
            logger.warning(
                "training.amp_dtype=bfloat16 requested but this GPU has no "
                "bf16 support — falling back to float16 with loss scaling"
            )
        return torch.float16

    @staticmethod
    def _maybe_compile_model(
        model: torch.nn.Module,
        config: ExperimentConfig,
    ) -> torch.nn.Module:
        """Apply torch.compile to the training model when configured.

        Only the fixed-shape training forward pass is compiled; the
        sliding-window evaluator keeps the eager module (shape variation
        would force constant recompilation). Compilation failure degrades
        to the eager model instead of failing the run.
        """
        if not config.training.compile_model:
            return model
        try:
            compiled = cast(torch.nn.Module, torch.compile(model))
            logger.info("torch.compile enabled for the training forward pass")
            return compiled
        except Exception:  # noqa: BLE001 - compile is best-effort, eager still works
            logger.warning(
                "torch.compile failed — continuing with the eager model",
                exc_info=True,
            )
            return model

    @staticmethod
    def _load_initial_weights(model: torch.nn.Module, config: ExperimentConfig) -> None:
        """Seed the model from ``training.init_from_checkpoint``, if set.

        The pretrain -> fine-tune hand-off, and nothing else: weights only, no
        optimizer moments, no schedule, no epoch counter. ``--resume`` remains
        the mechanism for continuing a single interrupted run.

        A missing file is an ERROR, not a warning. Silently training from a
        random init when the config asked for pretrained weights would produce
        a plausible-looking run whose whole premise is wrong, and nothing
        downstream would ever reveal it.
        """
        source = getattr(config.training, "init_from_checkpoint", None)
        # The schema guarantees ``Path | None``. Anything else means this is
        # not a real config — a test double, or a hand-built namespace — and
        # "not configured" is the only safe reading of it. Coercing a stray
        # object to a path instead would turn every such caller into a
        # spurious "checkpoint not found".
        if not isinstance(source, (str, Path)):
            return
        path = Path(source)
        if not path.is_file():
            msg = (
                f"training.init_from_checkpoint={path} is not a file. Point it "
                f"at a weight-only checkpoint (best_model.pt / final_model.pt), "
                f"not at a run directory and not at latest.pt."
            )
            raise RuntimeError(msg)
        # ``read_checkpoint_state_dict`` appends the .pt suffix itself, so it
        # takes the STEM. Passing the full name silently looks for
        # ``best_model.pt.pt`` and reports it as missing.
        state = read_checkpoint_state_dict(path.parent, path.stem)
        strict = config.training.init_from_strict
        try:
            missing, unexpected = model.load_state_dict(state, strict=strict)
        except RuntimeError as exc:
            msg = (
                f"Pretrained weights in {path} do not fit this model. The "
                f"fine-tune must keep the pretraining run's architecture and "
                f"input channels; set training.init_from_strict=false only if "
                f"you intend a partial transfer."
            )
            raise RuntimeError(msg) from exc
        logger.info(
            "Initialised from %s (%d missing, %d unexpected keys, strict=%s)",
            path,
            len(missing),
            len(unexpected),
            strict,
        )
        if missing or unexpected:
            logger.warning(
                "Partial transfer: %d parameter tensors were left at their "
                "random init and %d checkpoint tensors were discarded. "
                "missing=%s unexpected=%s",
                len(missing),
                len(unexpected),
                sorted(missing)[:10],
                sorted(unexpected)[:10],
            )

    def _init_components(
        self,
        config: ExperimentConfig,
        device: torch.device,
        has_training_batches: bool,
        num_epochs: int | None = None,
    ) -> tuple[
        torch.nn.Module,
        CompositeLoss,
        optim.Optimizer | None,
        optim.lr_scheduler.LRScheduler | None,
    ]:
        """Initialise model, loss, optimizer, and LR scheduler from config."""
        try:
            model = build_model(config.model, patch_size=config.training.patch_size)
            model = model.to(device)
            # Pretrained weights land here — BEFORE wrap_model, deliberately.
            # Both DDP and FSDP broadcast rank-0's parameters as they wrap, so
            # loading first is what makes every replica start from the
            # pretrained weights; loading after would leave the non-zero ranks
            # on their random init under some strategies.
            self._load_initial_weights(model, config)
            # Wrap for the configured distributed strategy (DDP or FSDP) before
            # compiling so gradient buckets / shards see the eager graph; no-op
            # in the single-process path. Both broadcast rank-0 weights here, so
            # all replicas start identical. The optimizer is built below from the
            # wrapped model's parameters, as both strategies require.
            if has_training_batches:
                model = dist.wrap_model(model, config)
                model = self._maybe_compile_model(model, config)
            loss_fn = CompositeLoss(config.losses)
        except (AttributeError, TypeError, ValueError) as exc:
            msg = "Failed to initialise training components"
            raise RuntimeError(msg) from exc

        optimizer: optim.Optimizer | None = None
        scheduler: optim.lr_scheduler.LRScheduler | None = None
        if has_training_batches:
            try:
                optimizer = build_optimizer(
                    model,
                    OptimizerSpec(
                        learning_rate=config.training.learning_rate,
                        name=config.training.optimizer_type,
                        weight_decay=config.training.weight_decay,
                        skip_norm_and_bias=(
                            config.training.weight_decay_skip_norm_and_bias
                        ),
                    ),
                )
                total_epochs = (
                    num_epochs if num_epochs is not None else config.training.num_epochs
                )
                scheduler = self._build_scheduler(
                    config.training.lr_scheduler,
                    optimizer,
                    total_epochs,
                )
            except ValueError as exc:
                msg = "Failed to initialise optimizer"
                raise RuntimeError(msg) from exc

        # Through the fingerprint rather than straight off the config: these
        # are the only two values on this line fed to a numeric format spec,
        # and a non-float there raises inside the handler rather than here,
        # which surfaces as an unrelated test failing several files later.
        optimizer_type, weight_decay = self._regulariser_fingerprint(config)
        logger.info(
            "Model ready: %s on %s  optimizer=%s(wd=%.3g)  scheduler=%s",
            config.model.name,
            device,
            optimizer_type if optimizer is not None else "none",
            weight_decay,
            config.training.lr_scheduler.scheduler_type
            if scheduler is not None
            else "none",
        )
        return model, loss_fn, optimizer, scheduler

    @staticmethod
    def _enforce_step_budget(
        step_start: float,
        batch_count: int,
        budget_s: float,
        warmup_steps: int,
    ) -> None:
        """Raise once a step exceeds the wall-clock budget, warmup excepted.

        ``batch_count`` has already been incremented for the finished step, so
        it doubles as the 1-based index of that step: the first ``warmup_steps``
        are excused, and the raised error reports the 0-based step number.
        """
        if budget_s <= 0.0 or batch_count <= warmup_steps:
            return
        step_seconds = time.perf_counter() - step_start
        if step_seconds > budget_s:
            raise StepTimeBudgetError(
                step=batch_count - 1,
                elapsed_s=step_seconds,
                budget_s=budget_s,
            )

    @staticmethod
    def _aggregate_breakdown(
        breakdown_sums: dict[str, float],
        breakdown: dict[str, float],
    ) -> tuple[dict[str, float], int]:
        if not breakdown:
            return breakdown_sums, 0
        for name, value in breakdown.items():
            breakdown_sums[name] = breakdown_sums.get(name, 0.0) + float(value)
        return breakdown_sums, 1

    @staticmethod
    def _train_phase_epoch(
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        optimizer: optim.Optimizer | None,
        train_batches: Iterable[dict[str, Tensor]],
        device: torch.device,
        gradient_clip_norm: float = float("inf"),
        scaler: GradScaler | None = None,
        amp_enabled: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        step_budget_s: float = 0.0,
        step_warmup: int = 0,
    ) -> tuple[float, float, dict[str, float], int, int, float]:
        """Run one epoch for a standard phase and return aggregated statistics.

        ``amp_enabled``/``amp_dtype`` control autocast directly: with bfloat16
        no loss scaling is needed, so the scaler is disabled while autocast
        stays active.

        Returns:
            Tuple of (final_batch_loss, avg_epoch_loss, breakdown_sums,
            breakdown_count, batch_count, avg_grad_norm).
        """
        epoch_loss = 0.0
        batch_count = 0
        breakdown_sums: dict[str, float] = {}
        breakdown_count = 0
        final_loss = 0.0
        grad_norm_sum = 0.0

        for batch in train_batches:
            step_start = time.perf_counter()
            pred = _model_input(batch["input"].to(device))
            target = batch["target"].to(device)
            seg = batch["seg"].to(device)
            body_mask = batch["body_mask"].to(device)
            lesion_map = _batch_lesion_map(batch, device)

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                prediction = model(pred)
                loss, breakdown = loss_fn(
                    prediction, target, seg, body_mask, lesion_map=lesion_map
                )

            if optimizer is None:
                msg = "Optimizer is not configured for training batches"
                raise RuntimeError(msg)

            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            grad_norm = dist.clip_grad_norm(model, gradient_clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            loss_value = loss.item()
            epoch_loss += loss_value
            batch_count += 1
            final_loss = loss_value
            grad_norm_sum += grad_norm

            breakdown_sums, seen = Trainer._aggregate_breakdown(
                breakdown_sums,
                breakdown,
            )
            breakdown_count += seen

            # After `loss.item()`, so the elapsed time covers the whole step
            # including the backward — the part that goes pathological — rather
            # than only the queueing of its kernels.
            Trainer._enforce_step_budget(
                step_start, batch_count, step_budget_s, step_warmup
            )

        avg_epoch_loss = epoch_loss / batch_count if batch_count > 0 else 0.0
        avg_grad_norm = grad_norm_sum / batch_count if batch_count > 0 else 0.0
        return (
            final_loss,
            avg_epoch_loss,
            breakdown_sums,
            breakdown_count,
            batch_count,
            avg_grad_norm,
        )

    @staticmethod
    def _shutdown_requested_by_any_rank(config: ExperimentConfig) -> bool:
        """True once any rank has seen a SLURM shutdown signal.

        OR'd across ranks: a SLURM pre-kill signal typically reaches only the
        rank(s) it was sent to, not all of them.
        """
        requested = dist.any_rank_flag(slurm_signals.shutdown_requested())
        if requested:
            logger.warning(
                "Shutdown requested — training state saved to latest.pt, "
                "exiting cleanly (resume with --resume %s)",
                config.data.output_dir,
            )
        return requested

    @staticmethod
    def _build_grad_scaler(
        config: ExperimentConfig, use_amp: bool, amp_dtype: torch.dtype
    ) -> GradScaler:
        """AMP grad scaler, or FSDP's rank-reducing variant under sharding.

        bfloat16 keeps the fp32 exponent range, so gradients cannot underflow
        and no GradScaler loss scaling is required. float16 needs a scaler;
        under FSDP its sharded grads require ShardedGradScaler so unscale/
        inf-checks are reduced across ranks (plain GradScaler would only see
        this rank's shard).
        """
        scaler_enabled = use_amp and amp_dtype is torch.float16
        if not (scaler_enabled and config.runtime.distributed == "fsdp"):
            return GradScaler(enabled=scaler_enabled)
        from torch.distributed.fsdp.sharded_grad_scaler import (
            ShardedGradScaler,
        )

        return ShardedGradScaler(enabled=True)

    def _init_epoch_state(
        self,
        resume: bool,
        config: ExperimentConfig,
        model: torch.nn.Module,
        optimizer: optim.Optimizer | None,
        scheduler: optim.lr_scheduler.LRScheduler | None,
        scaler: GradScaler,
    ) -> tuple[int, float, int, list[float]]:
        """Epoch-loop starting state: fresh, or restored from latest.pt."""
        if not resume:
            return 0, float("inf"), 0, []
        return self._restore_training_state(config, model, optimizer, scheduler, scaler)

    def _run_training_loop(
        self,
        config: ExperimentConfig,
        num_epochs: int,
        epoch_offset: int,
        phase_name: str,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        optimizer: optim.Optimizer | None,
        train_batches: Iterable[dict[str, Tensor]],
        device: torch.device,
        on_epoch_end: Callable[[int, float], None] | None = None,
        scheduler: optim.lr_scheduler.LRScheduler | None = None,
        resume: bool = False,
    ) -> tuple[float, list[float], bool]:
        """Execute one training phase and log all losses per epoch.

        Returns ``(last_epoch_loss, epoch_losses, preempted)`` — the first is
        the mean loss over the final epoch, all-reduced across ranks.
        ``preempted`` is True when a SLURM shutdown signal cut the loop short
        (state already saved to ``latest.pt``), so the caller can skip
        finalisation.
        """
        final_loss = 0.0
        preempted = False

        self._tracking_port.set_tags(
            {
                "phase.active": phase_name,
                f"phase.{phase_name}.epoch_offset": str(epoch_offset),
                f"phase.{phase_name}.epochs": str(num_epochs),
            }
        )

        use_amp = config.training.use_amp and device.type == "cuda"
        amp_dtype = self._resolve_amp_dtype(config)
        scaler = self._build_grad_scaler(config, use_amp, amp_dtype)
        gradient_clip_norm = config.training.gradient_clip_norm
        step_budget_s, step_warmup = _step_time_budget(config)

        start_epoch, best_prune_metric, patience_counter, epoch_losses = (
            self._init_epoch_state(resume, config, model, optimizer, scheduler, scaler)
        )

        bind_log_context(phase=phase_name)
        train_sampler = getattr(train_batches, "sampler", None)
        for epoch in range(start_epoch, num_epochs):
            bind_log_context(epoch=epoch_offset + epoch)
            # Re-shuffle the per-rank shards each epoch; without this the
            # DistributedSampler yields the same order every epoch.
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch_offset + epoch)
            epoch_start = time.perf_counter()
            (
                final_loss,
                avg_epoch_loss,
                breakdown_sums,
                breakdown_count,
                batch_count,
                avg_grad_norm,
            ) = self._train_phase_epoch(
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                train_batches=train_batches,
                device=device,
                gradient_clip_norm=gradient_clip_norm,
                scaler=scaler,
                amp_enabled=use_amp,
                amp_dtype=amp_dtype,
                step_budget_s=step_budget_s,
                step_warmup=step_warmup,
            )
            epoch_time = time.perf_counter() - epoch_start

            if batch_count == 0:
                continue

            # Each rank averages a different shard; reduce to the global mean so
            # LR schedulers, logged loss, and the early-stopping fallback stay
            # identical across ranks and never diverge.
            avg_epoch_loss = dist.all_reduce_mean(avg_epoch_loss)
            epoch_losses.append(avg_epoch_loss)

            prune_metric = self._handle_epoch_end(
                config=config,
                phase_name=phase_name,
                epoch=epoch,
                epoch_offset=epoch_offset,
                total_epochs=epoch_offset + num_epochs,
                avg_epoch_loss=avg_epoch_loss,
                avg_grad_norm=avg_grad_norm,
                epoch_time=epoch_time,
                breakdown_sums=breakdown_sums,
                breakdown_count=breakdown_count,
                optimizer=optimizer,
                model=model,
                loss_fn=loss_fn,
                device=device,
                on_epoch_end=on_epoch_end,
            )

            # Plateau detection reads a VALIDATION signal, never the training
            # loss. By default that is the same tier-2 metric the
            # checkpoint is selected on; evaluation.fast_validation
            # .drives_lr_plateau switches it to the dense tier-1 patch loss,
            # which moves every epoch instead of every validate_every_n_epochs
            # (a plateau scheduler fed a value that only changes every N epochs
            # counts N-1 false "no improvement" steps for every real one).
            # Opt-in, because it changes the LR trajectory of existing runs.
            self._step_scheduler(scheduler, self._plateau_metric(config, prune_metric))

            best_prune_metric, patience_counter = self._update_epoch_best(
                config,
                model,
                prune_metric,
                best_prune_metric,
                patience_counter,
                epoch=epoch,
                epoch_offset=epoch_offset,
                phase_name=phase_name,
            )
            # Polled BEFORE the resume bundle rather than after it: a
            # preemption has to force a write even on an epoch the interval
            # would otherwise skip. ``any_rank_flag`` is itself a collective, so
            # every rank reaches the same answer and the (FSDP-collective) save
            # below stays rank-uniform.
            preempted = self._shutdown_requested_by_any_rank(config)
            # Not every epoch by default any more — the bundle is ~3x the
            # parameter bytes and the write showed up as ~30% of epoch wall
            # time on the cluster. See ``training.resume_checkpoint_every``.
            if self._should_save_resume_state(config, epoch, num_epochs, preempted):
                self._save_training_state(
                    config,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch=epoch_offset + epoch,
                    best_prune_metric=best_prune_metric,
                    patience_counter=patience_counter,
                    epoch_losses=epoch_losses,
                )
            # Resync ranks at the epoch boundary: rank 0 may have spent extra
            # time on deep validation / checkpoint writes. The early-stopping
            # decision below is computed from all-ranks-identical metrics, so
            # every rank breaks together and no rank is left in the collective.
            dist.barrier()
            if preempted:
                break
            if self._check_early_stopping(
                config, patience_counter, epoch, phase_name, best_prune_metric
            ):
                break

        unbind_log_context("phase", "epoch")

        # +inf means no validation pass ever produced a finite value (or the
        # loop never ran); that is "no selection value", not a score.
        self._best_selection_metric = (
            best_prune_metric if math.isfinite(best_prune_metric) else None
        )

        if epoch_losses:
            self._tracking_port.set_tags(
                {f"phase.{phase_name}.final_epoch_loss": (f"{epoch_losses[-1]:.8f}")}
            )

        # The last EPOCH's mean, not the last mini-batch. `final_loss` is
        # `loss.item()` of whichever batch happened to come last
        # (_train_phase_epoch's own docstring calls it final_batch_loss), so
        # with batch_size 4 on 3D patches it carries the full batch-to-batch
        # noise. It is what TrainingResult.train_loss reports, so it reached
        # the study's tracking run and "Training complete final_loss=..." as
        # though it described the run. Every other consumer -- the per-epoch
        # log, train/epoch_loss, the tag just above -- already uses the epoch
        # mean, which is also all-reduced across ranks. `final_loss` stays as
        # the fallback for a phase whose loop never ran (both are 0.0 then).
        return (
            (epoch_losses[-1] if epoch_losses else final_loss),
            epoch_losses,
            preempted,
        )

    def _plateau_metric(self, config: ExperimentConfig, prune_metric: float) -> float:
        """The validation signal ReduceLROnPlateau steps on this epoch."""
        if (
            config.evaluation.fast_validation.drives_lr_plateau
            and self._last_fast_loss is not None
        ):
            return self._last_fast_loss
        return prune_metric

    @staticmethod
    def _step_scheduler(
        scheduler: optim.lr_scheduler.LRScheduler | None,
        validation_metric: float,
    ) -> None:
        """Advance the LR schedule; plateau schedulers watch the validation metric."""
        if scheduler is None:
            return
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(validation_metric)
        else:
            scheduler.step()

    def _update_epoch_best(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        prune_metric: float,
        best_prune_metric: float,
        patience_counter: int,
        epoch: int = 0,
        epoch_offset: int = 0,
        phase_name: str = "train",
    ) -> tuple[float, int]:
        # Patience counts VALIDATION PASSES, not epochs. On a re-reported
        # epoch the metric is bit-identical to the last fresh one, so it can
        # never improve — leaving the counter to climb meant
        # validate_every_n_epochs=5 burned patience five times faster than it
        # reads, and early stopping fired after patience/5 actual validations.
        if not self._val_fresh:
            return best_prune_metric, patience_counter
        if prune_metric < best_prune_metric:
            self._save_model_checkpoint(config, model, "best_model")
            global_epoch = epoch + epoch_offset
            self._tracking_port.set_tags(
                {
                    f"best.{phase_name}.epoch": str(global_epoch),
                    f"best.{phase_name}.prune_metric": f"{prune_metric:.6f}",
                }
            )
            self._tracking_port.log_metrics(
                {
                    f"best_{phase_name}_epoch": float(global_epoch),
                    f"best_{phase_name}_prune_metric": float(prune_metric),
                },
                step=global_epoch,
            )
            return prune_metric, 0
        return best_prune_metric, patience_counter + 1

    def _handle_epoch_end(
        self,
        *,
        config: ExperimentConfig,
        phase_name: str,
        epoch: int,
        epoch_offset: int,
        total_epochs: int,
        avg_epoch_loss: float,
        avg_grad_norm: float,
        epoch_time: float,
        breakdown_sums: dict[str, float],
        breakdown_count: int,
        optimizer: optim.Optimizer | None,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
        on_epoch_end: Callable[[int, float], None] | None,
    ) -> float:
        """Finalize one epoch: log metrics, image slice, invoke callback."""
        current_lr = optimizer.param_groups[0]["lr"] if optimizer is not None else 0.0
        step = epoch_offset + epoch
        extra_metrics = {
            "train/learning_rate": current_lr,
            "train/grad_norm": avg_grad_norm,
            "train/epoch_time_s": epoch_time,
        }
        prune_metric = self._finalize_phase_epoch(
            config=config,
            phase_name=phase_name,
            epoch_step=step,
            total_epochs=total_epochs,
            model=model,
            loss_fn=loss_fn,
            device=device,
            breakdown_sums=breakdown_sums,
            breakdown_count=breakdown_count,
            avg_epoch_loss=avg_epoch_loss,
            extra_metrics=extra_metrics,
        )
        self._maybe_log_image_slice(config, model, device, step, phase_name)
        if on_epoch_end is not None:
            on_epoch_end(step, prune_metric)
        return prune_metric

    @staticmethod
    def _check_early_stopping(
        config: ExperimentConfig,
        patience_counter: int,
        epoch: int,
        phase_name: str,
        best_prune_metric: float,
    ) -> bool:
        patience = config.training.early_stopping_patience
        if not isinstance(patience, int) or patience_counter < patience:
            return False
        logger.info(
            "Early stopping triggered after %d completed epochs "
            "in phase %s (patience=%d, best=%.6f)",
            epoch + 1,
            phase_name,
            patience,
            best_prune_metric,
        )
        return True

    _MAX_UNCROPPED_WORKERS: int = 2

    def _load_training_batches(
        self,
        config: ExperimentConfig,
    ) -> tuple[Iterable[dict[str, Tensor]], bool]:
        # HPO shares one data adapter across trials; sync its crop/patch params
        # from *this* run's config so a trial's cropping.strategy / patch_size
        # actually takes effect instead of the base-config cropping.
        apply_crop = getattr(self._data_port, "apply_crop_config", None)
        if callable(apply_crop):
            apply_crop(config)
        dataset = self._data_port.load_train(config.data.train_path)
        loader_num_workers = self._effective_num_workers(
            dataset,
            self._loader_num_workers(config),
        )
        # When cropping is disabled, each DataLoader worker prefetches
        # full-resolution 3D volumes that can be hundreds of MB each.
        # With persistent_workers=True and many workers the aggregate
        # host-memory footprint easily exceeds the SLURM allocation.
        # Cap to a small number of workers in this case.
        # Equalise data-per-epoch across patch sizes BEFORE the sampler is
        # built: DistributedSampler shards by index, so it has to see the
        # repeated length or ranks would silently split one visit each.
        dataset = _repeat_epoch(dataset, config)
        cropping_active = config.cropping.enabled and config.cropping.strategy != "none"
        if not cropping_active and loader_num_workers > self._MAX_UNCROPPED_WORKERS:
            logger.info(
                "Cropping disabled (strategy=%s) — capping num_workers "
                "from %d to %d to limit memory from full-resolution volumes",
                config.cropping.strategy,
                loader_num_workers,
                self._MAX_UNCROPPED_WORKERS,
            )
            loader_num_workers = self._MAX_UNCROPPED_WORKERS
        loader_pin_memory = self._loader_pin_memory(config)
        sampler = self._build_train_sampler(config, dataset)
        # Owned by this run, seeded from runtime.seed, re-seeded per epoch in
        # the loop and carried through the resume bundle — so the shuffle is
        # reproducible AND independent of the global generator that MONAI's
        # validation DataLoader rewinds.
        self._train_shuffle_generator = torch.Generator()
        self._train_shuffle_generator.manual_seed(int(config.runtime.seed))
        return _iter_training_batches(
            dataset,
            batch_size=config.training.batch_size,
            num_workers=loader_num_workers,
            pin_memory=loader_pin_memory,
            sampler=sampler,
            generator=self._train_shuffle_generator,
        )

    @staticmethod
    def _build_train_sampler(
        config: ExperimentConfig,
        dataset: object,
    ) -> DistributedSampler | None:
        """Return a per-rank :class:`DistributedSampler`, or None when single-process.

        Only map-style datasets can be sharded by index; iterable datasets are
        left to shard themselves. ``drop_last=True`` keeps every rank's batch
        count equal so the DDP gradient all-reduce never deadlocks on a ragged
        final step.
        """
        ctx = dist.get_context()
        if not ctx.enabled:
            return None
        if isinstance(dataset, IterableDataset) or not isinstance(dataset, Dataset):
            return None
        if isinstance(dataset, Sized) and len(dataset) == 0:
            return None
        return DistributedSampler(
            dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=True,
            seed=config.runtime.seed,
            drop_last=True,
        )

    def run(
        self,
        config: ExperimentConfig,
        on_epoch_end: Callable[[int, float], None] | None = None,
        resume: bool = False,
    ) -> TrainingResult:
        """Train one run end to end: checks, loop, artifacts, final evaluation.

        Args:
            config: The validated experiment.
            on_epoch_end: Called with ``(epoch, selection_value)`` after every
                epoch; a search reports to Optuna through it.
            resume: Continue from ``checkpoints/latest.pt`` in the same
                ``output_dir`` instead of refusing to overwrite it.
        """
        # First statement on purpose: precedes the signal handlers, the
        # overwrite guard, the tracking run and every artifact write, so a
        # broken dataset never leaves a half-created run behind. Every rank
        # runs it (cheap — zip directory listings) rather than risking a hang
        # at the first collective; rank 0 alone logs and persists the report.
        data_check_report = self._run_dataset_precheck(config)

        expected_channels = len(config.data.model_input_keys)
        if config.model.in_channels != expected_channels:
            msg = (
                "model.in_channels must match len(data.model_input_keys): "
                f"{config.model.in_channels} != {expected_channels}"
            )
            raise ValueError(msg)

        # Catches SIGUSR1 (SLURM pre-kill warning) / SIGTERM / SIGINT (Ctrl+C)
        # so a preemption mid-epoch-loop is noticed at the next epoch boundary
        # instead of killing the process outright. Idempotent to re-install.
        slurm_signals.install_shutdown_handlers()

        # A search reuses one Trainer for every trial. Without the reset the
        # previous trial's validation metrics would reach Hyperband as this
        # trial's intermediate value, and the refresh schedule would drift as
        # soon as a trial ended off the validate_every_n_epochs grid.
        self._reset_run_state()

        # Overwrite guard FIRST: it only reads paths, while the validation
        # precheck below materialises normalization_stats.yaml through the data
        # adapter. Run the other way round and every fresh run trips the guard
        # on the artifact its own precheck just wrote.
        # --resume reuses the prior run's output_dir on purpose — the guard
        # exists to catch accidental overwrites, not intentional continuation.
        if dist.is_main_process() and not resume:
            self._guard_against_overwrite(config)

        # The validation split is what best_model.pt, early stopping and the
        # pruner rank on. Fail now — before the tracking run and every artifact
        # write — rather than discovering at the first epoch that there is
        # nothing to validate on.
        self._precheck_validation(config)

        # Under DDP each rank trains on its own GPU (cuda:local_rank); otherwise
        # fall back to the configured device.
        ctx = dist.get_context()
        device = ctx.device if ctx.enabled else torch.device(config.runtime.device)
        base_run_name = self._resolve_run_name(config)

        bind_log_context(model=str(config.model.name))
        logger.info(
            "Training  run=%s  model=%s  device=%s  epochs=%d  lr=%g",
            base_run_name,
            config.model.name,
            config.runtime.device,
            config.training.num_epochs,
            config.training.learning_rate,
        )
        logger.info(
            "Using GPU: %s  num_workers=%d  pin_memory=%s",
            torch.cuda.is_available(),
            self._loader_num_workers(config),
            self._loader_pin_memory(config),
        )

        self._tracking_port.start_run(
            run_name=base_run_name,
            tags={
                "model": str(config.model.name),
                **self._tracking_tags(
                    config,
                    phase="training",
                    run_type="train",
                    registers_model=True,
                ),
            },
        )

        final_model: torch.nn.Module | None = None
        final_loss_fn: CompositeLoss | None = None
        final_loss = 0.0
        # Held so the finally can release the (cache_rate=1.0, tens-of-GB)
        # CacheDataset on *every* exit path, not just the success path — an
        # OOM mid-training would otherwise leak it into the next HPO trial.
        train_batches: Iterable[dict[str, Tensor]] | None = None

        try:
            checkpoint_dir = config.data.output_dir / "checkpoints"
            # Config/dataset artifacts are written once, by rank 0.
            if dist.is_main_process():
                self._write_run_start_artifacts(
                    config, checkpoint_dir, data_check_report
                )

            train_batches, has_training_batches = self._load_training_batches(config)
            final_model, final_loss_fn, optimizer, scheduler = self._init_components(
                config,
                device,
                has_training_batches,
                num_epochs=config.training.num_epochs,
            )
            final_loss, _history, preempted = self._run_training_loop(
                config=config,
                num_epochs=config.training.num_epochs,
                epoch_offset=0,
                phase_name="train",
                model=final_model,
                loss_fn=final_loss_fn,
                optimizer=optimizer,
                train_batches=train_batches,
                device=device,
                on_epoch_end=on_epoch_end,
                scheduler=scheduler,
                resume=resume,
            )
            if preempted:
                # Training isn't finished — latest.pt already carries the state
                # needed to continue; skip finalisation/eval, which assume a
                # completed run.
                return TrainingResult(
                    train_loss=final_loss,
                    val_metrics=None,
                    test_metrics=None,
                    preempted=True,
                )

            # Finalisation performs FSDP collectives (load + gather), so every
            # rank enters it; the disk and tracking writes inside are rank-0
            # gated. Pass the sharded wrapper under FSDP and the unwrapped core
            # otherwise — unwrap_model deliberately does not peel FSDP, and the
            # checkpoint carries no DDP ``module.`` prefix either way.
            self._finalize_training_artifacts(
                config,
                final_model
                if dist.is_sharded(final_model)
                else dist.unwrap_model(final_model),
                final_loss,
            )
        finally:
            # Release the training DataLoader/CacheDataset before returning or
            # unwinding so its RAM never carries into the next trial.
            train_batches = None
            gc.collect()
            self._tracking_port.end_run()
            unbind_log_context("model")

        if final_model is None or final_loss_fn is None:
            msg = "Training finished without initialized model/loss function"
            raise RuntimeError(msg)

        # Post-training evaluation writes artifacts/metrics on rank 0. Under
        # FSDP its forward is a collective, so every rank has to run it and
        # only rank 0 keeps the result; otherwise the other ranks return here
        # and leave rank 0 alone in an all-gather. Their process group is torn
        # down by the launcher once they return.
        sharded = dist.is_sharded(final_model)
        if not (dist.is_main_process() or sharded):
            return TrainingResult(
                train_loss=final_loss, val_metrics=None, test_metrics=None
            )

        val_result, test_result = self._run_post_training_eval(
            config,
            model=final_model if sharded else dist.unwrap_model(final_model),
            loss_fn=final_loss_fn,
        )

        if not dist.is_main_process():
            return TrainingResult(
                train_loss=final_loss, val_metrics=None, test_metrics=None
            )

        return TrainingResult(
            train_loss=final_loss,
            val_metrics=val_result,
            test_metrics=test_result,
            best_selection_metric=self._best_selection_metric,
            selection_metric_key=self._selection_metric_key,
        )
