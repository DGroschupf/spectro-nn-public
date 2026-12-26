"""Validation passes of the Trainer: tier-1 patch loss and tier-2 full volume."""

import logging
import math
import statistics
from collections.abc import Iterable, Mapping, Sized
from dataclasses import dataclass, field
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
from torch import Tensor
from torch.utils.data import (
    Dataset,
    IterableDataset,
)

from spectro_nn.application import distributed as dist
from spectro_nn.application.trainer_state import (
    TrainerState,
    _batch_lesion_map,
    _model_input,
)
from spectro_nn.application.worker_runtime import (
    configure_dataloader_workers,
    dataloader_worker_init,
)
from spectro_nn.config.experiment import (
    ExperimentConfig,
)
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.metrics.objective import (
    DEGENERATE_PENALTY_KEY,
    LESION_MIN_VOLUME_KEY,
    LESION_MIN_VOXELS_KEY,
    LESION_SIZE_EXPONENT_KEY,
    OBJECTIVE_TERMS,
    PatientObjectiveTerms,
    aggregate_objective_terms,
    compute_objective_terms,
    objective_penalties,
    weights_mapping,
)
from spectro_nn.core.networks.inference import predict_volume

logger = logging.getLogger(__name__)


OBJECTIVE_SELECTION_KEY = "val/objective"
"""Validation key of the study objective, the first choice for selection.

Present only when ``optimization.prune_metric`` asks for the objective; the
optimizer scores a trial on the smoothed series under this key."""


def _batch_tensor(
    batch: Mapping[str, object], key: str, device: torch.device
) -> Tensor:
    """The required tensor under *key*, moved to *device*."""
    value = batch.get(key)
    if not isinstance(value, Tensor):
        msg = f"batch key '{key}' must hold a torch.Tensor, got {type(value).__name__}"
        raise TypeError(msg)
    return value.to(device)


def _inference_roi_size(config: ExperimentConfig) -> tuple[int, int, int]:
    """ROI for the sliding-window fallback during full-volume inference.

    Mirrors ``Evaluator._resolve_inference_roi_size``; kept separate because
    ``Trainer``'s evaluator is optional and pruning must not depend on one
    being wired in.
    """
    cropping = getattr(config, "cropping", None)
    if (
        cropping is not None
        and bool(getattr(cropping, "enabled", False))
        and getattr(cropping, "strategy", "none") != "none"
    ):
        patch_size = getattr(cropping, "patch_size", None)
        if isinstance(patch_size, tuple) and len(patch_size) == 3:
            return patch_size
    edge = int(config.training.patch_size)
    return (edge, edge, edge)


def _accumulate(
    sums: dict[str, float],
    values: dict[str, float],
) -> None:
    """Add ``values`` into running ``sums``."""
    for name, value in values.items():
        sums[name] = sums.get(name, 0.0) + float(value)


#: ``optimization.prune_metric`` values that rank trials on the study objective
#: ("recovery" and "recovery_full_volume" are the names earlier studies used).
_OBJECTIVE_PRUNE_METRICS = frozenset({"objective", "recovery", "recovery_full_volume"})

# Aggregate bookkeeping that is not worth a tracking row per validation pass.
_OBJECTIVE_SILENT_SUFFIXES = ("_n_valid", "_n_absent")


def _min_lesion_voxels(config: ExperimentConfig) -> int:
    weights = weights_mapping(config.optimization.objective_weights)
    return max(1, int(weights[LESION_MIN_VOXELS_KEY]))


def _objective_validation_metrics(
    config: ExperimentConfig,
    cases: list[PatientObjectiveTerms],
) -> dict[str, float]:
    """The study objective of one validation pass, as ``val/objective/*``.

    The same terms, aggregation and weighted sum the optimizer scores a
    finished trial with (``core.metrics.objective``), so the pruner and
    ``best_model.pt`` rank on exactly the axis the study scores on. Every
    aggregate term is logged, which gives each term its own curve per epoch;
    the total is exposed as the selection key ``val/objective`` when
    ``optimization.prune_metric`` asks for the objective. A region absent from
    every case contributes nothing, exactly as in the final score, so a
    lesion-free validation split cannot fake perfect lesion recovery.
    """
    weights = weights_mapping(config.optimization.objective_weights)
    terms = aggregate_objective_terms(
        cases,
        size_weight_exponent=weights[LESION_SIZE_EXPONENT_KEY],
        min_volume_ml=weights[LESION_MIN_VOLUME_KEY],
        degenerate_case_penalty=weights[DEGENERATE_PENALTY_KEY],
    )
    recovery, denoise = objective_penalties(terms, weights)
    metrics = {
        f"val/objective/{name}": value
        for name, value in terms.items()
        if not name.endswith(_OBJECTIVE_SILENT_SUFFIXES)
    }
    metrics["val/objective/recovery"] = recovery
    metrics["val/objective/denoise"] = denoise
    # A weighted sum over no measured term is 0.0, the best possible score --
    # exactly what a pass that could measure nothing would otherwise report.
    # NaN instead, which _reject_non_finite_selection_metric scores as +inf.
    total = recovery + denoise if _any_term_measured(terms, weights) else math.nan
    metrics["val/objective/total"] = total
    if config.optimization.prune_metric in _OBJECTIVE_PRUNE_METRICS:
        metrics[OBJECTIVE_SELECTION_KEY] = total
    return metrics


def _any_term_measured(
    terms: Mapping[str, float], weights: Mapping[str, float]
) -> bool:
    """Whether at least one weighted objective term carries a finite value."""
    return any(
        weights.get(name, 0.0) > 0.0 and math.isfinite(terms.get(name, math.nan))
        for name in OBJECTIVE_TERMS
    )


def _iter_validation_batches(
    validation_dataset: object,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[Iterable[dict[str, Tensor]], bool]:
    """Return validation batches and whether dataset is non-empty."""
    if isinstance(validation_dataset, IterableDataset):
        return validation_dataset, True

    if isinstance(validation_dataset, Dataset):
        if isinstance(validation_dataset, Sized) and len(validation_dataset) == 0:
            return (), False

        configure_dataloader_workers(num_workers)
        return (
            DataLoader(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=pad_list_data_collate,
                worker_init_fn=dataloader_worker_init,
            ),
            True,
        )

    if isinstance(validation_dataset, Sized) and len(validation_dataset) == 0:
        return (), False

    return cast(Iterable[dict[str, Tensor]], validation_dataset), True


@dataclass(slots=True)
class _ValidationSums:
    """Running sums of one full-volume validation pass over the val cases."""

    count: int = 0
    loss_sums: dict[str, float] = field(default_factory=dict)
    reference_sums: dict[str, float] = field(default_factory=dict)
    #: The objective terms of every validation case, scored by the same code
    #: the final evaluation runs.
    objective_cases: list[PatientObjectiveTerms] = field(default_factory=list)


class ValidationMixin(TrainerState):
    """Build, run and cache the validation passes; smooth the selection metric."""

    def _validation_dataset(self, config: ExperimentConfig) -> Dataset:
        """The deterministic validation set, loaded once and cached.

        Raises:
            RuntimeError: When the split cannot be loaded or is empty. Model
                selection, early stopping and pruning all rank on this data;
                a run without it would silently select on the training loss,
                so it fails here instead (checked at run start, see ``run``).
        """
        if self._cached_val_dataset is None:
            val_path = config.data.val_path
            if val_path is None:
                msg = (
                    "data.val_path is not configured; validation runs full-volume "
                    "inference on the validation split and cannot proceed without it"
                )
                raise RuntimeError(msg)
            try:
                dataset = self._data_port.load_validation(val_path)
            except Exception as exc:
                msg = (
                    "Validation split could not be loaded from "
                    f"{config.data.val_path}: {exc}. Training selects its best "
                    "checkpoint on this split, so it is required."
                )
                raise RuntimeError(msg) from exc
            if isinstance(dataset, Sized) and len(dataset) == 0:
                msg = (
                    f"Validation split at {config.data.val_path} is empty. "
                    "Training selects its best checkpoint on this split, so at "
                    "least one case is required."
                )
                raise RuntimeError(msg)
            self._cached_val_dataset = dataset
        return self._cached_val_dataset

    def _fast_validation_dataset(self, config: ExperimentConfig) -> object | None:
        """Cached tier-1 dataset: one fixed patch per validation patient.

        ``None`` when the tier is disabled, when the data port predates it, or
        when the split cannot be loaded — tier 1 is an observability aid, so it
        degrades quietly rather than taking a run down. Tier 2 already fails
        loudly if the validation split is unusable.
        """
        settings = config.evaluation.fast_validation
        if not settings.enabled:
            return None
        if self._cached_fast_val_dataset is not None:
            return self._cached_fast_val_dataset
        loader = getattr(self._data_port, "load_fast_validation", None)
        if not callable(loader) or config.data.val_path is None:
            return None
        patch_size = settings.patch_size or config.cropping.resolved_patch_size
        try:
            dataset = loader(config.data.val_path, tuple(patch_size))
        except Exception as exc:  # noqa: BLE001 - tier 1 must never fail a run
            logger.warning(
                "Fast (patch) validation unavailable, continuing without it: %s", exc
            )
            return None
        self._cached_fast_val_dataset = dataset
        return dataset

    def _compute_fast_validation_epoch(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
    ) -> dict[str, float]:
        """Loss of the training objective on one fixed patch per patient.

        Deliberately loss-only and deliberately on a patch: this is the number
        that is comparable with ``train/loss_total`` (same support, same body
        fraction), which the full-volume tier-2 loss is not. Recovery
        coefficients are not computed here — RC on a patch is not the quantity
        the study scores, and nothing in this tier may reach selection.
        """
        dataset = self._fast_validation_dataset(config)
        if dataset is None:
            return {}
        batches, has_batches = _iter_validation_batches(
            dataset, batch_size=1, num_workers=0, pin_memory=False
        )
        if not has_batches:
            return {}

        core = dist.unwrap_model(model)
        mode_snapshot = self._snapshot_training_modes(core)
        core.eval()
        sums: dict[str, float] = {}
        count = 0
        try:
            with torch.no_grad():
                for batch in batches:
                    prediction = core(
                        _model_input(_batch_tensor(batch, "input", device))
                    )
                    _loss, breakdown = loss_fn(
                        prediction,
                        _batch_tensor(batch, "target", device),
                        _batch_tensor(batch, "seg", device),
                        _batch_tensor(batch, "body_mask", device),
                        lesion_map=_batch_lesion_map(batch, device),
                    )
                    count += 1
                    _accumulate(sums, breakdown)
        finally:
            self._restore_training_modes(mode_snapshot)
        if count == 0:
            return {}
        return {f"val/patch/{name}": value / count for name, value in sums.items()}

    def _precheck_validation(self, config: ExperimentConfig) -> None:
        """Fail before any artifact is written when the val split is unusable."""
        dataset = self._validation_dataset(config)
        size = len(dataset) if isinstance(dataset, Sized) else -1
        logger.info(
            "Validation split ready: %s cases at %s (full-volume validation "
            "every %s epoch(s))",
            size if size >= 0 else "?",
            config.data.val_path,
            config.evaluation.validate_every_n_epochs,
        )

    def _accumulate_validation(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
        validation_batches: Iterable[Mapping[str, object]],
    ) -> _ValidationSums:
        """One no-grad, seam-free full-volume inference per validation case.

        Every number the epoch reports — the sampled loss, the fixed-weight
        reference loss and the recovery metrics — comes from the same
        prediction, made the way the final evaluation makes it
        (:func:`predict_volume` with its sliding-window fallback on OOM). No
        random crop is involved, so two passes on identical weights give
        identical metrics.
        """
        reference_loss_fn = self._resolve_reference_loss(config, device)
        roi = _inference_roi_size(config)
        overlap = float(getattr(config.evaluation, "inference_overlap", 0.25))
        min_lesion_voxels = _min_lesion_voxels(config)

        mode_snapshot = self._snapshot_training_modes(model)
        model.eval()
        sums = _ValidationSums()
        try:
            with torch.no_grad():
                for batch in validation_batches:
                    target = _batch_tensor(batch, "target", device)
                    seg = _batch_tensor(batch, "seg", device)
                    body_mask = _batch_tensor(batch, "body_mask", device)
                    lesion_map = _batch_lesion_map(batch, device)

                    prediction = predict_volume(
                        model=model,
                        model_input=_model_input(_batch_tensor(batch, "input", device)),
                        roi_size=roi,
                        overlap=overlap,
                        shifted_enabled=False,
                        full_volume=True,
                        body_mask=body_mask,
                    )
                    _loss, breakdown = loss_fn(
                        prediction, target, seg, body_mask, lesion_map=lesion_map
                    )
                    sums.count += 1
                    _accumulate(sums.loss_sums, breakdown)

                    if reference_loss_fn is not None:
                        if lesion_map is None:
                            self._warn_reference_loss_without_lesion_map(config)
                        _ref_loss, ref_breakdown = reference_loss_fn(
                            prediction, target, seg, body_mask, lesion_map=lesion_map
                        )
                        _accumulate(sums.reference_sums, ref_breakdown)

                    sums.objective_cases.extend(
                        compute_objective_terms(
                            prediction,
                            target,
                            body_mask,
                            lesion_map,
                            min_lesion_voxels=min_lesion_voxels,
                        )
                    )
        finally:
            self._restore_training_modes(mode_snapshot)
        return sums

    def _compute_validation_epoch(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
    ) -> dict[str, float]:
        """Full-volume validation over the whole (unsharded) validation set."""
        model = dist.unwrap_model(model)
        validation_batches, has_batches = _iter_validation_batches(
            self._validation_dataset(config),
            batch_size=1,
            num_workers=0,
            pin_memory=False,
        )
        if not has_batches:
            msg = "Validation split produced no batches"
            raise RuntimeError(msg)
        sums = self._accumulate_validation(
            config, model, loss_fn, device, validation_batches
        )
        if sums.count == 0:
            msg = "Validation split produced no cases"
            raise RuntimeError(msg)
        return self._assemble_validation_metrics(
            config,
            sums.count,
            sums.loss_sums,
            sums.reference_sums,
            sums.objective_cases,
        )

    def _maybe_validate(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
        global_epoch: int,
    ) -> dict[str, float]:
        """Validate on schedule, else re-report the most recent metrics.

        Every trial refreshes on the same epoch schedule, so the values
        Hyperband compares at a rung were produced the same way.
        """
        every = max(1, int(config.evaluation.validate_every_n_epochs))
        # Keyed on the GLOBAL epoch index, not a per-process counter. The
        # counter was reset to 0 by run() and never restored from the resume
        # bundle, so a job preempted after epoch 6 validated at 7, 12, 17...
        # instead of 10, 15, 20... — a disjoint set of epochs, a different
        # best_model.pt, and a selection_history mixing two grids. Which
        # weights ship then depended on where SLURM happened to preempt.
        due = global_epoch % every == 0
        self._val_epoch_counter += 1
        if due or self._last_val_metrics is None:
            self._val_fresh = True
            self._last_val_metrics = self._compute_validation_epoch(
                config, model, loss_fn, device
            )
        else:
            self._val_fresh = False
        return dict(self._last_val_metrics)

    def _smooth_selection_metric(self, config: ExperimentConfig, raw: float) -> float:
        """Median of the last N fresh validation values of the selection metric.

        N is ``evaluation.selection_smoothing_window``; 1 returns *raw*
        unchanged. A re-reported epoch (no fresh validation) neither extends
        the window nor changes its median, so the value it hands to the
        pruner is exactly the one the last validation epoch handed it.
        """
        window = max(1, int(config.evaluation.selection_smoothing_window))
        if self._val_fresh:
            self._selection_history.append(float(raw))
        if window == 1 or not self._selection_history:
            return float(raw)
        return float(statistics.median(self._selection_history[-window:]))

    @staticmethod
    def _assemble_validation_metrics(
        config: ExperimentConfig,
        count: int,
        loss_sums: dict[str, float],
        reference_sums: dict[str, float],
        objective_cases: list[PatientObjectiveTerms],
    ) -> dict[str, float]:
        """Average the accumulated sums into the per-epoch metric dict."""
        metrics = {f"val/{name}": value / count for name, value in loss_sums.items()}
        metrics.update(
            {f"val/ref/{name}": value / count for name, value in reference_sums.items()}
        )
        metrics.update(_objective_validation_metrics(config, objective_cases))
        return metrics

    def _warn_reference_loss_without_lesion_map(
        self,
        config: ExperimentConfig,
    ) -> None:
        """Warn once when the pruning ruler loses its organ terms.

        PVCLoss skips the kidney / lesion / false-hotspot terms when no lesion
        map reaches the batch (``data.lesion_map_key`` unset), so a reference
        loss that weights them silently collapses to body/other L1 — still
        comparable between trials, but a much weaker proxy for an objective
        built on kidney and lesion recovery. Loud enough to notice, once.
        """
        if self._warned_reference_loss_lesion_map:
            return
        reference = config.optimization.prune_reference_loss
        if reference is None:
            return
        organ_weight = (
            reference.pvc.weight_l1_kidney
            + reference.pvc.weight_l1_lesion
            + reference.pvc.weight_false_hotspot
        )
        if organ_weight <= 0.0:
            return
        self._warned_reference_loss_lesion_map = True
        logger.warning(
            "prune_reference_loss weights kidney/lesion/false-hotspot terms but "
            "the validation batches carry no lesion map (data.lesion_map_key is "
            "unset) — the pruning metric reduces to the body/other L1 terms."
        )

    def _resolve_reference_loss(
        self,
        config: ExperimentConfig,
        device: torch.device,
    ) -> CompositeLoss | None:
        """Return the fixed-weight validation loss, or None when unconfigured.

        ``optimization.prune_reference_loss`` exists so the scalar handed to the
        Optuna pruner is comparable *between* trials — see its config docstring.
        The module is cached across trials because the weighting is a property
        of the study, not of the trial; the cache key is the serialised
        weighting so an edited config never silently reuses the old module.
        """
        reference_config = config.optimization.prune_reference_loss
        if reference_config is None:
            self._reference_loss_fn = None
            self._reference_loss_spec = None
            return None

        spec = (reference_config.model_dump_json(), str(device))
        if self._reference_loss_fn is None or self._reference_loss_spec != spec:
            # PVCLoss registers buffers (the Gaussian kernel of the blurred
            # gradient term), so the module has to follow the model's device.
            self._reference_loss_fn = CompositeLoss(reference_config).to(device)
            self._reference_loss_spec = spec
        return self._reference_loss_fn
