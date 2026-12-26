"""Per-run state shared by the Trainer and its mixins, plus batch helpers."""

import math
from collections.abc import Mapping

import torch
from monai.data.meta_tensor import MetaTensor
from torch import Tensor
from torch.utils.data import Dataset

from spectro_nn.application.evaluator import Evaluator
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.optimizers import ADAM, OPTIMIZER_NAMES
from spectro_nn.ports.data_port import DataPort
from spectro_nn.ports.dataset_check_port import DatasetCheckPort
from spectro_nn.ports.tracking_port import TrackingPort


def _model_input(tensor: Tensor) -> Tensor:
    """Strip MONAI's ``MetaTensor`` wrapper before it reaches the model.

    ``torch.compile``'s AOTAutograd fails to dispatch ``aten.detach`` on
    ``MetaTensor`` (its ``__torch_function__`` override conflicts with the
    saved-tensor detach step), so the model must see a plain ``Tensor``.
    """
    return tensor.as_tensor() if isinstance(tensor, MetaTensor) else tensor


def _batch_lesion_map(
    batch: Mapping[str, object], device: torch.device
) -> Tensor | None:
    """Return the batch's lesion-map tensor on *device*, or None if absent.

    The lesion map is an optional auxiliary volume (present only when
    ``data.lesion_map_key`` is configured) used by the PVC kidney/lesion L1.
    """
    lesion_map = batch.get("lesion_map")
    if isinstance(lesion_map, Tensor):
        return lesion_map.to(device)
    return None


class TrainerState:
    """Attributes the Trainer mixins share; ``Trainer.__init__`` sets them.

    The first group lives as long as the Trainer (a search reuses one for every
    trial); :meth:`_reset_run_state` clears the second group at the start of
    every run.
    """

    _data_port: DataPort
    _tracking_port: TrackingPort
    _evaluator: Evaluator | None
    _dataset_check_port: DatasetCheckPort | None
    """Start-of-run dataset check; ``None`` skips it with a warning."""
    _cached_val_dataset: Dataset | None
    """Deterministic validation set, identical for every trial of a search."""
    _cached_fast_val_dataset: object | None
    """Tier-1 patch validation set."""
    _reference_loss_fn: CompositeLoss | None
    """Fixed-weight validation loss for ``prune_metric=reference_loss``."""
    _reference_loss_spec: tuple[str, str] | None
    """Weighting ``_reference_loss_fn`` was built for, so a change rebuilds it."""
    _warned_reference_loss_lesion_map: bool
    _train_shuffle_generator: torch.Generator | None
    """Seeded per run; keeps the shuffle independent of other RNG consumers."""
    _grokking_trace_failed: bool
    """Set after the first failed trace write, so the warning appears once."""
    _validation_trace_failed: bool

    _last_val_metrics: dict[str, float] | None
    """Most recent full-volume metrics, re-reported between validations."""
    _val_epoch_counter: int
    _val_fresh: bool
    """Whether this epoch's validation ran rather than being re-reported."""
    _last_fast_loss: float | None
    """Last tier-1 patch loss, for the optional plateau-LR signal."""
    _selection_history: list[float]
    """Raw selection metric of every fresh pass; its windowed median selects."""
    _selection_metric_key: str | None
    """The ``val/...`` series selection ran on."""
    _best_selection_metric: float | None
    """Smoothed value ``best_model.pt`` was written at."""

    def _reset_run_state(self) -> None:
        """Clear the per-run state; the validation dataset caches stay."""
        self._last_val_metrics = None
        self._val_epoch_counter = 0
        self._val_fresh = False
        self._selection_history = []
        self._last_fast_loss = None
        self._selection_metric_key = None
        self._best_selection_metric = None

    @staticmethod
    def _snapshot_training_modes(
        model: torch.nn.Module,
    ) -> dict[torch.nn.Module, bool]:
        """Capture module-level train/eval flags for later restoration."""
        return {module: module.training for module in model.modules()}

    @staticmethod
    def _restore_training_modes(modes: dict[torch.nn.Module, bool]) -> None:
        """Restore module-level train/eval flags from a previous snapshot."""
        for module, is_training in modes.items():
            module.train(is_training)

    @staticmethod
    def _regulariser_fingerprint(config: ExperimentConfig) -> tuple[str, float]:
        """``(optimizer_type, weight_decay)`` as plain scalars for the bundle.

        Coerced rather than stored raw: the bundle is pickled, so anything
        that is not a primitive either fails the write outright or pins an
        unrelated class into the checkpoint. The name is checked against the
        optimizers that actually exist, so an unrecognised value records as
        the default rather than claiming to be a regulariser nothing can
        build. Either way the fallback is the pre-weight-decay behaviour —
        which is exactly what a bundle written before these keys existed
        already means.
        """
        try:
            name = str(config.training.optimizer_type).lower()
            decay = float(config.training.weight_decay)
        except (AttributeError, TypeError, ValueError):
            return ADAM, 0.0
        if name not in OPTIMIZER_NAMES or not math.isfinite(decay) or decay < 0.0:
            return ADAM, 0.0
        return name, decay
