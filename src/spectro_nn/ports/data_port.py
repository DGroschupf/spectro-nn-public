"""Data-access port for loading SPECT/PET training and evaluation volumes."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from torch.utils.data import Dataset


@runtime_checkable
class DataPort(Protocol):
    """Contract for supplying PyTorch Datasets backed by NIfTI or NPZ volumes.

    Each ``Dataset`` item is a ``dict[str, Tensor]`` with keys matching the
    constants defined in ``spectro_nn.core.data.transforms``. The canonical
    model input tensor is always exposed as ``"input"`` after any configured
    channel concatenation, and supervision keys include ``"target"``,
    ``"seg"``, and ``"body_mask"``.
    """

    def load_train(self, path: Path) -> Dataset:
        """Return a training Dataset backed by the given directory."""
        ...

    def load_validation(self, path: Path) -> Dataset:
        """Return a validation Dataset backed by the given directory."""
        ...

    def load_eval(self, path: Path) -> Dataset:
        """Return an evaluation Dataset backed by the given directory."""
        ...

    def normalization_scale(self, key: str) -> float | None:
        """Return the persisted global-percentile scale for ``key`` or ``None``.

        Lets consumers denormalize predictions/targets to physical space without
        reconstructing the artifact path from config. Returns ``None`` when the
        normalization method is not ``global_percentile`` or no scale is known.
        """
        ...
