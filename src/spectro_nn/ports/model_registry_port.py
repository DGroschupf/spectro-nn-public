"""Model registry port for persisting and restoring trained checkpoints."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from torch import nn


@runtime_checkable
class ModelRegistryPort(Protocol):
    """Contract for saving and loading trained ``nn.Module`` checkpoints."""

    def save(
        self,
        model: nn.Module,
        artifact_path: Path,
        model_name: str,
    ) -> Path:
        """Persist a model's state dict and return the path written.

        Args:
            model:         Trained module to serialise.
            artifact_path: Directory to write the checkpoint into.
            model_name:    File stem used for the checkpoint filename.

        Returns:
            Absolute path to the written checkpoint file.
        """
        ...

    def load(
        self,
        model: nn.Module,
        artifact_path: Path,
        model_name: str,
    ) -> nn.Module:
        """Load weights from a checkpoint into ``model`` and return it.

        Args:
            model:         Module instance whose architecture matches the checkpoint.
            artifact_path: Directory containing the checkpoint file.
            model_name:    File stem identifying the checkpoint.

        Returns:
            The model with weights loaded in-place.
        """
        ...
