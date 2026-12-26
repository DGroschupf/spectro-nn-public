"""Model registry adapter using local file storage and torch.save/torch.load."""

from pathlib import Path

from torch import nn

from spectro_nn.io.model_io import load_checkpoint, save_checkpoint


class ModelRegistryAdapter:
    """Local filesystem-backed model registry satisfying ``ModelRegistryPort``.

    Persists trained model checkpoints as PyTorch state dicts (.pt files) in
    a specified artifact directory. Follows naming convention:
    ``{model_name}.pt``.
    """

    def save(
        self,
        model: nn.Module,
        artifact_path: Path,
        model_name: str,
    ) -> Path:
        """Save model checkpoint to disk.

        Args:
            model: Trained module to persist.
            artifact_path: Directory for checkpoints (created if missing).
            model_name: Checkpoint identifier (e.g. "unet_best").

        Returns:
            Absolute path to the written checkpoint.
        """
        return save_checkpoint(model, artifact_path, model_name)

    def load(
        self,
        model: nn.Module,
        artifact_path: Path,
        model_name: str,
    ) -> nn.Module:
        """Load checkpoint weights into model.

        Args:
            model: Module instance to load weights into.
            artifact_path: Directory containing the checkpoint.
            model_name: Checkpoint identifier (e.g. "unet_best").

        Returns:
            The model with loaded weights.
        """
        return load_checkpoint(model, artifact_path, model_name)
