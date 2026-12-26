"""Model checkpoint I/O utilities."""

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    model: nn.Module,
    save_dir: Path,
    filename: str,
) -> Path:
    """Save model state dict to disk.

    Args:
        model: Trained module to serialise.
        save_dir: Directory to write checkpoint into (created if missing).
        filename: Stem for the checkpoint file (e.g. "model_epoch_10").

    Returns:
        Absolute path to the saved checkpoint file (.pt).

    Raises:
        OSError: If save directory cannot be created.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # torch.compile wraps the module; saving the original keeps checkpoint
    # keys free of the `_orig_mod.` prefix so eager models can load them.
    model = getattr(model, "_orig_mod", model)

    checkpoint_path = save_dir / f"{filename}.pt"
    torch.save(model.state_dict(), checkpoint_path)
    return checkpoint_path


def save_state_dict(
    state_dict: dict[str, torch.Tensor],
    save_dir: Path,
    filename: str,
) -> Path:
    """Save a pre-gathered state dict to disk.

    Companion to :func:`save_checkpoint` for the distributed path where the
    full-weight state dict is collected separately (e.g. FSDP all-gather) before
    only rank 0 writes it.

    Args:
        state_dict: Full model state dict to serialise.
        save_dir: Directory to write checkpoint into (created if missing).
        filename: Stem for the checkpoint file (e.g. "best_model").

    Returns:
        Absolute path to the saved checkpoint file (.pt).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / f"{filename}.pt"
    torch.save(state_dict, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    model: nn.Module,
    load_dir: Path,
    filename: str,
) -> nn.Module:
    """Load model state dict from disk into model.

    Args:
        model: Module instance whose architecture matches the checkpoint.
        load_dir: Directory containing the checkpoint file.
        filename: Stem for the checkpoint file (e.g. "model_epoch_10").

    Returns:
        The model with loaded weights (modified in-place).

    Raises:
        FileNotFoundError: If checkpoint does not exist.
        RuntimeError: If state dict is incompatible with model.
    """
    checkpoint_path = Path(load_dir) / f"{filename}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model.load_state_dict(read_checkpoint_state_dict(load_dir, filename), strict=True)
    return model


def read_checkpoint_state_dict(
    load_dir: Path,
    filename: str,
) -> dict[str, Any]:
    """Read a model state dict from disk without loading it into a module.

    Split out of :func:`load_checkpoint` because a sharded (FSDP) module cannot
    take a plain ``load_state_dict``: it has to be handed the full state dict
    inside a ``FULL_STATE_DICT`` context, by every rank, via
    ``distributed.load_full_state_dict_into_model``. That caller needs the
    tensors, not a loaded model.

    Args:
        load_dir: Directory containing the checkpoint file.
        filename: Stem for the checkpoint file (e.g. "best_model").

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    checkpoint_path = Path(load_dir) / f"{filename}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, weights_only=True, map_location="cpu")


def save_training_state(
    save_dir: Path,
    state: dict[str, Any],
    filename: str = "latest",
) -> Path:
    """Atomically write a full training-resume state bundle to disk.

    Writes to a temp file in the same directory first, then ``rename``s it
    into place — a kill mid-write (e.g. SLURM preemption) leaves the previous
    ``latest.pt`` intact instead of a truncated file.

    Args:
        save_dir: Directory to write the bundle into (created if missing).
        state: Full resume bundle (model/optimizer/scheduler/scaler state
            dicts, epoch, counters, RNG states, ...).
        filename: Stem for the checkpoint file.

    Returns:
        Absolute path to the saved bundle file (.pt).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    final_path = save_dir / f"{filename}.pt"
    tmp_path = save_dir / f"{filename}.pt.tmp"
    torch.save(state, tmp_path)
    Path(tmp_path).replace(final_path)
    return final_path


def load_training_state(load_dir: Path, filename: str = "latest") -> dict[str, Any]:
    """Load a full training-resume state bundle from disk.

    Args:
        load_dir: Directory containing the checkpoint file.
        filename: Stem for the checkpoint file.

    Returns:
        The resume bundle as saved by :func:`save_training_state`.

    Raises:
        FileNotFoundError: If the bundle does not exist.
    """
    checkpoint_path = Path(load_dir) / f"{filename}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Training state not found: {checkpoint_path}")
    return torch.load(checkpoint_path, weights_only=False, map_location="cpu")
