"""Pick the compute device a run should use when none is named.

Torch is imported inside the function, not at module level, so the config
schema can resolve ``runtime.device=auto`` without making every config import
pay for torch.
"""

from __future__ import annotations


def best_available_device() -> str:
    """``cuda`` when a GPU is visible, else ``mps`` on Apple silicon, else ``cpu``."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
