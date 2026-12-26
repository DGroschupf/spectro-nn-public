"""Core domain package containing model, loss, metric, and data logic.

Re-exports are **lazy** (PEP 562): ``spectro_nn.core.data`` / ``losses`` /
``metrics`` / ``networks`` drag torch + MONAI (seconds of import time), while
``spectro_nn.core.volume_roles`` and ``spectro_nn.core.memory_model`` are
stdlib/numpy-only and are imported by the torch-free config layer, the
``spectro db`` CLI and the Streamlit frontend. Resolving the heavy names on
first attribute access keeps ``import spectro_nn.core.<light>`` light.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # IDE / type-checker view of the eager API
    from spectro_nn.core.data import apply_alternating_noise
    from spectro_nn.core.losses import CompositeLoss, PVCLoss
    from spectro_nn.core.metrics import (
        compute_cnr_region,
        compute_contrast_ratio,
        compute_contrast_recovery,
        compute_dice_map,
        compute_gaussblurred_gradient,
        compute_hotcore_rc,
        compute_nmae_body,
        compute_recovery_coefficient,
        compute_vaa,
        compute_voxelwise_rc,
        dilate_mask,
    )
    from spectro_nn.core.networks import build_model

# name -> submodule that defines it
_LAZY: dict[str, str] = {
    "apply_alternating_noise": "spectro_nn.core.data",
    "CompositeLoss": "spectro_nn.core.losses",
    "PVCLoss": "spectro_nn.core.losses",
    "compute_cnr_region": "spectro_nn.core.metrics",
    "compute_contrast_ratio": "spectro_nn.core.metrics",
    "compute_contrast_recovery": "spectro_nn.core.metrics",
    "compute_dice_map": "spectro_nn.core.metrics",
    "compute_gaussblurred_gradient": "spectro_nn.core.metrics",
    "compute_hotcore_rc": "spectro_nn.core.metrics",
    "compute_nmae_body": "spectro_nn.core.metrics",
    "compute_recovery_coefficient": "spectro_nn.core.metrics",
    "compute_vaa": "spectro_nn.core.metrics",
    "compute_voxelwise_rc": "spectro_nn.core.metrics",
    "dilate_mask": "spectro_nn.core.metrics",
    "build_model": "spectro_nn.core.networks",
}

__all__ = [
    "CompositeLoss",
    "PVCLoss",
    "apply_alternating_noise",
    "build_model",
    "compute_cnr_region",
    "compute_contrast_ratio",
    "compute_contrast_recovery",
    "compute_dice_map",
    "compute_gaussblurred_gradient",
    "compute_hotcore_rc",
    "compute_nmae_body",
    "compute_recovery_coefficient",
    "compute_vaa",
    "compute_voxelwise_rc",
    "dilate_mask",
]


def __getattr__(name: str) -> object:
    module_name = _LAZY.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})
