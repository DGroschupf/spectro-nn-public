"""Read a folder of saved prediction NPZs into named arrays.

The only place that knows how an inference archive is laid out on disk. Key
resolution is alias-based because the archives were written by several
generations of the pipeline; every alias tuple below is covered by
``tests/core/test_volume_role_registry.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectro_nn.core.preprocessing_version import (
    observed_version,
    stale_prediction_message,
)


def _load_preds_npz(npz_path: Path) -> dict[str, np.ndarray]:
    """Load and return all arrays from one prediction NPZ.

    Warns on an archive written by a superseded preprocessing version, the
    same rule the dosimetry reader applies — this is the command most likely
    to be pointed at an old export, since re-scoring saved predictions is its
    entire purpose, and it used to score them silently.
    """
    with np.load(npz_path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    message = stale_prediction_message(npz_path.name, observed_version(data))
    if message is not None:
        print(message)
    return data


# NPZ key candidates per volume, in this command's priority order (module
# constants so the alias-drift test can pin coverage and ordering).
_PREDICTION_KEYS = ("inference", "pred")

# Fallback only: with a composed config the command reads exactly
# ``data.volumes.target``. ``true_act_conc`` before ``smi_map`` matches the
# dosimetry reader's ``auto`` rule for archives that carry both.
_TARGET_KEYS = ("target", "true_act_conc", "smi_map", "true")

_SEG_KEYS = ("segmentation", "seg")

_BODY_MASK_KEYS = ("segmentation_body", "body_mask")

_LESION_MAP_KEYS = ("lesion_maps", "lesion_map")


def _npz_get(data: dict[str, np.ndarray], *keys: str) -> np.ndarray | None:
    for k in keys:
        if k in data:
            return data[k]
    return None
