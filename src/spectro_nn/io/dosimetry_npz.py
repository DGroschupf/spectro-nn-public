"""Read a dosimetry timepoint folder: NPZ archives -> named volumes.

The only place that knows how a timepoint series is laid out on disk — the
``*_<hours>h.npz`` filename convention, which array name holds which volume,
and how to normalise a stale or oddly-shaped array. ``core.dosimetry`` never
touches the filesystem; ``application.dosimetry`` receives arrays from here.

Key resolution is alias-based because the archives were written by several
generations of the pipeline. Every alias tuple below is covered by
``tests/core/test_volume_role_registry.py`` against
``spectro_nn.core.volume_roles.DEFAULT_ROLE_ALIASES``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from spectro_nn.core.dosimetry.grid import _VOLUME_NDIM
from spectro_nn.core.preprocessing_version import (
    observed_version,
    stale_prediction_message,
)

logger = logging.getLogger(__name__)

_TP_RE = re.compile(r"(\d+(?:\.\d+)?)h", re.IGNORECASE)


def _timepoint_from_path(p: Path) -> float:
    """Extract hours post-injection from a filename stem."""
    m = _TP_RE.search(p.stem)
    if m:
        return float(m.group(1))
    msg = (
        f"cannot extract timepoint (hours) from filename '{p.name}'. "
        "Name must contain a number immediately followed by 'h', e.g. '24h', '48.5h'."
    )
    raise ValueError(msg)


def _pick_key(data: dict, *candidates: str) -> str | None:
    """Return the first candidate key present in data, or None."""
    for k in candidates:
        if k in data:
            return k
    return None


# NPZ key candidates per volume, in this command's priority order. Kept as
# module constants so the alias-drift test can pin both coverage and ordering
# against ``spectro_nn.core.volume_roles.DEFAULT_ROLE_ALIASES``.
TRUE_SOURCE_AUTO = "auto"


TRUE_SOURCE_CHOICES = (TRUE_SOURCE_AUTO, "true_act_conc", "smi_map")


_AUTO_TRUE_KEYS = ("true_act_conc", "smi_map", "true")


# The "uncorrected" baseline every dose comparison is measured against, so the
# order matters: it must be the volume the NETWORK actually saw. The configured
# model input is ``recon_act_conc`` (configs/hydra/data/*.yaml), and
# ``spectro infer`` copies every source array through, so an archive can carry
# the noiseless reconstruction too. Preferring that one silently scored the
# model against a volume it was never given: on one archive the reported
# "uncorrected recon is 40% high, model removes 25% of it" became "recon is 2%
# high, model is 2.9% WORSE than doing nothing", with nothing in the result
# JSON to tell the two runs apart. Noiseless goes last: a usable fallback only
# when no real reconstruction is present.
_AUTO_INPUT_KEYS = ("recon_act_conc", "input", "recon_noiseless_act_conc")


#: Where ``load_npz`` records which key it resolved as the baseline.
_INPUT_KEY_FIELD = "_input_key"


_AUTO_LESION_MAP_KEYS = ("lesion_maps", "lesion_map")


_AUTO_PREDICTION_KEYS = ("inference", "prediction")


def resolve_input_key(data: dict) -> str | None:
    """Return the NPZ key used as the uncorrected baseline, or None if absent.

    Exposed so the dosimetry result can record which array it scored against:
    without it, two runs over the same folder that resolved different baselines
    produce indistinguishable JSON.

    Works on a raw archive and on a dict already normalised by ``load_npz``.
    The normalisation copies the chosen array to ``"input"``, which would
    otherwise be all a post-load lookup could report, so ``load_npz`` stashes
    the key it actually picked under ``_INPUT_KEY_FIELD``.
    """
    stashed = data.get(_INPUT_KEY_FIELD)
    if stashed is not None:
        return str(stashed)
    return _pick_key(data, *_AUTO_INPUT_KEYS)


def resolve_true_key(data: dict, true_source: str = TRUE_SOURCE_AUTO) -> str | None:
    """Return the NPZ key that ``true_source`` selects, or None if absent."""
    if true_source == TRUE_SOURCE_AUTO:
        return _pick_key(data, *_AUTO_TRUE_KEYS)
    return _pick_key(data, true_source)


def _as_3d(arr: np.ndarray, key: str, path: Path) -> np.ndarray:
    """Squeeze singleton channel/batch axes so every volume indexes like a mask."""
    a = np.squeeze(np.asarray(arr))
    if a.ndim != _VOLUME_NDIM:
        msg = (
            f"array '{key}' in {path.name} is not a 3-D volume "
            f"(shape {np.asarray(arr).shape}, squeezed to {a.shape})."
        )
        raise ValueError(msg)
    return a


def _warn_if_stale_prediction(data: dict, path: Path) -> None:
    """Warn when a prediction predates the inference preprocessing fix.

    Predictions written before that fix were computed with the CT channel fed
    as raw Hounsfield units, so the network ran far outside its trained input
    range. The resulting activity curves are not merely offset — they are flat
    or rising in time — so no rescaling recovers them and every quantity derived
    here is meaningless. See ``docs/inference-preprocessing-bug.md``.

    The check itself lives in ``core.preprocessing_version`` so every reader of
    a prediction archive applies the same rule.
    """
    message = stale_prediction_message(path.name, observed_version(data))
    if message is not None:
        print(message)


def _normalise_lesion_map(
    data: dict[str, np.ndarray], path: Path, require_lesion_map: bool
) -> None:
    """Set ``data['lesion_map']``/``data['segmentation']`` in place, or raise.

    ``require_lesion_map=False`` tolerates a missing lesion map as long as
    ``segmentation`` is present, since that is the only remaining source of
    kidney anatomy (see ``build_roi_masks``).
    """
    lm_key = _pick_key(data, *_AUTO_LESION_MAP_KEYS)
    if lm_key is None and require_lesion_map:
        msg = (
            f"no lesion map in {path.name}. Expected 'lesion_maps' or "
            f"'lesion_map' — every ROI in this pass is defined relative to the "
            f"lesions. Available: {list(data.keys())}"
        )
        raise ValueError(msg)
    if lm_key is not None:
        data["lesion_map"] = _as_3d(data[lm_key], lm_key, path)
    if "segmentation" in data:
        data["segmentation"] = _as_3d(data["segmentation"], "segmentation", path)
    if lm_key is None and "segmentation" not in data:
        msg = (
            f"no lesion map and no segmentation in {path.name} — with "
            "require_lesion_map=False, kidney ROIs still need 'segmentation' "
            f"(TotalSegmentator). Available: {list(data.keys())}"
        )
        raise ValueError(msg)


def load_npz(
    path: Path,
    true_source: str = TRUE_SOURCE_AUTO,
    require_lesion_map: bool = True,
) -> dict[str, np.ndarray]:
    """Load and validate a single .npz file, normalising array key names.

    ``true_source`` picks which ground-truth array becomes ``true``:
    ``"auto"`` prefers ``true_act_conc`` over ``smi_map`` (both may be
    present), or pass ``"true_act_conc"`` / ``"smi_map"`` to pin one.

    ``require_lesion_map=False`` (real patient data, e.g. no lesion
    annotations at all) tolerates a missing ``lesion_map``/``lesion_maps``
    array as long as ``segmentation`` is present — ``build_roi_masks`` then
    falls back to TotalSegmentator kidney labels and skips every lesion/marrow
    ROI that depends on lesion voxels.
    """
    if not path.exists():
        msg = f"file not found: {path}"
        raise FileNotFoundError(msg)
    if path.suffix != ".npz":
        msg = f"expected .npz file, got: {path}"
        raise ValueError(msg)
    if true_source not in TRUE_SOURCE_CHOICES:
        msg = f"unknown true_source '{true_source}'. Choices: {TRUE_SOURCE_CHOICES}"
        raise ValueError(msg)

    data = dict(np.load(path, allow_pickle=False))

    # Normalise input key -> 'input'
    input_key = _pick_key(data, *_AUTO_INPUT_KEYS)
    if input_key is None:
        msg = (
            f"no input array in {path.name}. "
            f"Expected one of: {', '.join(_AUTO_INPUT_KEYS)}. "
            f"Available: {list(data.keys())}"
        )
        raise ValueError(msg)
    data["input"] = _as_3d(data[input_key], input_key, path)
    # Provenance for the result JSON. Underscore-prefixed, matching the
    # convention the "available keys" error message below already filters on,
    # so it never reads as a volume.
    data[_INPUT_KEY_FIELD] = np.asarray(input_key)

    # Normalise prediction key -> 'prediction' (optional)
    pred_key = _pick_key(data, *_AUTO_PREDICTION_KEYS)
    if pred_key:
        data["prediction"] = _as_3d(data[pred_key], pred_key, path)
        _warn_if_stale_prediction(data, path)

    # Normalise ground truth key -> 'true'. A pinned source that is missing is
    # an error: silently dropping it produced dosimetry JSON without any
    # true/pred-vs-true comparison and no hint why.
    true_key = resolve_true_key(data, true_source)
    if true_key is None and true_source != TRUE_SOURCE_AUTO:
        msg = (
            f"ground-truth array '{true_source}' not found in {path.name}. "
            f"Available: {sorted(k for k in data if not k.startswith('_'))}"
        )
        raise ValueError(msg)
    if true_key:
        data["true"] = _as_3d(data[true_key], true_key, path)

    _normalise_lesion_map(data, path, require_lesion_map)

    # ROI masks come from lesion_map/segmentation, so every volume they index
    # must share their grid.
    ref_shape = (
        data["lesion_map"].shape if "lesion_map" in data else data["segmentation"].shape
    )
    for key in ("input", "prediction", "true", "segmentation"):
        if key in data and data[key].shape != ref_shape:
            msg = (
                f"'{key}' in {path.name} has shape {data[key].shape}, "
                f"but 'lesion_map' has {ref_shape} — cannot mask ROIs."
            )
            raise ValueError(msg)

    return data
