"""Load NPZ volumes for visualization. Handles denormalization."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import streamlit as st

if TYPE_CHECKING:
    import nibabel as nib


def list_run_inferences(run_dir: Path) -> list[Path]:
    """All inference .npz files under run_dir's eval inference folder."""
    if not run_dir.exists():
        return []
    candidates = sorted(run_dir.rglob("*.npz"))
    return [p for p in candidates if p.is_file()]


@st.cache_data(show_spinner=False, max_entries=24)
def _load_npz_cached(path_str: str, mtime_ns: int) -> dict[str, np.ndarray]:
    with np.load(path_str) as data:
        return {name: data[name] for name in data.files}


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load all arrays from a .npz file as a plain dict.

    Cached on (path, mtime) so dragging the slice slider in the viewer does
    not reload the full 3D volume from disk on every rerun. ``mtime_ns`` has
    no leading underscore on purpose — Streamlit drops underscore-prefixed
    args from the cache key, which would defeat the bust-on-change.
    """
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    return _load_npz_cached(str(path), mtime_ns)


def to_3d(arr: np.ndarray) -> np.ndarray | None:
    """Squeeze a tensor down to 3D, or None if not possible."""
    if arr is None:
        return None
    a = np.asarray(arr)
    a = np.squeeze(a)
    if a.ndim == 3:
        return a
    return None


def as_display_nifti(a: np.ndarray) -> nib.Nifti1Image:
    """Wrap a float volume as an ``int16`` NIfTI with ``scl_slope``/``scl_inter``.

    NiiVue converts every loaded volume into an ``RGBA8`` 3D texture before it
    renders anything, so a float32 mantissa never reaches the screen — it only
    costs bytes on the wire and a 4x larger staging texture on upload.
    Quantising to int16 over the volume's own range keeps the displayed image
    identical (the orient shader reads ``scl_slope * raw + scl_inter``),
    shrinks the gzipped file several-fold, and leaves the viewer's voxel
    readout accurate to ~1e-5 of the value range.

    Integer-valued volumes that already fit in int16 (segmentations, label
    maps, binary overlays) are stored with an identity scaling, so their
    values stay exact.
    """
    import nibabel as nib  # heavy — local import

    a = np.asarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        # NaN/inf would poison the range and therefore every voxel's scaling.
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(np.min(a)), float(np.max(a))
    integral = -32768.0 <= lo <= hi <= 32767.0 and bool(np.array_equal(a, np.rint(a)))
    if integral:
        slope, inter = 1.0, 0.0
        quantized = a.astype(np.int16)
    else:
        slope = (hi - lo) / 65534.0 or 1.0
        inter = lo + 32767.0 * slope
        quantized = np.rint((a - inter) / slope).astype(np.int16)
    img = nib.Nifti1Image(quantized, np.eye(4))
    img.header.set_slope_inter(slope, inter)
    return img


def is_display_nifti(path: Path) -> bool:
    """Whether *path* is already stored in :func:`as_display_nifti`'s format.

    Lets the cached-artifact writers regenerate volumes left over from when
    they were written as float32, instead of serving the old fat file forever
    because its mtime happens to be newer than the npz.
    """
    import nibabel as nib  # heavy — local import

    try:
        return nib.load(str(path)).get_data_dtype() == np.int16
    except Exception:  # noqa: BLE001 - unreadable / truncated: rewrite it
        return False
