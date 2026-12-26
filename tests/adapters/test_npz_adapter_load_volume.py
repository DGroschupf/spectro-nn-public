"""Tests for ``_load_volume``'s key-resolution chain.

An explicitly requested key that is absent from the archive used to fall back
silently to the ``"array"`` sentinel, then to ``files[0]`` — an arbitrary
member in ``np.savez`` insertion order. That is now a ``KeyError``; the
``npz_key=None`` chain (per-key directory layout, one array per archive) is
preserved, and only the ambiguous multi-member case raises.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectro_nn.adapters.npz_nifti_adapter import _load_volume


def _archive(path: Path, **members: np.ndarray) -> Path:
    np.savez(path, **members)
    return path


def test_explicit_key_is_used_when_present(tmp_path: Path) -> None:
    path = _archive(
        tmp_path / "p.npz",
        first=np.full((2, 2, 2), 1.0),
        wanted=np.full((2, 2, 2), 7.0),
    )
    assert float(_load_volume(path, npz_key="wanted").mean()) == 7.0


def test_missing_explicit_key_raises_even_with_an_array_sentinel(
    tmp_path: Path,
) -> None:
    """A missing explicit key fails loudly instead of reading ``array``."""
    path = _archive(
        tmp_path / "p.npz",
        array=np.full((2, 2, 2), 3.0),
        other=np.full((2, 2, 2), 9.0),
    )
    with pytest.raises(KeyError, match="wanted"):
        _load_volume(path, npz_key="wanted")


def test_missing_explicit_key_raises_instead_of_reading_the_first_member(
    tmp_path: Path,
) -> None:
    """``rho_map`` is written first on purpose — requesting ``recon_act_conc``
    used to return the HU volume silently."""
    path = _archive(
        tmp_path / "p.npz",
        rho_map=np.full((2, 2, 2), 1500.0),
        smi_map=np.full((2, 2, 2), 12.0),
    )
    with pytest.raises(KeyError, match="recon_act_conc"):
        _load_volume(path, npz_key="recon_act_conc")


def test_none_key_uses_array_sentinel(tmp_path: Path) -> None:
    path = _archive(
        tmp_path / "p.npz",
        other=np.full((2, 2, 2), 9.0),
        array=np.full((2, 2, 2), 3.0),
    )
    assert float(_load_volume(path, npz_key=None).mean()) == 3.0


def test_none_key_single_member_archive_uses_that_member(tmp_path: Path) -> None:
    """Per-key directory layout: ``patient/target.npz`` holds one array."""
    path = _archive(tmp_path / "target.npz", whatever=np.full((2, 2, 2), 5.0))
    assert float(_load_volume(path, npz_key=None).mean()) == 5.0


def test_none_key_ambiguous_multi_member_archive_raises(tmp_path: Path) -> None:
    """Multiple members, no sentinel, no explicit key → ValueError."""
    path = _archive(
        tmp_path / "p.npz",
        rho_map=np.full((2, 2, 2), 1500.0),
        smi_map=np.full((2, 2, 2), 12.0),
    )
    with pytest.raises(ValueError, match="check-data"):
        _load_volume(path, npz_key=None)


def test_empty_archive_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.npz"
    np.savez(path)
    with pytest.raises(ValueError, match="Empty NPZ archive"):
        _load_volume(path)


def test_returns_float32(tmp_path: Path) -> None:
    path = _archive(tmp_path / "p.npz", array=np.ones((2, 2, 2), dtype=np.int16))
    assert _load_volume(path).dtype == np.float32


def test_unsupported_suffix_raises(tmp_path: Path) -> None:
    path = tmp_path / "volume.txt"
    path.write_text("nope")
    with pytest.raises(ValueError, match="Unsupported volume format"):
        _load_volume(path)


def test_nifti_path_loads_via_nibabel(tmp_path: Path) -> None:
    import nibabel as nib

    path = tmp_path / "vol.nii.gz"
    nib.save(
        nib.Nifti1Image(np.full((2, 2, 2), 4.0, dtype=np.float32), np.eye(4)), str(path)
    )
    assert float(_load_volume(path).mean()) == 4.0
