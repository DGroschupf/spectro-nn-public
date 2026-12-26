"""Characterization tests for ``_detect_format`` (zero coverage before this).

Pins all three layout branches, the ``"array"`` sentinel special case, the
first-patient-only shortcut, first-flat-archive-decides-required-keys, and the
three raise paths. ``_detect_format`` is deliberately left unchanged by the
volume-roles refactor — O(n) verification belongs to the dataset checker.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectro_nn.adapters.npz_nifti_adapter import _build_data_list, _detect_format
from tests.conftest import SyntheticDatasetFactory, write_npz_patient

_ROLE_KEYS = ("input", "target", "seg", "body_mask")


def test_patient_dirs_with_npz_files_detect_as_npz(
    synthetic_dataset: SyntheticDatasetFactory,
) -> None:
    ds = synthetic_dataset(
        "patient_npz",
        {"train": 2},
        disk_keys={
            "input": ["input"],
            "target": "target",
            "seg": "seg",
            "body_mask": "body_mask",
        },
    )
    filenames, fmt = _detect_format(ds.split_path("train"), _ROLE_KEYS)
    assert fmt == "npz"
    assert filenames == {k: f"{k}.npz" for k in _ROLE_KEYS}


def test_patient_dirs_with_nifti_files_detect_as_nifti(
    synthetic_dataset: SyntheticDatasetFactory,
) -> None:
    ds = synthetic_dataset(
        "nifti_stub",
        {"train": 1},
        disk_keys={
            "input": ["input"],
            "target": "target",
            "seg": "seg",
            "body_mask": "body_mask",
        },
    )
    filenames, fmt = _detect_format(ds.split_path("train"), _ROLE_KEYS)
    assert fmt == "nifti"
    assert filenames == {k: f"{k}.nii.gz" for k in _ROLE_KEYS}


def test_source_key_map_renames_expected_filenames(tmp_path: Path) -> None:
    patient = tmp_path / "p0"
    patient.mkdir()
    for stem in ("recon", "truth", "segmentation", "segmentation_body"):
        (patient / f"{stem}.nii.gz").touch()
    filenames, fmt = _detect_format(
        tmp_path,
        ("recon", "target", "seg", "body_mask"),
        source_key_map={
            "target": "truth",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
        },
    )
    assert fmt == "nifti"
    assert filenames["target"] == "truth.nii.gz"
    assert filenames["recon"] == "recon.nii.gz"


def test_flat_archives_detect_as_npz_flat_with_empty_filenames(
    synthetic_dataset: SyntheticDatasetFactory,
) -> None:
    ds = synthetic_dataset("flat_npz", {"train": 2})
    required = ("recon_act_conc", "rho_map", "target", "seg", "body_mask")
    filenames, fmt = _detect_format(
        ds.split_path("train"),
        required,
        required_flat_npz_keys=(
            "recon_act_conc",
            "rho_map",
            "smi_map",
            "segmentation",
            "segmentation_body",
        ),
    )
    assert fmt == "npz_flat"
    assert filenames == dict.fromkeys(required, "")


def test_single_array_sentinel_archive_passes_as_npz_flat(tmp_path: Path) -> None:
    """A flat archive holding only ``array`` is accepted whatever keys are required."""
    np.savez(tmp_path / "p0.npz", array=np.zeros((2, 2, 2), dtype=np.float32))
    _, fmt = _detect_format(tmp_path, _ROLE_KEYS)
    assert fmt == "npz_flat"


def test_first_patient_decides_format_and_later_mismatch_is_dropped(
    tmp_path: Path,
) -> None:
    """Only patient 000 is inspected: 001 (NIfTI) is silently dropped later."""
    p0 = tmp_path / "patient_000"
    p0.mkdir()
    for k in _ROLE_KEYS:
        np.savez(p0 / f"{k}.npz", array=np.zeros((2, 2, 2), dtype=np.float32))
    p1 = tmp_path / "patient_001"
    p1.mkdir()
    for k in _ROLE_KEYS:
        (p1 / f"{k}.nii.gz").touch()

    _, fmt = _detect_format(tmp_path, _ROLE_KEYS)
    assert fmt == "npz"
    data = _build_data_list(tmp_path)
    assert [Path(d["input"]).parent.name for d in data] == ["patient_000"]


def test_first_flat_archive_decides_required_keys_for_the_whole_split(
    tmp_path: Path,
) -> None:
    """Only the first archive is opened; a later archive missing a key passes."""
    write_npz_patient(tmp_path / "patient_000.npz")
    write_npz_patient(tmp_path / "patient_001.npz", omit=("target",))
    required = ("recon_act_conc", "rho_map", "target", "seg", "body_mask")
    flat = ("recon_act_conc", "rho_map", "smi_map", "segmentation", "segmentation_body")
    _, fmt = _detect_format(tmp_path, required, required_flat_npz_keys=flat)
    assert fmt == "npz_flat"
    data = _build_data_list(
        tmp_path, required_file_keys=required, required_flat_npz_keys=flat
    )
    assert len(data) == 2


def test_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No patient directories or NPZ files"):
        _detect_format(tmp_path, _ROLE_KEYS)


def test_patient_dir_without_recognised_files_raises(tmp_path: Path) -> None:
    (tmp_path / "patient_000").mkdir()
    with pytest.raises(ValueError, match="Cannot detect data format"):
        _detect_format(tmp_path, _ROLE_KEYS)


def test_flat_archive_missing_required_keys_raises(tmp_path: Path) -> None:
    write_npz_patient(tmp_path / "patient_000.npz", omit=("target",))
    flat = ("recon_act_conc", "rho_map", "smi_map", "segmentation", "segmentation_body")
    with pytest.raises(ValueError, match="do not contain required keys"):
        _detect_format(
            tmp_path,
            ("recon_act_conc", "rho_map", "target", "seg", "body_mask"),
            required_flat_npz_keys=flat,
        )
