"""Tests for ``adapters/dataset_inspector.py`` (layout + I/O tiers)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from spectro_nn.adapters.dataset_inspector import (
    NpzDatasetInspector,
    _list_npz_members,
    _npz_member_shape,
)
from spectro_nn.config.experiment import DatasetSchema
from spectro_nn.core.dataset_checks import ContentPolicy
from tests.conftest import (
    PRODUCTION_DISK_KEYS,
    SyntheticDatasetFactory,
    write_npz_patient,
)

_SCHEMA = DatasetSchema(
    input=list(PRODUCTION_DISK_KEYS["input"]),  # type: ignore[arg-type]
    target="smi_map",
    seg="segmentation",
    body_mask="segmentation_body",
    lesion_map="lesion_maps",
)
_POLICY = ContentPolicy(allow_all_zero_keys=_SCHEMA.categorical_disk_keys())


def _inspect(root: Path, **kw: object) -> list[tuple[str, str | None]]:
    kwargs: dict[str, object] = {
        "mode": "schema",
        "max_patients": 8,
        "policy": _POLICY,
    }
    kwargs.update(kw)
    result = NpzDatasetInspector().inspect_split("train", root, _SCHEMA, **kwargs)  # type: ignore[arg-type]
    return [(i.code, i.patient) for i in result.issues]


class TestCheapIntrospection:
    def test_list_members_uses_the_zip_directory(self, tmp_path: Path) -> None:
        path = write_npz_patient(tmp_path / "p.npz", compressed=True)
        assert set(_list_npz_members(path)) == set(_SCHEMA.all_disk_keys())

    @pytest.mark.parametrize("compressed", [False, True])
    def test_member_shape_from_header(self, tmp_path: Path, compressed: bool) -> None:
        path = write_npz_patient(
            tmp_path / "p.npz", shape=(4, 6, 8), compressed=compressed
        )
        assert _npz_member_shape(path, "smi_map") == (4, 6, 8)

    def test_member_shape_reads_only_the_header(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write_npz_patient(tmp_path / "p.npz")

        def boom(*_: object, **__: object) -> None:
            raise AssertionError("np.load must not run for a v1/v2 header")

        monkeypatch.setattr("spectro_nn.adapters.dataset_inspector.np.load", boom)
        assert _npz_member_shape(path, "rho_map") == (8, 8, 8)

    def test_unknown_header_version_falls_back_to_a_full_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write_npz_patient(tmp_path / "p.npz")
        monkeypatch.setattr(
            "spectro_nn.adapters.dataset_inspector._read_npy_header_shape",
            lambda _stream: None,
        )
        assert _npz_member_shape(path, "rho_map") == (8, 8, 8)


class TestFlatLayout:
    def test_clean_split_has_no_issues(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 3})
        result = NpzDatasetInspector().inspect_split(
            "train",
            ds.split_path("train"),
            _SCHEMA,
            mode="schema",
            max_patients=8,
            policy=_POLICY,
        )
        assert result.issues == ()
        assert result.patients_seen == 3
        assert result.patients_content_checked == 3

    def test_missing_key_on_a_later_patient_is_reported_in_keys_mode(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 3},
            per_patient={"train/patient_002": {"omit": ("target",)}},
        )
        assert _inspect(ds.split_path("train"), mode="keys") == [
            ("missing_key", "patient_002")
        ]

    def test_missing_key_on_the_first_patient_is_a_layout_error(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 2},
            per_patient={"train/patient_000": {"omit": ("target",)}},
        )
        assert _inspect(ds.split_path("train"), mode="keys") == [("layout", None)]

    def test_shape_mismatch_is_found_on_every_patient_without_content_checks(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 6},
            per_patient={"train/patient_004": {"corrupt": {"target": "shape"}}},
        )
        issues = _inspect(ds.split_path("train"), max_patients=1)
        assert ("shape_mismatch", "patient_004") in issues

    def test_schema_mode_samples_content_evenly(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 5},
            per_patient={
                "train/patient_000": {"corrupt": {"input_0": "nan"}},
                "train/patient_001": {"corrupt": {"input_0": "nan"}},
                "train/patient_004": {"corrupt": {"input_0": "nan"}},
            },
        )
        result = NpzDatasetInspector().inspect_split(
            "train",
            ds.split_path("train"),
            _SCHEMA,
            mode="schema",
            max_patients=2,
            policy=_POLICY,
        )
        assert result.patients_content_checked == 2
        assert sorted(i.patient for i in result.issues) == [
            "patient_000",
            "patient_004",
        ]

    def test_full_mode_checks_every_patient(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 5},
            per_patient={"train/patient_001": {"corrupt": {"input_0": "nan"}}},
        )
        result = NpzDatasetInspector().inspect_split(
            "train",
            ds.split_path("train"),
            _SCHEMA,
            mode="full",
            max_patients=1,
            policy=_POLICY,
        )
        assert result.patients_content_checked == 5
        assert [(i.code, i.patient) for i in result.issues] == [("nan", "patient_001")]

    def test_patients_with_key_errors_are_not_content_checked(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 2},
            per_patient={
                "train/patient_001": {"omit": ("target",), "corrupt": {"seg": "zeros"}}
            },
        )
        assert _inspect(ds.split_path("train"), mode="full") == [
            ("missing_key", "patient_001")
        ]

    def test_missing_kidney_labels_and_empty_body_mask(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 1},
            per_patient={
                "train/patient_000": {"corrupt": {"seg": "zeros", "body_mask": "zeros"}}
            },
        )
        assert _inspect(ds.split_path("train")) == [
            ("missing_kidney_labels", "patient_000"),
            ("empty_body_mask", "patient_000"),
        ]

    def test_corrupt_archive_is_unreadable(self, tmp_path: Path) -> None:
        write_npz_patient(tmp_path / "patient_000.npz")
        (tmp_path / "patient_001.npz").write_bytes(b"not a zip")
        with pytest.raises(zipfile.BadZipFile):
            _list_npz_members(tmp_path / "patient_001.npz")
        assert _inspect(tmp_path, mode="keys") == [("unreadable", "patient_001")]


class TestDirectoryLayouts:
    def test_incomplete_patient_directory_is_an_error(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("patient_npz", {"train": 2})
        (ds.split_path("train") / "patient_001" / "smi_map.npz").unlink()
        assert _inspect(ds.split_path("train"), mode="keys") == [
            ("incomplete_patient", "patient_001")
        ]

    def test_per_key_npz_shapes_and_content(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("patient_npz", {"train": 2})
        np.savez(
            ds.split_path("train") / "patient_001" / "smi_map.npz",
            array=np.ones((8, 8, 7), dtype=np.float32),
        )
        assert _inspect(ds.split_path("train")) == [("shape_mismatch", "patient_001")]

    def test_real_nifti_layout(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        pytest.importorskip("nibabel")
        ds = synthetic_dataset("nifti", {"train": 2})
        assert _inspect(ds.split_path("train"), mode="full") == []

    def test_missing_split_directory(self, tmp_path: Path) -> None:
        assert _inspect(tmp_path / "nope") == [("missing_split_dir", None)]

    def test_empty_split_directory(self, tmp_path: Path) -> None:
        assert _inspect(tmp_path) == [("layout", None)]


class TestNpzSchemaVersion:
    """The archive's contract version is validated in every mode (M6)."""

    def test_supported_version_is_accepted(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 2},
            per_patient={"train/patient_000": {"extra": {"schema_version": 1}}},
        )
        assert _inspect(ds.split_path("train"), mode="keys") == []

    def test_unsupported_version_is_an_error(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 2},
            per_patient={"train/patient_001": {"extra": {"schema_version": 99}}},
        )
        assert _inspect(ds.split_path("train"), mode="keys") == [
            ("npz_schema_unsupported", "patient_001")
        ]
