"""``io.synthetic_dataset`` writes a corpus the training pipeline really accepts.

The module's whole value is that its output is indistinguishable, to the
reader, from a Monte-Carlo-generated dataset. "Looks right" is not evidence of
that, so the central test here runs the repo's *own* start-of-run dataset check
(``core.dataset_checks`` through ``adapters.dataset_inspector``) over a
generated corpus and asserts it reports nothing — the same code path that would
abort a real training run.

The rest pin the two properties a pretraining corpus is worthless without:
the split a case lands in depends only on its id, and the same seed reproduces
the same volumes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from spectro_nn.io.synthetic_dataset import (
    BODY_MASK_KEY,
    INPUT_KEYS,
    LESION_MAP_KEY,
    MANIFEST_FILENAME,
    NPZ_SCHEMA_VERSION,
    RECON_KEY,
    RHO_KEY,
    ROLE_KEYS,
    SEG_KEY,
    SPLITS,
    TARGET_KEY,
    GeneratedCase,
    SplitSizes,
    assign_splits,
    read_manifest,
    write_case,
    write_dataset,
)

if TYPE_CHECKING:
    from spectro_nn.application.data_precheck import DatasetCheckReport
    from spectro_nn.config.experiment import DatasetSchema

_REPO_ROOT = Path(__file__).resolve().parents[2]


#: Small enough that the whole suite runs in well under a second, large enough
#: that two kidneys and two lesions still occupy distinct voxels.
@dataclass(frozen=True)
class _Spec:
    """What a writer test needs from a case: a shape and a seed.

    The writer is deliberately incurious about where its arrays came from, so
    these tests build their own rather than importing the phantom generator.
    That keeps a change to the phantom physics from breaking the tests that
    pin the on-disk format, which is the one thing this module owns.
    """

    shape: tuple[int, int, int] = (16, 16, 16)
    seed: int = 7
    #: 4 mm isotropic, the grid the real pipeline resamples to.
    voxel_mm: tuple[float, float, float] = (4.0, 4.0, 4.0)

    def as_meta(self) -> dict[str, object]:
        """What the manifest records for a corpus built from this spec."""
        return {"shape": list(self.shape), "seed": self.seed}


def generate_case(case_id: str, spec: _Spec = None) -> GeneratedCase:  # type: ignore[assignment]
    """A deterministic case in the exact dtypes the archive stores.

    Content is arbitrary but structured: a body mask with something inside it,
    two kidney labels and one lesion label, so a test that reads the archive
    back sees the label vocabulary a real case carries.
    """
    spec = spec if spec is not None else _Spec()
    rng = np.random.default_rng(abs(hash((case_id, spec.seed))) % (2**32))
    shape = spec.shape
    body = np.zeros(shape, dtype=np.uint8)
    body[2:-2, 2:-2, 2:-2] = 1
    lesion = np.zeros(shape, dtype=np.int16)
    lesion[3:6, 3:6, 3:6] = 1  # left kidney
    lesion[3:6, 9:12, 3:6] = 2  # right kidney
    lesion[8:10, 6:8, 6:8] = 3  # one lesion
    seg = np.zeros(shape, dtype=np.int16)
    seg[lesion == 1] = 2
    seg[lesion == 2] = 3
    target = (rng.integers(0, 400, size=shape) * body).astype(np.int16)
    recon = (target * 0.7).astype(np.int16)
    return GeneratedCase(
        case_id=case_id,
        recon=recon,
        target=target,
        rho=(body.astype(np.float32)),
        segmentation=seg,
        body_mask=body,
        lesion_maps=lesion,
        voxel_mm=spec.voxel_mm,
        meta={"case_id": case_id, "generator": spec.as_meta()},
    )


def generate_cases(count: int, spec: _Spec) -> list[GeneratedCase]:
    return [generate_case(f"case_{i:04d}", spec) for i in range(count)]


_SMALL = _Spec(shape=(16, 16, 16), seed=7)

_VOLUME_KEYS: tuple[str, ...] = (
    RECON_KEY,
    RHO_KEY,
    TARGET_KEY,
    SEG_KEY,
    BODY_MASK_KEY,
    LESION_MAP_KEY,
)


def _volumes(case: GeneratedCase) -> dict[str, np.ndarray]:
    return {
        RECON_KEY: case.recon,
        RHO_KEY: case.rho,
        TARGET_KEY: case.target,
        SEG_KEY: case.segmentation,
        BODY_MASK_KEY: case.body_mask,
        LESION_MAP_KEY: case.lesion_maps,
    }


def _write_small_dataset(
    root: Path, *, spec: _Spec = _SMALL, count: int = 6, name: str = "synth"
) -> tuple[Path, dict[str, list[Path]]]:
    written = write_dataset(
        root, name, generate_cases(count, spec), SplitSizes(3, 2, 1)
    )
    return root / name, written


class TestDiskContract:
    """The keys, dtypes and schema version this writer emits are the ones read."""

    def test_keys_match_the_shipped_data_config(self) -> None:
        """``configs/hydra/data/nuk.yaml`` defines the format; this follows it."""
        # Arrange
        config = yaml.safe_load(
            (_REPO_ROOT / "configs/hydra/data/nuk.yaml").read_text(encoding="utf-8")
        )

        # Act
        volumes = config["volumes"]

        # Assert
        assert list(INPUT_KEYS) == volumes["input"]
        assert ROLE_KEYS["target"] == volumes["target"]
        assert ROLE_KEYS["seg"] == volumes["seg"]
        assert ROLE_KEYS["body_mask"] == volumes["body_mask"]
        assert ROLE_KEYS["lesion_map"] == volumes["lesion_map"]

    def test_schema_version_is_one_the_checker_supports(self) -> None:
        """A version outside the supported set is an ERROR at the precheck."""
        from spectro_nn.core.dataset_checks import SUPPORTED_NPZ_SCHEMA_VERSIONS

        assert NPZ_SCHEMA_VERSION in SUPPORTED_NPZ_SCHEMA_VERSIONS


class TestCaseArchive:
    """One archive holds every required volume, unchanged, in its disk dtype."""

    def test_every_required_key_is_present_with_its_dtype(self, tmp_path: Path) -> None:
        # Arrange
        case = generate_case("case_0000", _SMALL)

        # Act
        path = write_case(
            tmp_path / "case_0000.npz",
            recon=case.recon,
            target=case.target,
            rho=case.rho,
            segmentation=case.segmentation,
            body_mask=case.body_mask,
            lesion_maps=case.lesion_maps,
            voxel_mm=case.voxel_mm,
            meta=case.meta,
        )

        # Assert
        expected = {
            RECON_KEY: np.int16,
            RHO_KEY: np.float32,
            TARGET_KEY: np.int16,
            SEG_KEY: np.int16,
            BODY_MASK_KEY: np.uint8,
            LESION_MAP_KEY: np.int16,
        }
        with np.load(path, allow_pickle=False) as loaded:
            assert set(expected).issubset(loaded.files)
            for key, dtype in expected.items():
                assert loaded[key].dtype == dtype, key
                assert loaded[key].shape == _SMALL.shape, key

    def test_volumes_round_trip_bit_for_bit(self, tmp_path: Path) -> None:
        """``GeneratedCase`` already carries the disk dtypes, so nothing is cast."""
        # Arrange
        case = generate_case("case_0001", _SMALL)

        # Act
        path = write_case(tmp_path, **_case_kwargs(case))

        # Assert
        with np.load(path, allow_pickle=False) as loaded:
            for key, array in _volumes(case).items():
                assert np.array_equal(loaded[key], array), key

    def test_provenance_travels_inside_the_archive(self, tmp_path: Path) -> None:
        """A stray NPZ must still say which settings produced it."""
        # Arrange
        case = generate_case("case_0002", _SMALL)

        # Act
        path = write_case(tmp_path, **_case_kwargs(case))

        # Assert: readable without allow_pickle, which every reader here forbids.
        with np.load(path, allow_pickle=False) as loaded:
            assert int(loaded["schema_version"]) == NPZ_SCHEMA_VERSION
            assert loaded["voxel_mm"].tolist() == list(_SMALL.voxel_mm)
            stored = json.loads(str(loaded["case_meta_json"]))
        assert stored["generator"] == _SMALL.as_meta()
        assert stored["case_id"] == "case_0002"

    def test_a_directory_takes_the_name_from_the_meta(self, tmp_path: Path) -> None:
        # Arrange
        case = generate_case("case_0003", _SMALL)

        # Act
        path = write_case(tmp_path / "train", **_case_kwargs(case))

        # Assert
        assert path == tmp_path / "train" / "case_0003.npz"
        assert path.is_file()

    def test_a_directory_without_a_case_id_is_refused(self, tmp_path: Path) -> None:
        """Silently writing ``.npz`` would produce one archive for every case."""
        # Arrange
        case = generate_case("case_0004", _SMALL)
        kwargs = _case_kwargs(case) | {"meta": {}}

        # Act / Assert
        with pytest.raises(ValueError, match="case_id"):
            write_case(tmp_path / "train", **kwargs)

    @pytest.mark.parametrize(
        ("mutation", "match"),
        [
            ("nan", "NaN or Inf"),
            ("inf", "NaN or Inf"),
            ("ndim", "ndim"),
            ("empty", "empty"),
            ("overflow", "int16"),
        ],
    )
    def test_a_volume_the_precheck_would_reject_never_reaches_disk(
        self, tmp_path: Path, mutation: str, match: str
    ) -> None:
        """The precheck samples 8 archives per split; this one checks all of them."""
        # Arrange
        case = generate_case("case_0005", _SMALL)
        kwargs = _case_kwargs(case)
        kwargs["recon"] = _mutate(case.recon, mutation)

        # Act / Assert
        with pytest.raises(ValueError, match=match):
            write_case(tmp_path / "case_0005.npz", **kwargs)

    def test_volumes_of_different_shapes_are_refused(self, tmp_path: Path) -> None:
        """``check_shapes_agree`` would fail the whole run; fail the write instead."""
        # Arrange
        case = generate_case("case_0006", _SMALL)
        kwargs = _case_kwargs(case)
        kwargs["rho"] = case.rho[:, :, :-1].copy()

        # Act / Assert
        with pytest.raises(ValueError, match="disagree on shape"):
            write_case(tmp_path / "case_0006.npz", **kwargs)


class TestSplitAssignment:
    """Splits are a pure function of the case ids: exact, disjoint, exhaustive."""

    def test_sizes_are_exact_and_the_splits_are_disjoint(self) -> None:
        # Arrange
        case_ids = [f"case_{i:04d}" for i in range(20)]
        sizes = SplitSizes(12, 5, 3)

        # Act
        assignment = assign_splits(case_ids, sizes)

        # Assert
        assert [len(assignment[s]) for s in SPLITS] == [12, 5, 3]
        pooled = [cid for split in SPLITS for cid in assignment[split]]
        assert len(pooled) == len(set(pooled)) == len(case_ids)
        assert set(pooled) == set(case_ids)

    def test_the_order_the_cases_arrive_in_changes_nothing(self) -> None:
        """Assignment by iteration order would move cases on a regenerated subset."""
        # Arrange
        case_ids = [f"case_{i:04d}" for i in range(20)]
        shuffled = list(reversed(case_ids))
        sizes = SplitSizes(12, 5, 3)

        # Act
        first = assign_splits(case_ids, sizes)
        second = assign_splits(shuffled, sizes)

        # Assert
        assert first == second

    def test_membership_is_not_the_ordinal(self) -> None:
        """A plain sort would put every low-numbered case in train."""
        # Arrange
        case_ids = [f"case_{i:04d}" for i in range(30)]

        # Act
        assignment = assign_splits(case_ids, SplitSizes(20, 5, 5))

        # Assert
        assert assignment["train"] != sorted(case_ids)[:20]

    def test_a_case_count_that_does_not_fill_the_splits_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot fill splits"):
            assign_splits(["a", "b", "c"], SplitSizes(1, 1, 0))

    def test_duplicate_ids_are_refused(self) -> None:
        """Two cases with one name means one archive silently overwriting another."""
        with pytest.raises(ValueError, match="duplicate case ids"):
            assign_splits(["a", "a", "b"], SplitSizes(2, 1, 0))


class TestDatasetOnDisk:
    """``write_dataset`` produces the layout ``DataConfig`` derives its paths from."""

    def test_layout_is_root_name_split_case_npz(self, tmp_path: Path) -> None:
        # Act
        dataset_root, written = _write_small_dataset(tmp_path)

        # Assert
        for split in SPLITS:
            assert (dataset_root / split).is_dir()
            on_disk = sorted((dataset_root / split).glob("*.npz"))
            assert on_disk == sorted(written[split])
            assert all(p.parent.name == split for p in on_disk)
        assert sum(len(v) for v in written.values()) == 6

    def test_split_directories_hold_nothing_but_archives(self, tmp_path: Path) -> None:
        """A stray file in a split directory is a patient to ``_discover_patients``."""
        # Act
        dataset_root, _ = _write_small_dataset(tmp_path)

        # Assert
        for split in SPLITS:
            entries = sorted((dataset_root / split).iterdir())
            assert all(p.is_file() and p.suffix == ".npz" for p in entries)
        assert (dataset_root / MANIFEST_FILENAME).is_file()


class TestManifest:
    """The manifest is the corpus' provenance, and it round-trips."""

    def test_it_records_the_generator_settings(self, tmp_path: Path) -> None:
        """Parameters lost means the corpus cannot be compared with anything."""
        # Act
        dataset_root, _ = _write_small_dataset(tmp_path)
        manifest = read_manifest(dataset_root)

        # Assert
        assert manifest["generator"] == _SMALL.as_meta()
        assert manifest["npz_schema_version"] == NPZ_SCHEMA_VERSION
        assert manifest["volumes"]["input"] == list(INPUT_KEYS)
        assert manifest["dtypes"][RHO_KEY] == "float32"
        assert manifest["dtypes"][TARGET_KEY] == "int16"

    def test_it_records_every_case_meta_and_its_split(self, tmp_path: Path) -> None:
        # Arrange
        cases = generate_cases(6, _SMALL)

        # Act
        write_dataset(tmp_path, "synth", cases, SplitSizes(3, 2, 1))
        manifest = read_manifest(tmp_path / "synth")

        # Assert
        by_id = {entry["case_id"]: entry for entry in manifest["cases"]}
        assert set(by_id) == {case.case_id for case in cases}
        for case in cases:
            entry = by_id[case.case_id]
            assert entry["meta"] == json.loads(json.dumps(case.meta))
            assert entry["voxel_mm"] == list(case.voxel_mm)
            assert entry["shape"] == list(case.target.shape)
            assert case.case_id in manifest["splits"][entry["split"]]

    def test_the_recorded_paths_are_the_files_that_exist(self, tmp_path: Path) -> None:
        # Act
        dataset_root, _ = _write_small_dataset(tmp_path)
        manifest = read_manifest(dataset_root)

        # Assert
        for entry in manifest["cases"]:
            assert (dataset_root / entry["path"]).is_file()
        assert manifest["sizes"] == {"train": 3, "val": 2, "test": 1}


class TestRepoDatasetChecks:
    """The generated corpus passes the real start-of-run check with nothing to say.

    This is the point of the module. It runs ``application.data_precheck``
    against ``adapters.dataset_inspector`` in ``full`` mode — every patient,
    every content rule — rather than re-implementing the rules here, so a
    change to what the pipeline demands breaks this test rather than shipping a
    corpus the pipeline refuses.
    """

    @staticmethod
    def _schema() -> DatasetSchema:
        from spectro_nn.config.experiment import DatasetSchema

        return DatasetSchema(
            input=list(INPUT_KEYS),
            target=TARGET_KEY,
            seg=SEG_KEY,
            body_mask=BODY_MASK_KEY,
            lesion_map=LESION_MAP_KEY,
        )

    def _report(
        self,
        dataset_root: Path,
        *,
        clamp_window_key: str | None = None,
        clamp_window: tuple[float, float] | None = None,
    ) -> DatasetCheckReport:
        from spectro_nn.adapters.dataset_inspector import NpzDatasetInspector
        from spectro_nn.application.data_precheck import inspect_splits
        from spectro_nn.core.dataset_checks import ContentPolicy

        schema = self._schema()
        policy = ContentPolicy(
            allow_all_zero_keys=schema.categorical_disk_keys(),
            clamp_window_key=clamp_window_key,
            clamp_window=clamp_window,
        )
        return inspect_splits(
            {split: dataset_root / split for split in SPLITS},
            schema,
            NpzDatasetInspector(),
            mode="full",
            max_patients=99,
            policy=policy,
        )

    def test_full_check_reports_no_error_and_no_warning(self, tmp_path: Path) -> None:
        # Arrange
        dataset_root, _ = _write_small_dataset(tmp_path)

        # Act
        report = self._report(dataset_root)

        # Assert
        assert report.ok, report.render()
        assert report.warnings == (), report.render()
        assert report.patients_seen == {"train": 3, "val": 2, "test": 1}
        assert report.patients_content_checked == {"train": 3, "val": 2, "test": 1}

    def test_the_density_channel_survives_the_shipped_clamp_window(
        self, tmp_path: Path
    ) -> None:
        """``rho_map`` in g/cm3 fills the ``[0.0, 2.7]`` window instead of
        collapsing inside it."""
        # Arrange
        dataset_root, _ = _write_small_dataset(tmp_path)

        # Act
        report = self._report(
            dataset_root, clamp_window_key=RHO_KEY, clamp_window=(0.0, 2.7)
        )

        # Assert
        codes = {issue.code for issue in report.issues}
        assert "norm_window_collapsed" not in codes, report.render()
        assert "norm_window_clipping" not in codes, report.render()
        assert report.ok, report.render()

    def test_the_adapter_discovers_the_corpus_as_flat_npz(self, tmp_path: Path) -> None:
        """Nothing else in the layout may be mistaken for a patient directory."""
        from spectro_nn.adapters.npz_nifti_adapter import _detect_format

        # Arrange
        dataset_root, _ = _write_small_dataset(tmp_path)
        schema = self._schema()

        # Act
        _filenames, fmt = _detect_format(
            dataset_root / "train",
            tuple(schema.source_key_map()),
            source_key_map=schema.source_key_map(),
            required_flat_npz_keys=schema.all_disk_keys(),
        )

        # Assert
        assert fmt == "npz_flat"


class TestDeterminism:
    """The same seed reproduces the same corpus — arrays, splits and manifest."""

    def test_a_rerun_writes_identical_volumes(self, tmp_path: Path) -> None:
        """Byte comparison is not available: zip entries carry a local timestamp."""
        # Arrange / Act
        first, _ = _write_small_dataset(tmp_path / "a")
        second, _ = _write_small_dataset(tmp_path / "b")

        # Assert
        for split in SPLITS:
            names = sorted(p.name for p in (first / split).glob("*.npz"))
            assert names == sorted(p.name for p in (second / split).glob("*.npz"))
            for name in names:
                with (
                    np.load(first / split / name) as left,
                    np.load(second / split / name) as right,
                ):
                    assert sorted(left.files) == sorted(right.files)
                    for key in _VOLUME_KEYS:
                        assert np.array_equal(left[key], right[key]), f"{name}/{key}"
                        assert left[key].dtype == right[key].dtype, f"{name}/{key}"

    def test_the_manifest_is_byte_identical(self, tmp_path: Path) -> None:
        """No wall-clock field, so two corpora from one spec compare equal."""
        # Act
        first, _ = _write_small_dataset(tmp_path / "a")
        second, _ = _write_small_dataset(tmp_path / "b")

        # Assert
        assert (first / MANIFEST_FILENAME).read_bytes() == (
            second / MANIFEST_FILENAME
        ).read_bytes()

    def test_generation_does_not_depend_on_the_order_of_the_run(self) -> None:
        """A case regenerated on its own must equal the one made in a batch."""
        # Arrange
        batch = {case.case_id: case for case in generate_cases(4, _SMALL)}

        # Act
        alone = generate_case("case_0003", _SMALL)

        # Assert
        for key, array in _volumes(alone).items():
            assert np.array_equal(array, _volumes(batch["case_0003"])[key]), key

    def test_a_different_seed_produces_different_volumes(self) -> None:
        # Arrange
        other = _Spec(shape=_SMALL.shape, seed=8)

        # Act
        left = generate_case("case_0000", _SMALL)
        right = generate_case("case_0000", other)

        # Assert
        assert not np.array_equal(left.target, right.target)

    def test_the_split_of_a_case_does_not_move_when_the_batch_is_reordered(
        self, tmp_path: Path
    ) -> None:
        # Arrange
        cases = generate_cases(6, _SMALL)

        # Act
        write_dataset(tmp_path / "a", "synth", cases, SplitSizes(3, 2, 1))
        write_dataset(
            tmp_path / "b", "synth", list(reversed(cases)), SplitSizes(3, 2, 1)
        )

        # Assert
        assert (
            read_manifest(tmp_path / "a" / "synth")["splits"]
            == read_manifest(tmp_path / "b" / "synth")["splits"]
        )


def _case_kwargs(case: GeneratedCase) -> dict[str, Any]:
    return {
        "recon": case.recon,
        "target": case.target,
        "rho": case.rho,
        "segmentation": case.segmentation,
        "body_mask": case.body_mask,
        "lesion_maps": case.lesion_maps,
        "voxel_mm": case.voxel_mm,
        "meta": case.meta,
    }


def _mutate(array: np.ndarray, kind: str) -> np.ndarray:
    if kind == "nan":
        broken = array.astype(np.float32)
        broken.flat[0] = np.nan
        return broken
    if kind == "inf":
        broken = array.astype(np.float32)
        broken.flat[0] = np.inf
        return broken
    if kind == "ndim":
        return array[0].copy()
    if kind == "empty":
        return array[:0].copy()
    broken = array.astype(np.int64)
    broken.flat[0] = 40_000
    return broken
