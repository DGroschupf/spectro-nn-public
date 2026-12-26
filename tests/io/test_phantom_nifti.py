"""``io.phantom_nifti`` writes the folder the sibling chain's ingest expects.

Every invariant here is one the simulation cannot check for itself: a
mis-named file is ingested under the wrong role, a mis-flipped volume is still
a valid volume, and a phantom on the wrong grid is silently resampled. The
tests below pin the file names, the axis convention, the affine, the dtypes
and the provenance document, because a failure in any of them produces a
cohort that trains cleanly and means something else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest


@dataclass(frozen=True)
class _StandInPhantom:
    """The ``core.phantoms.Phantom`` contract, and nothing else.

    Hand-rolled rather than imported so these tests pin the *writer* against
    the documented field set instead of against whatever the generator
    currently emits.
    """

    smi_map: np.ndarray
    ct: np.ndarray
    rho_map: np.ndarray
    lesion_maps: np.ndarray
    segmentation: np.ndarray
    body_mask: np.ndarray
    voxel_mm: tuple[float, float, float]
    meta: dict[str, Any]


def _ramp(shape: tuple[int, int, int]) -> np.ndarray:
    """Distinct value per voxel: ``z*100 + y*10 + x``, so a flip shows up."""
    z, y, x = np.indices(shape)
    return z * 100 + y * 10 + x


def _phantom(
    shape: tuple[int, int, int] = (3, 4, 5),
    voxel_mm: tuple[float, float, float] = (4.0, 4.0, 4.0),
    meta: dict[str, Any] | None = None,
) -> _StandInPhantom:
    ramp = _ramp(shape)
    return _StandInPhantom(
        smi_map=ramp.astype(np.int16),
        ct=(ramp - 1000).astype(np.int16),
        rho_map=(ramp / 100.0).astype(np.float32),
        lesion_maps=(ramp % 4).astype(np.int16),
        segmentation=(ramp % 7).astype(np.int16),
        body_mask=(ramp % 2).astype(np.uint8),
        voxel_mm=voxel_mm,
        meta={"seed": 7, "timepoint": "t24"} if meta is None else meta,
    )


def _disk_array(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def _read_zyx(path: Path) -> np.ndarray:
    """Undo the documented convention independently of the module under test.

    Disk is ``(x, y, z)`` feet-first; memory is ``(z, y, x)`` cranial-first.
    Spelled out here rather than calling the module's own helper, so the two
    directions cannot drift together and stay green.
    """
    disk = _disk_array(path)
    return np.transpose(disk[:, :, ::-1], (2, 1, 0))


class TestWrittenFiles:
    """The names are the wiring: the sibling ingest resolves roles from them."""

    def test_every_role_lands_under_its_contracted_name(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        write_phantom(_phantom(), tmp_path)

        expected = {
            "smi_map.nii.gz",
            "ct.nii.gz",
            "rho_map.nii.gz",
            "lesion_maps.nii.gz",
            "segmentation.nii.gz",
            "body_mask.nii.gz",
            "phantom.json",
        }
        assert {p.name for p in tmp_path.iterdir()} == expected

    def test_returned_mapping_points_at_files_that_exist(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import FILE_NAMES, META_KEY, write_phantom

        written = write_phantom(_phantom(), tmp_path)

        assert set(written) == {*FILE_NAMES, META_KEY}
        assert all(path.is_file() for path in written.values())
        assert all(written[role].name == name for role, name in FILE_NAMES.items())

    def test_output_directory_is_created_with_parents(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        target = tmp_path / "cohort" / "case_0007"
        written = write_phantom(_phantom(), target)

        assert written["smi_map"].parent == target

    def test_phantom_prep_required_roles_are_present(self, tmp_path: Path) -> None:
        """``smi_map`` plus either ``rho_map`` or ``ct`` — the stage's minimum."""
        from spectro_nn.io.phantom_nifti import write_phantom

        written = write_phantom(_phantom(), tmp_path)

        assert written["smi_map"].is_file()
        assert written["rho_map"].is_file() or written["ct"].is_file()

    def test_rewriting_the_same_directory_replaces_the_case(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        write_phantom(_phantom(), tmp_path)
        written = write_phantom(_phantom(shape=(2, 2, 2)), tmp_path)

        assert _disk_array(written["smi_map"]).shape == (2, 2, 2)


class TestGrid:
    """4 mm isotropic is what ``co_registration`` resamples to; anything else
    is silently interpolated before the simulation runs."""

    def test_affine_encodes_four_millimetre_isotropic_spacing(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.phantom_nifti import FILE_NAMES, write_phantom

        written = write_phantom(_phantom(), tmp_path)

        for role in FILE_NAMES:
            image = nib.load(str(written[role]))
            assert np.allclose(image.affine, np.diag([4.0, 4.0, 4.0, 1.0]))
            assert image.header.get_zooms()[:3] == pytest.approx((4.0, 4.0, 4.0))

    def test_affine_diagonal_is_positive(self, tmp_path: Path) -> None:
        """The z-flip exists so the affine can stay positive; both or neither."""
        from spectro_nn.io.phantom_nifti import write_phantom

        written = write_phantom(_phantom(), tmp_path)

        assert np.all(np.diag(nib.load(str(written["ct"])).affine)[:3] > 0)

    def test_a_non_four_millimetre_grid_is_refused(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        with pytest.raises(ValueError, match="co_registration"):
            write_phantom(_phantom(voxel_mm=(2.0, 2.0, 2.0)), tmp_path)

    def test_an_anisotropic_grid_is_refused(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        with pytest.raises(ValueError, match="isotropic"):
            write_phantom(_phantom(voxel_mm=(4.0, 4.0, 3.9)), tmp_path)

    def test_nothing_is_written_when_the_grid_is_refused(self, tmp_path: Path) -> None:
        """The check runs before the first save; a refused case leaves no folder."""
        from spectro_nn.io.phantom_nifti import write_phantom

        target = tmp_path / "case"
        with pytest.raises(ValueError, match="co_registration"):
            write_phantom(_phantom(voxel_mm=(2.0, 2.0, 2.0)), target)

        assert not target.exists()

    def test_volumes_that_disagree_on_shape_are_refused(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        phantom = _phantom()
        mismatched = _StandInPhantom(
            **{
                **phantom.__dict__,
                "lesion_maps": np.zeros((2, 2, 2), dtype=np.int16),
            }
        )

        with pytest.raises(ValueError, match="one grid"):
            write_phantom(mismatched, tmp_path)

    def test_a_non_volumetric_array_is_refused(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        phantom = _phantom()
        flat = _StandInPhantom(
            **{**phantom.__dict__, "body_mask": np.zeros(8, dtype=np.uint8)}
        )

        with pytest.raises(ValueError, match="3-D"):
            write_phantom(flat, tmp_path)


class TestOrientation:
    """Memory is (z, y, x) cranial-first; disk is (x, y, z) feet-first."""

    def test_voxels_survive_under_the_documented_convention(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.phantom_nifti import FILE_NAMES, write_phantom

        phantom = _phantom()
        written = write_phantom(phantom, tmp_path)

        for role in FILE_NAMES:
            assert np.array_equal(_read_zyx(written[role]), getattr(phantom, role)), (
                role
            )

    def test_disk_shape_is_the_transpose_of_the_memory_shape(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        written = write_phantom(_phantom(shape=(3, 4, 5)), tmp_path)

        assert _disk_array(written["smi_map"]).shape == (5, 4, 3)

    def test_first_slice_on_disk_is_the_last_slice_in_memory(
        self, tmp_path: Path
    ) -> None:
        """The z-flip, stated as the one fact a reader cannot recover."""
        from spectro_nn.io.phantom_nifti import write_phantom

        phantom = _phantom()
        written = write_phantom(phantom, tmp_path)
        disk = _disk_array(written["smi_map"])

        assert np.array_equal(disk[:, :, 0], phantom.smi_map[-1].T)
        assert np.array_equal(disk[:, :, -1], phantom.smi_map[0].T)


class TestDtypes:
    """SIMIND's source map is int16 kBq/ml; nibabel writes whatever it is given."""

    def test_each_role_keeps_its_contracted_dtype(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import DTYPES, write_phantom

        written = write_phantom(_phantom(), tmp_path)

        for role, dtype in DTYPES.items():
            assert _disk_array(written[role]).dtype == np.dtype(dtype), role

    def test_a_widened_label_map_is_narrowed_on_the_way_out(
        self, tmp_path: Path
    ) -> None:
        """Indexing a mask easily yields int64; int64 NIfTI is not the contract."""
        from spectro_nn.io.phantom_nifti import write_phantom

        phantom = _phantom()
        widened = _StandInPhantom(
            **{
                **phantom.__dict__,
                "body_mask": phantom.body_mask.astype(np.int64),
                "segmentation": phantom.segmentation.astype(np.int64),
            }
        )
        written = write_phantom(widened, tmp_path)

        assert _disk_array(written["body_mask"]).dtype == np.uint8
        assert _disk_array(written["segmentation"]).dtype == np.int16

    def test_a_boolean_body_mask_becomes_uint8_without_losing_voxels(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.phantom_nifti import write_phantom

        phantom = _phantom()
        boolean = _StandInPhantom(
            **{**phantom.__dict__, "body_mask": phantom.body_mask.astype(bool)}
        )
        written = write_phantom(boolean, tmp_path)

        assert _disk_array(written["body_mask"]).dtype == np.uint8
        assert np.array_equal(_read_zyx(written["body_mask"]), phantom.body_mask)


class TestProvenance:
    """A synthetic cohort nobody can regenerate is a cohort nobody can defend."""

    def test_meta_round_trips(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        meta = {
            "seed": 42,
            "timepoint": "t168",
            "background_kbq_ml": 1.75,
            "lesions": [{"label": 3, "center_vox": [1, 2, 3], "tissue": "bone"}],
        }
        write_phantom(_phantom(meta=meta), tmp_path)

        assert read_phantom_meta(tmp_path)["meta"] == meta

    def test_tuples_in_meta_come_back_as_lists(self, tmp_path: Path) -> None:
        """JSON has no tuple; the asymmetry is documented, not accidental."""
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        write_phantom(_phantom(meta={"shape": (3, 4, 5)}), tmp_path)

        assert read_phantom_meta(tmp_path)["meta"]["shape"] == [3, 4, 5]

    def test_numpy_scalars_in_meta_do_not_abort_the_write(self, tmp_path: Path) -> None:
        """Raising here would leave six volumes with no provenance beside them."""
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        meta = {
            "kidney_kbq_ml": np.float64(418.366),
            "n_voxels": np.int64(512),
            "centre": np.array([1, 2, 3]),
        }
        write_phantom(_phantom(meta=meta), tmp_path)

        recovered = read_phantom_meta(tmp_path)["meta"]
        assert recovered["kidney_kbq_ml"] == pytest.approx(418.366)
        assert recovered["n_voxels"] == 512
        assert recovered["centre"] == [1, 2, 3]

    def test_the_grid_actually_written_is_recorded(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import (
            ORIENTATION,
            read_phantom_meta,
            write_phantom,
        )

        write_phantom(_phantom(shape=(3, 4, 5)), tmp_path)
        document = read_phantom_meta(tmp_path)

        assert document["voxel_mm_zyx"] == [4.0, 4.0, 4.0]
        assert document["shape_zyx"] == [3, 4, 5]
        assert document["orientation"] == ORIENTATION

    def test_the_file_set_is_recorded_beside_the_meta(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import (
            FILE_NAMES,
            read_phantom_meta,
            write_phantom,
        )

        write_phantom(_phantom(), tmp_path)

        assert read_phantom_meta(tmp_path)["files"] == FILE_NAMES

    def test_spec_is_null_when_the_caller_has_none(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        write_phantom(_phantom(), tmp_path)

        assert read_phantom_meta(tmp_path)["spec"] is None

    def test_spec_records_the_ranges_meta_cannot(self, tmp_path: Path) -> None:
        """``meta`` holds the drawn values; only the spec holds the bounds."""
        from spectro_nn.core.phantoms import PhantomSpec
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        spec = PhantomSpec(shape=(3, 4, 5), n_lesions=(2, 6))
        write_phantom(_phantom(), tmp_path, spec=spec)

        recorded = read_phantom_meta(tmp_path)["spec"]
        assert recorded["shape"] == [3, 4, 5]
        assert recorded["n_lesions"] == [2, 6]
        assert recorded["lesion"]["mean"] == pytest.approx(809.3794)

    def test_reading_accepts_the_json_path_itself(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import (
            META_NAME,
            read_phantom_meta,
            write_phantom,
        )

        write_phantom(_phantom(), tmp_path)

        assert read_phantom_meta(tmp_path / META_NAME) == read_phantom_meta(tmp_path)

    def test_a_folder_without_provenance_raises(self, tmp_path: Path) -> None:
        from spectro_nn.io.phantom_nifti import read_phantom_meta

        with pytest.raises(FileNotFoundError):
            read_phantom_meta(tmp_path)


class TestGeneratedPhantom:
    """The writer has to accept what ``core.phantoms`` actually produces."""

    def test_a_generated_phantom_round_trips_voxel_for_voxel(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.core.phantoms import build_phantom, timepoint_spec
        from spectro_nn.io.phantom_nifti import FILE_NAMES, write_phantom

        spec = timepoint_spec("t24", shape=(16, 24, 24))
        phantom = build_phantom(spec, seed=3)
        written = write_phantom(phantom, tmp_path, spec=spec)

        for role in FILE_NAMES:
            assert np.array_equal(_read_zyx(written[role]), getattr(phantom, role)), (
                role
            )

    def test_the_generator_seed_survives_into_the_provenance(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.core.phantoms import build_phantom, timepoint_spec
        from spectro_nn.io.phantom_nifti import read_phantom_meta, write_phantom

        spec = timepoint_spec("t48", shape=(16, 24, 24))
        write_phantom(build_phantom(spec, seed=11), tmp_path, spec=spec)

        assert read_phantom_meta(tmp_path)["meta"]["seed"] == 11
