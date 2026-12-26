"""``core.phantoms`` builds a phantom the real simulation chain can consume.

These are contracts, not smoke tests. The synthetic cohort only transfers if it
is interchangeable with the patient cohort at the point ``phantom_prep`` reads
it, so what is pinned here is exactly what that stage and everything after it
assume: the ``lesion_maps`` label numbering, activity that is one of the drawn
concentrations inside the body and nothing at all outside it, organs that own
their voxels exclusively, and the int16 rounding that destroys late-timepoint
values whether or not anyone is watching.

Two constant sets are duplicated in ``core.phantoms`` to keep it import-free;
this file cross-checks both against their originals so the copies cannot drift.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from spectro_nn.core.phantoms import LesionPlacement, Phantom, PhantomSpec

# A grid small enough to build in a few milliseconds and still resolve a
# kidney: 8 mm voxels over a 256 x 256 x 192 mm field of view.
_SHAPE = (24, 32, 32)
_VOXEL_MM = (8.0, 8.0, 8.0)


def _spec() -> PhantomSpec:
    from spectro_nn.core.phantoms import PhantomSpec

    return PhantomSpec(shape=_SHAPE, voxel_mm=_VOXEL_MM, n_lesions=(2, 4))


def _phantom(seed: int = 5, spec: PhantomSpec | None = None) -> Phantom:
    from spectro_nn.core.phantoms import build_phantom

    return build_phantom(spec if spec is not None else _spec(), seed)


def _placement(entry: dict[str, Any]) -> LesionPlacement:
    """Rebuild the placement a phantom recorded in ``meta``."""
    from spectro_nn.core.phantoms import LesionPlacement

    iz, iy, ix = entry["center_vox"]
    return LesionPlacement(
        center_vox=(int(iz), int(iy), int(ix)),
        diameter_mm=float(entry["diameter_mm"]),
        tissue=str(entry["tissue"]),
    )


def _volumes(phantom: Phantom) -> list[np.ndarray]:
    return [
        phantom.smi_map,
        phantom.ct,
        phantom.rho_map,
        phantom.lesion_maps,
        phantom.segmentation,
        phantom.body_mask,
    ]


class TestActivityStats:
    """The draw is a uniform integer on [max(0, mean-std), mean+std]."""

    def test_no_draw_ever_leaves_the_interval(self) -> None:
        """A Gaussian would spill past +/-1 sigma a third of the time."""
        from spectro_nn.core.phantoms import ActivityStats

        rng = np.random.default_rng(0)
        stats = ActivityStats(mean=100.0, std=40.0)

        draws = np.array([stats.draw(rng) for _ in range(2000)])

        assert draws.min() >= 60.0 - 0.5
        assert draws.max() <= 140.0 + 0.5

    def test_the_full_interval_is_reached(self) -> None:
        """Uniform means the edges of the measured spread are sampled too."""
        from spectro_nn.core.phantoms import ActivityStats

        rng = np.random.default_rng(0)
        stats = ActivityStats(mean=100.0, std=40.0)

        draws = np.array([stats.draw(rng) for _ in range(2000)])

        assert draws.min() <= 61.0
        assert draws.max() >= 139.0

    def test_every_draw_is_a_whole_number_of_kbq_per_ml(self) -> None:
        """The SIMIND source map is int16; a fractional draw cannot survive."""
        from spectro_nn.core.phantoms import ActivityStats

        rng = np.random.default_rng(1)
        draws = [ActivityStats(20.3136, 9.3464).draw(rng) for _ in range(200)]

        assert all(value == round(value) for value in draws)

    def test_the_interval_is_clipped_at_zero(self) -> None:
        """mean - std goes negative at late timepoints; activity cannot."""
        from spectro_nn.core.phantoms import ActivityStats

        rng = np.random.default_rng(2)
        draws = [ActivityStats(mean=1.0, std=5.0).draw(rng) for _ in range(500)]

        assert min(draws) >= 0.0
        assert max(draws) <= 6.0

    def test_the_cohort_table_carries_the_measured_reference_values(self) -> None:
        """These are spectro's activity_concentrations.yaml, not round numbers."""
        from spectro_nn.core.phantoms import COHORT_ACTIVITY

        assert set(COHORT_ACTIVITY) == {"t24", "t48", "t72", "t168"}
        assert COHORT_ACTIVITY["t24"]["kidney"].mean == pytest.approx(418.3660)
        assert COHORT_ACTIVITY["t24"]["kidney"].std == pytest.approx(130.9832)
        assert COHORT_ACTIVITY["t168"]["background"].mean == pytest.approx(1.7532)


class TestDeterminism:
    """One seed, one phantom — bit for bit, and without touching global RNG."""

    def test_the_same_seed_reproduces_every_volume(self) -> None:
        first, second = _phantom(seed=17), _phantom(seed=17)

        for left, right in zip(_volumes(first), _volumes(second), strict=True):
            assert np.array_equal(left, right)
        assert first.meta == second.meta

    def test_a_different_seed_gives_a_different_phantom(self) -> None:
        assert not np.array_equal(_phantom(seed=17).smi_map, _phantom(seed=18).smi_map)

    def test_the_global_numpy_seed_does_not_reach_it(self) -> None:
        """Global seeding is the reproducibility bug that hides for months."""
        np.random.seed(1234)
        first = _phantom(seed=17)
        np.random.seed(9999)
        second = _phantom(seed=17)

        assert np.array_equal(first.smi_map, second.smi_map)


class TestLesionMapLabelContract:
    """0 background, 1 left kidney, 2 right kidney, >= 3 one per lesion."""

    def test_labels_are_the_two_kidneys_then_one_per_lesion(self) -> None:
        from spectro_nn.core.phantoms import LESION_MIN_LABEL

        phantom = _phantom(seed=3)
        n_lesions = len(phantom.meta["lesions"])

        expected = {0, 1, 2} | {LESION_MIN_LABEL + index for index in range(n_lesions)}
        assert set(np.unique(phantom.lesion_maps).tolist()) == expected

    def test_the_numbering_matches_the_shared_label_module(self) -> None:
        """core.phantoms copies these to stay import-free; they must agree."""
        from spectro_nn.core import labels, phantoms

        assert labels.LESION_MAP_KIDNEY_LABELS == (
            phantoms.LESION_MAP_KIDNEY_LEFT,
            phantoms.LESION_MAP_KIDNEY_RIGHT,
        )
        assert labels.LESION_MIN_LABEL == phantoms.LESION_MIN_LABEL

    def test_label_one_is_the_patient_left_kidney(self) -> None:
        """+x is patient-left, so label 1 sits at the higher x indices."""
        phantom = _phantom(seed=3)

        left_x = np.argwhere(phantom.lesion_maps == 1)[:, 2].mean()
        right_x = np.argwhere(phantom.lesion_maps == 2)[:, 2].mean()

        assert left_x > right_x

    def test_the_kidney_labels_select_the_same_voxels_as_the_segmentation(
        self,
    ) -> None:
        from spectro_nn.core.labels import TOTALSEG_KIDNEY_LABELS
        from spectro_nn.core.phantoms import SEG_KIDNEY_LEFT, SEG_KIDNEY_RIGHT

        phantom = _phantom(seed=3)

        assert {SEG_KIDNEY_LEFT, SEG_KIDNEY_RIGHT} <= set(TOTALSEG_KIDNEY_LABELS)
        assert np.array_equal(
            phantom.lesion_maps == 1, phantom.segmentation == SEG_KIDNEY_LEFT
        )
        assert np.array_equal(
            phantom.lesion_maps == 2, phantom.segmentation == SEG_KIDNEY_RIGHT
        )

    def test_each_lesion_label_covers_exactly_its_recorded_sphere(self) -> None:
        phantom = _phantom(seed=3)

        for entry in phantom.meta["lesions"]:
            count = int((phantom.lesion_maps == entry["label"]).sum())
            assert count == entry["n_voxels"]
            assert count >= 1

    def test_the_skeleton_labels_are_ones_the_pipeline_calls_bone(self) -> None:
        from spectro_nn.core.labels import TOTALSEG_BONE_LABELS
        from spectro_nn.core.phantoms import SEG_SACRUM, SEG_VERTEBRA

        phantom = _phantom(seed=3)

        assert {SEG_SACRUM, SEG_VERTEBRA} <= set(TOTALSEG_BONE_LABELS)
        assert np.isin(phantom.segmentation, [SEG_SACRUM, SEG_VERTEBRA]).any()


class TestActivityValues:
    """Every voxel carries a drawn concentration, and outside the body: none."""

    def test_activity_is_exactly_zero_outside_the_body(self) -> None:
        phantom = _phantom(seed=8)

        assert phantom.smi_map[phantom.body_mask == 0].max() == 0

    def test_the_drawn_values_lie_inside_the_specs_intervals(self) -> None:
        spec = _spec()
        meta = _phantom(seed=8, spec=spec).meta

        for value, stats in (
            (meta["background_kbq_ml"], spec.background),
            (meta["kidney_kbq_ml"], spec.kidney),
            *[(v, spec.lesion) for v in meta["lesion_kbq_ml"]],
        ):
            assert max(0.0, stats.mean - stats.std) - 0.5 <= value
            assert value <= stats.mean + stats.std + 0.5

    def test_no_voxel_carries_a_value_that_was_never_drawn(self) -> None:
        phantom = _phantom(seed=8)
        meta = phantom.meta

        drawn = {
            0,
            *np.rint(
                [
                    meta["background_kbq_ml"],
                    meta["kidney_kbq_ml"],
                    meta["lung_kbq_ml"],
                    *meta["lesion_kbq_ml"],
                ]
            ).astype(int),
        }
        assert set(np.unique(phantom.smi_map).tolist()) <= drawn

    def test_kidneys_and_lesions_carry_their_own_concentration(self) -> None:
        phantom = _phantom(seed=8)
        kidney = round(phantom.meta["kidney_kbq_ml"])

        assert np.all(phantom.smi_map[phantom.lesion_maps == 1] == kidney)
        assert np.all(phantom.smi_map[phantom.lesion_maps == 2] == kidney)
        for entry in phantom.meta["lesions"]:
            voxels = phantom.smi_map[phantom.lesion_maps == entry["label"]]
            assert np.all(voxels == round(entry["activity_kbq_ml"]))

    def test_lungs_get_the_documented_fraction_of_background(self) -> None:
        """The fraction is an assumption, so the test states it out loud."""
        from spectro_nn.core.phantoms import (
            LUNG_BACKGROUND_FRACTION,
            SEG_LUNG_LEFT,
            SEG_LUNG_RIGHT,
        )

        phantom = _phantom(seed=8)
        lungs = np.isin(phantom.segmentation, [SEG_LUNG_LEFT, SEG_LUNG_RIGHT])
        expected = round(phantom.meta["background_kbq_ml"] * LUNG_BACKGROUND_FRACTION)

        assert LUNG_BACKGROUND_FRACTION == 0.25
        assert lungs.any()
        assert np.all(phantom.smi_map[lungs] == expected)

    def test_soft_tissue_carries_the_background_concentration(self) -> None:
        phantom = _phantom(seed=8)
        soft = (phantom.body_mask == 1) & (phantom.segmentation == 0)
        soft &= phantom.lesion_maps == 0

        assert np.all(phantom.smi_map[soft] == round(phantom.meta["background_kbq_ml"]))


class TestOrgansOwnTheirVoxels:
    """Lesions overlap neither the kidneys nor each other, and stay inside."""

    def test_lesions_never_touch_a_kidney(self) -> None:
        from spectro_nn.core.phantoms import LESION_MIN_LABEL

        phantom = _phantom(seed=21)
        kidneys = np.isin(phantom.lesion_maps, [1, 2])
        lesions = phantom.lesion_maps >= LESION_MIN_LABEL

        assert not (kidneys & lesions).any()

    def test_lesion_spheres_are_mutually_disjoint(self) -> None:
        from spectro_nn.core.phantoms import lesion_sphere_mask

        phantom = _phantom(seed=21)
        spec = _spec()
        placements = [_placement(entry) for entry in phantom.meta["lesions"]]
        masks = [lesion_sphere_mask(p, spec.shape, spec.voxel_mm) for p in placements]

        total = sum(int(mask.sum()) for mask in masks)
        union = np.zeros(spec.shape, dtype=bool)
        for mask in masks:
            union |= mask
        assert int(union.sum()) == total

    def test_every_lesion_voxel_is_inside_the_body(self) -> None:
        from spectro_nn.core.phantoms import LESION_MIN_LABEL

        phantom = _phantom(seed=21)
        lesions = phantom.lesion_maps >= LESION_MIN_LABEL

        assert np.all(phantom.body_mask[lesions] == 1)

    def test_lesions_are_bone_metastases_where_the_skeleton_allows(self) -> None:
        phantom = _phantom(seed=21)

        assert phantom.meta["lesions"]
        assert phantom.meta["n_lesions_in_bone"] >= 1


class TestDrawLesionPlacements:
    """Placement in isolation: bone first, soft tissue as the fallback."""

    def test_bone_is_preferred_when_there_is_room(self) -> None:
        from spectro_nn.core.phantoms import draw_lesion_placements

        spec = replace(_spec(), n_lesions=(3, 3), lesion_diameter_mm=(8.0, 8.0))
        bone = np.zeros(spec.shape, dtype=bool)
        bone[:, 10:14, 10:14] = True
        soft = np.ones(spec.shape, dtype=bool)
        blocked = np.zeros(spec.shape, dtype=bool)

        placements = draw_lesion_placements(
            np.random.default_rng(0), spec, bone, soft, blocked
        )

        assert len(placements) == 3
        assert {p.tissue for p in placements} == {"bone"}

    def test_soft_tissue_takes_over_when_there_is_no_bone(self) -> None:
        from spectro_nn.core.phantoms import draw_lesion_placements

        spec = replace(_spec(), n_lesions=(3, 3), lesion_diameter_mm=(8.0, 8.0))
        empty = np.zeros(spec.shape, dtype=bool)
        soft = np.ones(spec.shape, dtype=bool)

        placements = draw_lesion_placements(
            np.random.default_rng(0), spec, empty, soft, empty
        )

        assert {p.tissue for p in placements} == {"soft"}

    def test_a_blocked_volume_yields_no_placements_at_all(self) -> None:
        """Rather than a lesion on top of a kidney, there is simply no lesion."""
        from spectro_nn.core.phantoms import draw_lesion_placements

        spec = replace(_spec(), n_lesions=(3, 3))
        full = np.ones(spec.shape, dtype=bool)

        placements = draw_lesion_placements(
            np.random.default_rng(0), spec, full, full, full
        )

        assert placements == []

    def test_no_sphere_intersects_the_blocked_mask(self) -> None:
        from spectro_nn.core.phantoms import (
            draw_lesion_placements,
            lesion_sphere_mask,
        )

        spec = replace(_spec(), n_lesions=(4, 4), lesion_diameter_mm=(8.0, 16.0))
        soft = np.ones(spec.shape, dtype=bool)
        blocked = np.zeros(spec.shape, dtype=bool)
        blocked[:, :, 16:] = True

        placements = draw_lesion_placements(
            np.random.default_rng(1), spec, np.zeros(spec.shape, bool), soft, blocked
        )

        assert placements
        for placement in placements:
            sphere = lesion_sphere_mask(placement, spec.shape, spec.voxel_mm)
            assert not (sphere & blocked).any()

    def test_the_count_stays_inside_the_requested_range(self) -> None:
        from spectro_nn.core.phantoms import draw_lesion_placements

        spec = replace(_spec(), n_lesions=(1, 3), lesion_diameter_mm=(8.0, 8.0))
        soft = np.ones(spec.shape, dtype=bool)
        empty = np.zeros(spec.shape, dtype=bool)

        for seed in range(12):
            placements = draw_lesion_placements(
                np.random.default_rng(seed), spec, empty, soft, empty
            )
            assert 1 <= len(placements) <= 3


class TestDtypesAndQuantisation:
    """int16 kBq/ml is the staged dtype, and it is lossy where it matters."""

    def test_every_volume_has_the_dtype_the_stage_expects(self) -> None:
        phantom = _phantom(seed=4)

        assert phantom.smi_map.dtype == np.int16
        assert phantom.ct.dtype == np.int16
        assert phantom.rho_map.dtype == np.float32
        assert phantom.lesion_maps.dtype == np.int16
        assert phantom.segmentation.dtype == np.int16
        assert phantom.body_mask.dtype == np.uint8
        assert set(np.unique(phantom.body_mask).tolist()) <= {0, 1}

    def test_activity_is_non_negative_and_inside_the_int16_range(self) -> None:
        phantom = _phantom(seed=4)

        assert phantom.smi_map.min() >= 0
        assert phantom.smi_map.max() <= np.iinfo(np.int16).max

    def test_a_late_timepoint_collapses_onto_a_handful_of_values(self) -> None:
        """t168 background is ~1.75 kBq/ml: the whole spread rounds to {1,2,3}."""
        from spectro_nn.core.phantoms import build_phantom, timepoint_spec

        spec = timepoint_spec("t168", _SHAPE, _VOXEL_MM)
        backgrounds = {
            build_phantom(spec, seed).meta["background_kbq_ml"] for seed in range(40)
        }

        assert backgrounds <= {1.0, 2.0, 3.0}

    def test_late_timepoint_lungs_round_away_to_nothing(self) -> None:
        """A quarter of 2 kBq/ml is 0.5, and int16 has nowhere to put it."""
        from spectro_nn.core.phantoms import (
            SEG_LUNG_LEFT,
            SEG_LUNG_RIGHT,
            build_phantom,
            timepoint_spec,
        )

        phantom = build_phantom(timepoint_spec("t168", _SHAPE, _VOXEL_MM), 11)
        lungs = np.isin(phantom.segmentation, [SEG_LUNG_LEFT, SEG_LUNG_RIGHT])

        assert phantom.meta["lung_kbq_ml"] > 0.0
        assert phantom.smi_map[lungs].max() == 0
        # The pre-rounding draw is the only surviving record of the intent.
        assert phantom.meta["background_kbq_ml"] > 0.0

    def test_an_unknown_timepoint_raises_rather_than_defaulting(self) -> None:
        from spectro_nn.core.phantoms import timepoint_spec

        with pytest.raises(ValueError, match="Unknown timepoint"):
            timepoint_spec("t999", _SHAPE, _VOXEL_MM)


class TestKidneyVolume:
    """A kidney rasterises to the millilitres that were asked for."""

    def test_both_kidneys_land_in_the_requested_range(self) -> None:
        spec = replace(_spec(), kidney_volume_ml=(120.0, 200.0))
        voxel_ml = spec.voxel_ml

        for seed in range(6):
            phantom = _phantom(seed=seed, spec=spec)
            for label in (1, 2):
                realised = float((phantom.lesion_maps == label).sum()) * voxel_ml
                assert 120.0 - voxel_ml <= realised <= 200.0 + voxel_ml

    def test_the_realised_volume_matches_the_drawn_one(self) -> None:
        """Growing to an exact voxel count, not thresholding, is what buys this."""
        spec = _spec()
        phantom = _phantom(seed=2, spec=spec)

        for side in ("left", "right"):
            drawn = phantom.meta["kidney_volume_ml_drawn"][side]
            realised = phantom.meta["kidney_volume_ml_realised"][side]
            assert abs(realised - drawn) <= spec.voxel_ml

    def test_a_narrow_range_is_still_respected(self) -> None:
        spec = replace(_spec(), kidney_volume_ml=(150.0, 150.0))
        phantom = _phantom(seed=2, spec=spec)

        realised = float((phantom.lesion_maps == 1).sum()) * spec.voxel_ml
        assert abs(realised - 150.0) <= spec.voxel_ml


class TestVoxelSizeScaling:
    """voxel_mm sets physical size: a finer grid means more voxels, not more organ."""

    def test_halving_the_spacing_octuples_the_kidney(self) -> None:
        coarse = _phantom(seed=6, spec=_spec())
        fine = _phantom(
            seed=6,
            spec=replace(_spec(), shape=(48, 64, 64), voxel_mm=(4.0, 4.0, 4.0)),
        )

        for label in (1, 2):
            coarse_count = int((coarse.lesion_maps == label).sum())
            fine_count = int((fine.lesion_maps == label).sum())
            assert fine_count == pytest.approx(8 * coarse_count, rel=0.02)

    def test_the_body_scales_the_same_way(self) -> None:
        coarse = _phantom(seed=6, spec=_spec())
        fine = _phantom(
            seed=6,
            spec=replace(_spec(), shape=(48, 64, 64), voxel_mm=(4.0, 4.0, 4.0)),
        )

        ratio = int(fine.body_mask.sum()) / int(coarse.body_mask.sum())
        assert ratio == pytest.approx(8.0, rel=0.02)

    def test_the_drawn_millilitres_do_not_depend_on_the_grid(self) -> None:
        coarse = _phantom(seed=6, spec=_spec())
        fine = _phantom(
            seed=6,
            spec=replace(_spec(), shape=(48, 64, 64), voxel_mm=(4.0, 4.0, 4.0)),
        )

        assert (
            coarse.meta["kidney_volume_ml_drawn"] == fine.meta["kidney_volume_ml_drawn"]
        )


class TestDensityAndCt:
    """CT is written by inverting the fit the pipeline uses to read it back."""

    def test_the_four_tissue_densities_are_the_documented_ones(self) -> None:
        from spectro_nn.core.phantoms import (
            RHO_AIR,
            RHO_BONE,
            RHO_LUNG,
            RHO_SOFT_TISSUE,
        )

        phantom = _phantom(seed=9)

        # float32, so the constants are compared at that precision.
        present = sorted(np.unique(phantom.rho_map).tolist())
        assert present == pytest.approx(
            [RHO_AIR, RHO_LUNG, RHO_SOFT_TISSUE, RHO_BONE], abs=1e-6
        )

    def test_outside_the_body_is_air(self) -> None:
        from spectro_nn.core.phantoms import RHO_AIR

        phantom = _phantom(seed=9)

        assert np.all(phantom.rho_map[phantom.body_mask == 0] == RHO_AIR)

    def test_the_ct_round_trips_back_to_the_density(self) -> None:
        """One HU is 1.1e-3 g/cm3, so rounding HU costs at most half of that."""
        from spectro_nn.core.phantoms import hu_to_density

        phantom = _phantom(seed=9)

        recovered = hu_to_density(phantom.ct.astype(np.float64))
        assert np.abs(recovered - phantom.rho_map).max() < 1e-3

    def test_the_hu_values_are_physically_sane(self) -> None:
        phantom = _phantom(seed=9)
        values = np.unique(phantom.ct)

        assert values.min() < -900  # air
        assert -850 < values[1] < -600  # lung
        assert values.max() > 300  # bone

    def test_the_hu_fit_matches_the_sibling_pipelines_calibration(self) -> None:
        """These coefficients are spectro's HuFitParams; a drift breaks density."""
        from spectro_nn.core.phantoms import (
            HU_FIT_A,
            HU_FIT_B,
            HU_FIT_BEND,
            HU_FIT_C,
        )

        assert (HU_FIT_A, HU_FIT_B, HU_FIT_C, HU_FIT_BEND) == (
            0.00107580764068228,
            1.07372817404019,
            0.0005416465288365,
            -52.9427892054967,
        )


class TestSpecValidation:
    """A spec that would silently produce a wrong phantom is rejected."""

    def test_a_body_wider_than_the_field_of_view_raises(self) -> None:
        from spectro_nn.core.phantoms import PhantomSpec

        with pytest.raises(ValueError, match="body_radius_frac"):
            PhantomSpec(shape=_SHAPE, body_radius_frac=(0.3, 0.7))

    def test_an_inverted_lesion_count_range_raises(self) -> None:
        from spectro_nn.core.phantoms import PhantomSpec

        with pytest.raises(ValueError, match="n_lesions"):
            PhantomSpec(shape=_SHAPE, n_lesions=(4, 2))

    def test_a_non_positive_voxel_size_raises(self) -> None:
        from spectro_nn.core.phantoms import PhantomSpec

        with pytest.raises(ValueError, match="voxel_mm"):
            PhantomSpec(shape=_SHAPE, voxel_mm=(4.0, 0.0, 4.0))

    def test_an_empty_grid_raises(self) -> None:
        from spectro_nn.core.phantoms import PhantomSpec

        with pytest.raises(ValueError, match="shape"):
            PhantomSpec(shape=(0, 32, 32))
