"""Radial profile geometry: does the coordinate mean what the plot claims."""

from __future__ import annotations

import numpy as np
import pytest

from spectro_nn.core.dosimetry.radial import (
    SURFACE_PCT,
    crossover_pct,
    equivalent_radius_mm,
    radial_bin_edges,
    radial_coordinate_pct,
    radial_profile,
    signed_distance_mm,
    surface_on_bin_edge,
)

SPACING = (2.0, 2.0, 2.0)


def _ball(shape: int = 41, radius_mm: float = 20.0) -> np.ndarray:
    """A digitized sphere centred in a cube, on ``SPACING``."""
    idx = np.indices((shape, shape, shape)).astype(np.float64)
    center = (shape - 1) / 2.0
    dist = np.sqrt(sum(((i - center) * SPACING[0]) ** 2 for i in idx))
    return dist <= radius_mm


def test_equivalent_radius_matches_sphere_formula() -> None:
    # A 1000 mm^3 volume of 1 mm^3 voxels: r = (3*1000/4pi)^(1/3).
    assert equivalent_radius_mm(1000, 1.0) == pytest.approx(6.2035, abs=1e-3)


def test_signed_distance_is_symmetric_about_the_surface() -> None:
    mask = np.zeros((7, 7, 7), dtype=bool)
    mask[2:5, 2:5, 2:5] = True
    sd = signed_distance_mm(mask, SPACING)
    # Outermost inside voxel and first outside voxel sit half a voxel either
    # side of the surface — the half-voxel shift is what puts them there.
    assert sd[2, 3, 3] == pytest.approx(-SPACING[0] / 2.0)
    assert sd[1, 3, 3] == pytest.approx(SPACING[0] / 2.0)


def test_sphere_surface_lands_at_100_percent() -> None:
    mask = _ball()
    radius_pct, r_eq = radial_coordinate_pct(mask, SPACING)
    assert r_eq == pytest.approx(20.0, rel=0.02)
    # Every voxel of a sphere is inside 100 %, and the outermost shell is close
    # to it — a digitized surface cannot land exactly on it.
    assert radius_pct[mask].max() < SURFACE_PCT
    assert radius_pct[mask].max() > SURFACE_PCT - 10.0
    assert radius_pct[~mask].min() > SURFACE_PCT - 10.0


def test_sphere_centre_reaches_zero_percent() -> None:
    radius_pct, _ = radial_coordinate_pct(_ball(), SPACING)
    assert radius_pct.min() < 5.0


def test_flat_roi_never_reaches_the_centre() -> None:
    """A slab has no voxel a full equivalent radius below its surface."""
    mask = np.zeros((31, 31, 31), dtype=bool)
    mask[15:17, 5:26, 5:26] = True
    radius_pct, _ = radial_coordinate_pct(mask, SPACING)
    assert radius_pct[mask].min() > 80.0


def test_empty_mask_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty mask"):
        radial_coordinate_pct(np.zeros((4, 4, 4), dtype=bool), SPACING)


def test_bin_edges_cover_the_range_and_start_at_zero() -> None:
    edges = radial_bin_edges(10.0, 200.0)
    assert edges[0] == 0.0
    assert edges[-1] == 200.0
    assert len(edges) == 21


@pytest.mark.parametrize(
    ("width", "on_edge"), [(10.0, True), (5.0, True), (25.0, True), (30.0, False)]
)
def test_surface_on_bin_edge(width: float, on_edge: bool) -> None:
    assert surface_on_bin_edge(width) is on_edge


def test_uniform_sphere_profile_is_flat_inside_and_zero_outside() -> None:
    mask = _ball()
    volumes = {"true": np.where(mask, 100.0, 0.0)}
    profile = radial_profile(volumes, mask, spacing=SPACING, bin_width_pct=10.0)
    means = profile.means_bq_ml["true"]
    inner = means[profile.bin_hi_pct <= 90.0]
    outer = means[profile.bin_lo_pct >= 110.0]
    assert np.allclose(inner[np.isfinite(inner)], 100.0)
    assert np.allclose(outer[np.isfinite(outer)], 0.0)


def test_enclosed_activity_at_the_surface_matches_the_roi_total() -> None:
    """The 100 % point of the cumulative curve is the ROI activity the TAC uses."""
    mask = _ball()
    conc = np.where(mask, 7.0, 0.0)
    profile = radial_profile({"true": conc}, mask, spacing=SPACING, bin_width_pct=10.0)
    voxel_volume_ml = SPACING[0] ** 3 / 1000.0
    roi_total = conc[mask].sum() * voxel_volume_ml
    at_surface = profile.cumulative_bq("true")[profile.bin_hi_pct == SURFACE_PCT][0]
    assert at_surface == pytest.approx(roi_total, rel=1e-6)


def test_sparse_shells_are_suppressed_not_averaged() -> None:
    mask = _ball()
    profile = radial_profile(
        {"true": np.where(mask, 1.0, 0.0)},
        mask,
        spacing=SPACING,
        bin_width_pct=10.0,
        min_voxels=10**6,
    )
    assert np.isnan(profile.means_bq_ml["true"]).all()
    # Only the mean is withheld; the sum, and the cumulative curve built on it,
    # still report exactly what those voxels hold.
    assert not np.isnan(profile.totals_bq["true"]).any()
    assert profile.cumulative_bq("true")[-1] > 0.0


def test_other_lesions_are_excluded_from_the_outer_shells() -> None:
    mask = _ball(radius_mm=10.0)
    # Just outside the ball but inside the profiled range: R_eq is ~10 mm, so
    # 200 % reaches ~10 mm past the surface and this blob sits ~6 mm past it.
    neighbour = np.zeros_like(mask)
    neighbour[28:31, 19:22, 19:22] = True
    conc = np.where(neighbour, 500.0, 0.0)
    with_neighbour = radial_profile({"x": conc}, mask, spacing=SPACING)
    without = radial_profile({"x": conc}, mask, exclude=neighbour, spacing=SPACING)
    assert without.excluded_n_voxels > 0
    assert np.nansum(without.totals_bq["x"]) == pytest.approx(0.0)
    assert np.nansum(with_neighbour.totals_bq["x"]) > 0.0


def test_crossover_finds_where_the_prediction_stops_winning() -> None:
    mask = _ball()
    radius_pct, _ = radial_coordinate_pct(mask, SPACING)
    true = np.where(mask, 10.0, 0.0)
    # Prediction matches truth out to 140 %, then overshoots hard; the input is
    # wrong by a constant everywhere outside the lesion.
    prediction = np.where(radius_pct < 140.0, true, true + 20.0)
    inp = true + 1.0
    profile = radial_profile(
        {"input": inp, "prediction": prediction, "true": true},
        mask,
        spacing=SPACING,
        bin_width_pct=10.0,
    )
    crossover = crossover_pct(profile)
    assert crossover is not None
    assert 130.0 <= crossover <= 160.0


def test_crossover_is_none_when_the_prediction_never_loses() -> None:
    mask = _ball()
    true = np.where(mask, 10.0, 0.0)
    profile = radial_profile(
        {"input": true + 5.0, "prediction": true + 0.1, "true": true},
        mask,
        spacing=SPACING,
        bin_width_pct=10.0,
    )
    assert crossover_pct(profile) is None


def test_crossover_needs_all_three_sources() -> None:
    mask = _ball()
    true = np.where(mask, 10.0, 0.0)
    profile = radial_profile({"input": true, "true": true}, mask, spacing=SPACING)
    assert crossover_pct(profile) is None


def test_dead_zone_is_half_a_voxel_either_side_of_the_surface() -> None:
    """No voxel centre samples the surface, and the profile says how wide that
    blind band is."""
    mask = _ball()
    profile = radial_profile({"true": mask.astype(float)}, mask, spacing=SPACING)
    expected = SURFACE_PCT * (SPACING[0] / 2.0) / profile.r_eq_mm
    assert profile.dead_zone_pct == pytest.approx(expected)

    radius_pct, _ = radial_coordinate_pct(mask, SPACING)
    dz = profile.dead_zone_pct
    blind = (radius_pct > SURFACE_PCT - dz) & (radius_pct < SURFACE_PCT + dz)
    assert not blind.any()


def test_bins_finer_than_the_dead_zone_come_back_empty() -> None:
    """The gap the page has to draw across, and the number that predicts it."""
    mask = _ball()
    profile = radial_profile(
        {"true": mask.astype(float)}, mask, spacing=SPACING, bin_width_pct=2.0
    )
    assert profile.dead_zone_pct > 2.0
    straddling = (profile.bin_lo_pct >= SURFACE_PCT - profile.dead_zone_pct) & (
        profile.bin_hi_pct <= SURFACE_PCT + profile.dead_zone_pct
    )
    assert straddling.any()
    assert (profile.n_voxels[straddling] == 0).all()


def test_crossover_ignores_ties_in_the_far_background() -> None:
    """Both sources sitting on background is not the prediction losing."""
    mask = _ball()
    radius_pct, _ = radial_coordinate_pct(mask, SPACING)
    background = 5.0
    true = np.where(mask, 100.0, 0.0) + background
    # Identical to truth everywhere outside the lesion: err_a == err_b == 0.
    inp = np.where(radius_pct < SURFACE_PCT, true - 30.0, true)
    prediction = np.where(radius_pct < SURFACE_PCT, true - 5.0, true)
    profile = radial_profile(
        {"input": inp, "prediction": prediction, "true": true},
        mask,
        spacing=SPACING,
        bin_width_pct=10.0,
    )
    assert crossover_pct(profile) is None
