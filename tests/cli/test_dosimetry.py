"""ROI construction, time-activity fitting and dose in ``spectro dosimetry``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectro_nn.cli._dosimetry import (
    LU177_HALFLIFE_HOURS,
    MARGIN_SUFFIX,
    VOXEL_VOLUME_ML,
    build_roi_masks,
    compute_dosimetry,
    compute_shape_metrics,
    fit_tac,
    hybrid_auc,
    load_npz,
    resolve_input_key,
    s_value_gy_per_bq_s,
)

_SHAPE = (12, 12, 12)
_HOURS = (4.0, 24.0, 48.0)
# Effective half-life the synthetic timepoints decay with — below the 177Lu
# physical half-life, so the fits it produces are physically admissible.
_T_EFF_HOURS = 60.0

# TotalSegmentator labels used by the fixtures.
_L3 = 29  # vertebrae_L3
_L2 = 30  # vertebrae_L2


def _lesion_map(with_kidneys: bool = False) -> np.ndarray:
    """One lesion (label 3) sitting inside the L3 vertebra block."""
    lm = np.zeros(_SHAPE, dtype=np.int16)
    lm[2:4, 2:4, 2:4] = 3
    if with_kidneys:
        lm[8:10, 0:2, 0:2] = 1
        lm[8:10, 10:12, 10:12] = 2
    return lm


def _segmentation() -> np.ndarray:
    """L3 holds the lesion; L2 is a lesion-free vertebra that must be dropped."""
    seg = np.zeros(_SHAPE, dtype=np.int16)
    seg[1:6, 1:6, 1:6] = _L3
    seg[8:11, 8:11, 8:11] = _L2
    return seg


def _write_timepoints(
    folder: Path,
    smi_shape: tuple[int, ...] | None = _SHAPE,
    hours: tuple[float, ...] = _HOURS,
    with_segmentation: bool = True,
    with_kidneys: bool = False,
) -> Path:
    """Write one NPZ per timepoint; ``smi_shape=None`` omits ``smi_map``.

    Each timepoint is a fixed spatial pattern scaled by a mono-exponential
    decay, so the time-activity fits have something physical to recover. Drawing
    fresh noise per timepoint instead produced non-decaying curves, which
    ``fit_tac`` now (correctly) rejects as unfittable.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pattern = {
        "recon_act_conc": rng.random(_SHAPE).astype(np.float32),
        "inference": rng.random(_SHAPE).astype(np.float32),
        "true_act_conc": rng.random(_SHAPE).astype(np.float32),
    }
    if smi_shape is not None:
        pattern["smi_map"] = rng.random(smi_shape).astype(np.float32)

    for h in hours:
        decay = float(np.exp(-np.log(2) * h / _T_EFF_HOURS))
        payload: dict[str, np.ndarray] = {
            key: (arr * decay).astype(np.float32) for key, arr in pattern.items()
        }
        payload["lesion_maps"] = _lesion_map(with_kidneys=with_kidneys)
        if with_segmentation:
            payload["segmentation"] = _segmentation()
        np.savez_compressed(folder / f"patient_{h:g}h.npz", **payload)
    return folder


# ---------------------------------------------------------------------------
# Ground-truth source selection
# ---------------------------------------------------------------------------


def test_pinned_smi_map_is_used_as_true(tmp_path: Path) -> None:
    result = compute_dosimetry(_write_timepoints(tmp_path), true_source="smi_map")
    assert result["has_true"] is True
    assert result["true_key"] == "smi_map"
    roi = result["rois"]["lesion_1"]
    assert roi["cumulated_activity_true"] is not None
    assert roi["pct_diff_input_vs_true"] is not None
    assert roi["pct_diff_prediction_vs_true"] is not None


def test_channel_axis_smi_map_is_squeezed(tmp_path: Path) -> None:
    """A (1, D, H, W) ground truth must still index the 3-D ROI masks."""
    folder = _write_timepoints(tmp_path, smi_shape=(1, *_SHAPE))
    result = compute_dosimetry(folder, true_source="smi_map")
    assert result["has_true"] is True
    assert result["true_key"] == "smi_map"


def test_missing_pinned_true_source_raises(tmp_path: Path) -> None:
    """Silently dropping the pinned source hid every true comparison."""
    folder = _write_timepoints(tmp_path, smi_shape=None)
    with pytest.raises(ValueError, match="smi_map"):
        compute_dosimetry(folder, true_source="smi_map")


def test_auto_falls_back_without_smi_map(tmp_path: Path) -> None:
    result = compute_dosimetry(_write_timepoints(tmp_path, smi_shape=None))
    assert result["has_true"] is True
    assert result["true_key"] == "true_act_conc"


def test_shape_mismatch_against_roi_grid_raises(tmp_path: Path) -> None:
    folder = _write_timepoints(tmp_path, smi_shape=(4, 4, 4))
    with pytest.raises(ValueError, match="cannot mask ROIs"):
        load_npz(next(folder.glob("*.npz")), true_source="smi_map")


def test_per_timepoint_segmentation_used_independently(tmp_path: Path) -> None:
    """Real patient data: no lesion_map, segmentation only — and segmentation
    (and even the grid it sits on) can drift between independent
    acquisitions. ROI masks must come from each timepoint's own segmentation,
    not be reused from the first timepoint for every other one."""

    def _seg(shape: tuple[int, ...], right: bool, left: bool) -> np.ndarray:
        seg = np.zeros(shape, dtype=np.int16)
        if right:
            seg[0:2, 0:2, 0:2] = 2
        if left:
            seg[0:2, 0:2, 8:10] = 3
        return seg

    # kidney_right only segmented at the first two timepoints; the third is
    # also on a differently-shaped grid (independent acquisition).
    specs = [
        (4.0, _SHAPE, True, True),
        (24.0, _SHAPE, True, True),
        (48.0, (13, 12, 12), False, True),
    ]
    for h, shape, has_right, has_left in specs:
        decay = float(np.exp(-np.log(2) * h / _T_EFF_HOURS))
        np.savez_compressed(
            tmp_path / f"patient_{h:g}h.npz",
            recon_act_conc=np.full(shape, decay, dtype=np.float32),
            segmentation=_seg(shape, has_right, has_left),
        )

    result = compute_dosimetry(tmp_path, require_lesion_map=False)

    assert "kidney_right" in result["rois"]
    assert "kidney_left" in result["rois"]
    # kidney_right: fitted only from the timepoints that actually segmented it.
    assert len(result["rois"]["kidney_right"]["timepoints"]) == 2
    # kidney_left: present (and correctly masked despite the shape change) at
    # all three.
    assert len(result["rois"]["kidney_left"]["timepoints"]) == 3


# ---------------------------------------------------------------------------
# ROI construction
# ---------------------------------------------------------------------------


def _roi_set(with_segmentation: bool = True) -> dict[str, np.ndarray]:
    data: dict[str, np.ndarray] = {
        "input": np.ones(_SHAPE, dtype=np.float32),
        "lesion_map": _lesion_map(),
    }
    if with_segmentation:
        data["segmentation"] = _segmentation()
    return data


def test_only_lesion_bearing_bones_get_per_bone_marrow_rois() -> None:
    roi_set = build_roi_masks(_roi_set())

    assert roi_set.lesion_bearing_bones == ["vertebrae_L3"]
    assert "vertebrae_L3_marrow" in roi_set.masks
    # L2 holds no lesion, so it gets no ROI of its own — but it is still part of
    # the whole-marrow aggregate.
    assert not any(name.startswith("vertebrae_L2") for name in roi_set.masks)
    assert roi_set.marrow_bones == ["vertebrae_L3", "vertebrae_L2"]
    # This fixture's lesion_map carries no kidney label (1/2), so none appear.
    assert not any("kidney" in name for name in roi_set.masks)


def test_kidney_rois_are_built_from_lesion_map_labels_1_and_2() -> None:
    data = _roi_set(with_segmentation=False)
    lm = data["lesion_map"]
    lm[0:2, 0:2, 0:2] = 1  # left kidney
    lm[10:12, 10:12, 10:12] = 2  # right kidney

    roi_set = build_roi_masks(data)

    assert "kidney_left" in roi_set.masks
    assert "kidney_right" in roi_set.masks
    assert int(roi_set.masks["kidney_left"].sum()) == 8
    assert int(roi_set.masks["kidney_right"].sum()) == 8
    assert not (roi_set.masks["kidney_left"] & roi_set.masks["kidney_right"]).any()


def test_absent_kidney_label_yields_no_kidney_roi() -> None:
    roi_set = build_roi_masks(_roi_set())
    assert "kidney_left" not in roi_set.masks
    assert "kidney_right" not in roi_set.masks


def test_marrow_roi_excludes_lesion_voxels() -> None:
    roi_set = build_roi_masks(_roi_set())
    lesion = _lesion_map() >= 3
    bone = _segmentation() == _L3

    marrow = roi_set.masks["vertebrae_L3_marrow"]
    assert not (marrow & lesion).any()
    assert int(marrow.sum()) == int(bone.sum()) - int((bone & lesion).sum())


def test_margin_roi_removes_the_spill_ring() -> None:
    """The margin sibling must be a strict subset of the plain marrow ROI."""
    roi_set = build_roi_masks(_roi_set())
    marrow = roi_set.masks["vertebrae_L3_marrow"]
    margin = roi_set.masks[f"vertebrae_L3_marrow{MARGIN_SUFFIX}"]

    assert (margin & ~marrow).sum() == 0
    assert int(margin.sum()) < int(marrow.sum())


def test_lesion_bearing_aggregate_is_named_after_its_bones() -> None:
    roi_set = build_roi_masks(_roi_set())

    assert roi_set.lesion_bearing_roi == "red_bone_marrow_l3"
    assert np.array_equal(
        roi_set.masks["red_bone_marrow_l3"], roi_set.masks["vertebrae_L3_marrow"]
    )


def test_whole_marrow_spans_every_bone_not_just_lesion_bearing_ones() -> None:
    """Regression: ``red_bone_marrow`` used to be the lesion-bearing union.

    On a patient whose only lesion sits in one vertebra that made
    ``red_bone_marrow`` a byte-identical copy of that vertebra's ROI, under a
    name that claims to be the patient's whole red marrow.
    """
    roi_set = build_roi_masks(_roi_set())
    seg, lesion = _segmentation(), _lesion_map() >= 3

    whole = roi_set.masks["red_bone_marrow"]
    assert roi_set.whole_marrow_roi == "red_bone_marrow"
    assert np.array_equal(whole, ((seg == _L3) | (seg == _L2)) & ~lesion)
    assert not np.array_equal(whole, roi_set.masks["red_bone_marrow_l3"])
    assert int(whole.sum()) > int(roi_set.masks["red_bone_marrow_l3"].sum())


def test_whole_marrow_is_built_without_any_lesion() -> None:
    """Patient-level marrow dosimetry does not require a lesion to exist."""
    data = _roi_set()
    data["lesion_map"] = np.zeros(_SHAPE, dtype=np.int16)

    roi_set = build_roi_masks(data)

    assert roi_set.lesion_bearing_bones == []
    assert roi_set.lesion_bearing_roi is None
    assert not any(name.startswith("lesion_") for name in roi_set.masks)
    assert int(roi_set.masks["red_bone_marrow"].sum()) == int(
        ((_segmentation() == _L3) | (_segmentation() == _L2)).sum()
    )


def test_without_segmentation_only_lesion_rois(tmp_path: Path) -> None:
    roi_set = build_roi_masks(_roi_set(with_segmentation=False))
    assert list(roi_set.masks) == ["lesion_1", "lesion_1_margin3"]
    assert roi_set.lesion_bearing_bones == []
    assert roi_set.marrow_bones == []
    assert roi_set.whole_marrow_roi is None


def test_missing_lesion_map_raises(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "patient_4h.npz"
    np.savez_compressed(
        path,
        recon_act_conc=np.ones(_SHAPE, dtype=np.float32),
        segmentation=_segmentation(),
    )
    with pytest.raises(ValueError, match="no lesion map"):
        load_npz(path)


def test_real_data_without_lesion_map_uses_totalseg_kidneys(tmp_path: Path) -> None:
    """require_lesion_map=False: kidneys come from segmentation labels 2/3."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "patient_4h.npz"
    seg = _segmentation()
    seg[0:2, 0:2, 0:2] = 2  # kidney_right
    seg[10:12, 10:12, 10:12] = 3  # kidney_left
    np.savez_compressed(
        path,
        recon_act_conc=np.ones(_SHAPE, dtype=np.float32),
        segmentation=seg,
    )
    data = load_npz(path, require_lesion_map=False)
    assert "lesion_map" not in data

    roi_set = build_roi_masks(data)
    assert "kidney_right" in roi_set.masks
    assert "kidney_left" in roi_set.masks
    assert not any(name.startswith("lesion_") for name in roi_set.masks)
    # No lesion overlaps any bone, so no per-bone/lesion-bearing marrow ROI —
    # but the whole-body aggregate is still built from the marrow bones.
    assert roi_set.lesion_bearing_bones == []
    assert roi_set.whole_marrow_roi == "red_bone_marrow"


def test_real_data_without_lesion_map_or_segmentation_raises(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "patient_4h.npz"
    np.savez_compressed(path, recon_act_conc=np.ones(_SHAPE, dtype=np.float32))
    with pytest.raises(ValueError, match="no lesion map and no segmentation"):
        load_npz(path, require_lesion_map=False)


# ---------------------------------------------------------------------------
# Time-activity fit
# ---------------------------------------------------------------------------


def test_fit_recovers_a_known_mono_exponential() -> None:
    a0, t_eff_h = 5.0e7, 60.0
    hours = [4.0, 24.0, 48.0, 96.0]
    acts = [a0 * np.exp(-np.log(2) * h / t_eff_h) for h in hours]

    fit = fit_tac(hours, acts)

    assert fit is not None
    assert fit.a0_bq == pytest.approx(a0, rel=1e-4)
    assert fit.eff_half_life_hours == pytest.approx(t_eff_h, rel=1e-4)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-8)
    # Cumulated activity is integrated in seconds: A0 * T_eff[s] / ln2.
    expected = a0 * (t_eff_h * 3600.0) / np.log(2)
    assert fit.cumulated_activity_bq_s == pytest.approx(expected, rel=1e-4)


def test_flat_curve_has_undefined_r_squared() -> None:
    """Zero variance in the measurements leaves R^2 undefined, not 1.0."""
    fit = fit_tac([4.0, 24.0, 48.0], [1.0e6, 1.0e6, 1.0e6])
    assert fit is not None
    assert fit.r_squared is None


def test_fit_recovers_low_activity_curve() -> None:
    """A few-hundred-Bq ROI must fit as well as a megabecquerel one.

    Regression: the fit was seeded with a fixed A0 of 1e7 Bq and run on a time
    axis in seconds, which left the problem badly scaled. This noiseless series
    used to come back as A0=4.6e4 Bq, T_eff=0.72 h, R^2=-2.75.
    """
    a0, t_eff_h = 1.0e3, 53.0
    hours = [4.0, 24.0, 48.0, 96.0]
    acts = [a0 * np.exp(-np.log(2) * h / t_eff_h) for h in hours]

    fit = fit_tac(hours, acts)

    assert fit is not None
    assert fit.is_reliable
    assert fit.a0_bq == pytest.approx(a0, rel=1e-4)
    assert fit.eff_half_life_hours == pytest.approx(t_eff_h, rel=1e-4)


@pytest.mark.parametrize(
    ("name", "acts"),
    [
        ("flat", [880.5, 887.7, 891.7, 894.1]),
        ("rising", [600.0, 700.0, 850.0, 1000.0]),
    ],
)
def test_non_decaying_curve_is_flagged_and_yields_no_auc(
    name: str, acts: list[float]
) -> None:
    """T_eff can never exceed the 177Lu physical half-life.

    Least squares answers a non-decaying series by driving the decay constant to
    zero, which sent the analytic 0->inf integral to ~1e17 Bq*s. The parameters
    stay visible for inspection; the integral they imply does not. A
    non-decaying series is also a fit to a constant, so ``poor_fit`` is the
    reason reported.
    """
    fit = fit_tac([24.0, 48.0, 72.0, 168.0], acts)

    assert fit is not None
    assert not fit.is_reliable
    assert fit.unreliable_reason == "poor_fit"
    assert fit.eff_half_life_hours > LU177_HALFLIFE_HOURS
    assert fit.cumulated_activity_bq_s is None


def test_clean_but_too_slow_decay_reports_the_half_life_reason() -> None:
    """A well-described curve that simply decays too slowly keeps its own reason.

    R^2 is checked first, so this is what separates 'the model does not describe
    this curve' from 'T_eff came out longer than physics allows'.
    """
    t_eff_h = 3.0 * LU177_HALFLIFE_HOURS
    hours = [24.0, 48.0, 72.0, 168.0]
    acts = [1.0e4 * np.exp(-np.log(2) * h / t_eff_h) for h in hours]

    fit = fit_tac(hours, acts)

    assert fit is not None
    assert fit.r_squared == pytest.approx(1.0, abs=1e-8)
    assert fit.unreliable_reason == "half_life_exceeds_physical"
    assert fit.cumulated_activity_bq_s is None


def test_unreliable_fit_suppresses_percent_differences(tmp_path: Path) -> None:
    """A flagged fit must not leak into the pct_diff_* comparisons.

    These fed downstream plots values like +43680393570.7%.
    """
    folder = tmp_path / "case"
    folder.mkdir()
    rng = np.random.default_rng(0)
    recon = rng.random(_SHAPE).astype(np.float32)
    for h in _HOURS:
        decay = float(np.exp(-np.log(2) * h / _T_EFF_HOURS))
        np.savez_compressed(
            folder / f"patient_{h:g}h.npz",
            recon_act_conc=(recon * decay).astype(np.float32),
            # Prediction is constant in time: physically impossible for 177Lu.
            inference=recon,
            lesion_maps=_lesion_map(),
            segmentation=_segmentation(),
        )

    roi = compute_dosimetry(folder)["rois"]["lesion_1"]

    assert roi["fit_unreliable_input"] is False
    assert roi["cumulated_activity_input"] is not None
    assert roi["fit_unreliable_prediction"] is True
    assert roi["cumulated_activity_prediction"] is None
    assert roi["pct_diff_prediction_vs_input"] is None
    # The hybrid integral does not extrapolate the broken decay constant, so it
    # survives where the analytic one is suppressed — the ROI still carries a
    # comparison instead of a row of nulls.
    assert roi["cumulated_activity_hybrid_prediction"] is not None
    assert roi["hybrid_tail_source_prediction"] == "physical"
    assert roi["pct_diff_prediction_vs_input_hybrid"] is not None


# ---------------------------------------------------------------------------
# Hybrid cumulated activity
# ---------------------------------------------------------------------------


def test_hybrid_matches_the_analytic_integral_on_a_clean_curve() -> None:
    """On data the mono-exponential describes, both integrals must agree.

    Not exactly: the trapezoid over-estimates a convex decay between samples,
    and the 0->t1 plateau is flat where the true curve still falls.
    """
    a0, t_eff_h = 1.0e4, 60.0
    hours = [4.0, 12.0, 24.0, 48.0, 96.0]
    acts = [a0 * np.exp(-np.log(2) * h / t_eff_h) for h in hours]

    fit = fit_tac(hours, acts)
    hybrid = hybrid_auc(hours, acts, fit)

    assert fit is not None
    assert hybrid is not None
    assert hybrid.tail_source == "fitted"
    assert hybrid.tail_half_life_hours == pytest.approx(t_eff_h, rel=1e-4)
    assert hybrid.cumulated_activity_bq_s == pytest.approx(
        fit.cumulated_activity_bq_s, rel=0.05
    )


def test_hybrid_stays_finite_on_a_flat_curve() -> None:
    """The case the analytic integral cannot answer at all."""
    hours = [24.0, 48.0, 72.0, 168.0]
    acts = [957.1, 850.0, 877.8, 779.9]  # a real marrow prediction curve

    fit = fit_tac(hours, acts)
    hybrid = hybrid_auc(hours, acts, fit)

    assert fit is not None
    assert fit.cumulated_activity_bq_s is None
    assert hybrid is not None
    assert np.isfinite(hybrid.cumulated_activity_bq_s)
    # Tail falls back to the physical half-life: the slowest a real curve can
    # decay, so the tail is an upper bound rather than an extrapolated blow-up.
    assert hybrid.tail_source == "physical"
    assert hybrid.tail_half_life_hours == LU177_HALFLIFE_HOURS

    # Sanity: plateau + trapezoid + tail, computed by hand.
    expected_h = (
        957.1 * 24.0
        + np.trapezoid(acts, hours)
        + 779.9 * LU177_HALFLIFE_HOURS / np.log(2)
    )
    assert hybrid.cumulated_activity_bq_s == pytest.approx(expected_h * 3600.0)


def test_hybrid_clips_negative_activities() -> None:
    """A negative reconstruction voxel sum must not subtract cumulated activity."""
    hours = [24.0, 48.0, 72.0]
    hybrid = hybrid_auc(hours, [100.0, -50.0, 25.0])

    assert hybrid is not None
    assert hybrid.cumulated_activity_bq_s > 0
    assert hybrid.cumulated_activity_bq_s == pytest.approx(
        (
            100.0 * 24.0
            + np.trapezoid([100.0, 0.0, 25.0], hours)
            + 25.0 * LU177_HALFLIFE_HOURS / np.log(2)
        )
        * 3600.0
    )


def test_kidney_roi_gets_a_time_activity_fit(tmp_path: Path) -> None:
    """Kidney ROIs run through the same fit/hybrid AUC pipeline as any other."""
    folder = _write_timepoints(tmp_path, with_kidneys=True)
    result = compute_dosimetry(folder)

    for name in ("kidney_left", "kidney_right"):
        roi = result["rois"][name]
        assert roi["cumulated_activity_input"] is not None
        assert roi["cumulated_activity_hybrid_input"] > 0
        assert roi["pct_diff_prediction_vs_true"] is not None


def test_hybrid_is_present_for_every_source(tmp_path: Path) -> None:
    roi = compute_dosimetry(_write_timepoints(tmp_path))["rois"]["red_bone_marrow"]

    for source in ("input", "prediction", "true"):
        assert roi[f"cumulated_activity_hybrid_{source}"] > 0
        assert roi[f"hybrid_tail_source_{source}"] in {"fitted", "physical"}
    assert roi["pct_diff_prediction_vs_true_hybrid"] is not None


def test_stale_prediction_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Predictions written before the preprocessing fix carry no version stamp."""
    compute_dosimetry(_write_timepoints(tmp_path))

    out = capsys.readouterr().out
    assert "preprocessing version 1" in out
    assert "regenerate" in out


def test_current_prediction_is_not_reported_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from spectro_nn.application.inference import (
        INFERENCE_PREPROCESSING_VERSION,
        PREPROCESSING_VERSION_KEY,
    )

    folder = _write_timepoints(tmp_path)
    for npz in folder.glob("*.npz"):
        with np.load(npz) as loaded:
            payload = {name: loaded[name] for name in loaded.files}
        payload[PREPROCESSING_VERSION_KEY] = np.array(
            INFERENCE_PREPROCESSING_VERSION, dtype=np.int32
        )
        np.savez_compressed(npz, **payload)

    compute_dosimetry(folder)

    assert "preprocessing version" not in capsys.readouterr().out


@pytest.mark.parametrize("edge", [3, 5])
def test_solidity_of_a_convex_cube_is_one(edge: int) -> None:
    """Solidity is volume / convex-hull volume, so it cannot exceed 1.

    Regression: the hull was taken over voxel *centres* while the volume counted
    whole voxels, so a solid 3x3x3 cube scored 27/8 = 3.375.
    """
    mask = np.zeros((edge + 4,) * 3, dtype=bool)
    mask[2 : 2 + edge, 2 : 2 + edge, 2 : 2 + edge] = True

    metrics = compute_shape_metrics(mask, spacing=(1.0, 1.0, 1.0))

    assert metrics["solidity"] == pytest.approx(1.0)


def test_shape_metrics_use_physical_spacing() -> None:
    """A slab that is isotropic in mm must not read as elongated.

    Exercises an anisotropic ``spacing`` explicitly (the current spectro grid
    is isotropic — see ``VOXEL_SPACING_MM`` — but ``compute_shape_metrics``
    must still handle a non-cubic grid correctly): measuring in voxel-index
    units instead of physical mm distorts elongation, sphericity and the
    surface-to-volume ratio.
    """
    # 8 voxels along the 2 mm axis == 4 voxels along the 4 mm axes: a cube in mm.
    mask = np.zeros((12, 8, 8), dtype=bool)
    mask[2:10, 2:6, 2:6] = True

    anisotropic = compute_shape_metrics(mask, spacing=(2.0, 4.0, 4.0))
    index_space = compute_shape_metrics(mask, spacing=(1.0, 1.0, 1.0))

    # Not exactly 0: PCA runs over discrete voxel centres, and 8 points at 2 mm
    # have slightly more spread than 4 points at 4 mm over the same extent.
    assert anisotropic["elongation"] < 0.05
    assert index_space["elongation"] > 0.4


def test_two_timepoints_are_rejected(tmp_path: Path) -> None:
    folder = _write_timepoints(tmp_path, hours=(4.0, 24.0))
    with pytest.raises(ValueError, match="at least 3 timepoints"):
        compute_dosimetry(folder)


def test_activity_is_scaled_to_bq(tmp_path: Path) -> None:
    """NPZ arrays are Bq/mL, so the per-timepoint value carries a voxel volume."""
    folder = tmp_path / "ones"
    folder.mkdir()
    for h in _HOURS:
        np.savez_compressed(
            folder / f"patient_{h:g}h.npz",
            recon_act_conc=np.ones(_SHAPE, dtype=np.float32),
            lesion_maps=_lesion_map(),
            segmentation=_segmentation(),
        )
    result = compute_dosimetry(folder)

    lesion = result["rois"]["lesion_1"]
    n_vox = lesion["n_voxels"]
    assert lesion["timepoints"][0]["input"] == pytest.approx(n_vox * VOXEL_VOLUME_ML)


# ---------------------------------------------------------------------------
# Absorbed dose (opt-in)
# ---------------------------------------------------------------------------


def test_dose_is_absent_by_default(tmp_path: Path) -> None:
    result = compute_dosimetry(_write_timepoints(tmp_path))
    assert result["dose_enabled"] is False
    assert "s_value_ref_mgy_mbq_s" not in result
    roi = result["rois"]["lesion_1"]
    assert "dose_gy_input" not in roi
    assert "mass_g" not in roi
    assert roi["cumulated_activity_input"] is not None


def test_dose_flag_adds_gray_columns(tmp_path: Path) -> None:
    result = compute_dosimetry(_write_timepoints(tmp_path), with_dose=True)
    assert result["dose_enabled"] is True
    assert result["s_value_ref_mgy_mbq_s"] == pytest.approx(1.15e-5)

    roi = result["rois"]["lesion_1"]
    expected = roi["cumulated_activity_input"] * roi["s_value_gy_per_bq_s"]
    assert roi["dose_gy_input"] == pytest.approx(expected)

    expected_hybrid = (
        roi["cumulated_activity_hybrid_input"] * roi["s_value_gy_per_bq_s"]
    )
    assert roi["dose_gy_hybrid_input"] == pytest.approx(expected_hybrid)


def test_s_value_scales_inversely_with_mass() -> None:
    assert s_value_gy_per_bq_s(100.0) == pytest.approx(2 * s_value_gy_per_bq_s(200.0))
    assert s_value_gy_per_bq_s(0.0) is None


class TestBaselineKeyResolution:
    """The "uncorrected" baseline must be the volume the network was given.

    ``spectro infer`` copies every source array through, so an archive can hold
    both the real reconstruction and the noiseless one. Scoring against the
    noiseless volume silently collapses (or reverses) the measured dose
    improvement, and nothing in the result JSON distinguished the two runs.
    """

    @staticmethod
    def _archive(tmp_path: Path, **extra: np.ndarray) -> Path:
        path = tmp_path / "t000.npz"
        arrays = {
            "recon_act_conc": np.full(_SHAPE, 1.40, dtype=np.float32),
            "smi_map": np.ones(_SHAPE, dtype=np.float32),
            "segmentation": _segmentation(),
            **extra,
        }
        np.savez(path, **arrays)
        return path

    def test_real_reconstruction_wins_over_the_noiseless_one(
        self, tmp_path: Path
    ) -> None:
        path = self._archive(
            tmp_path,
            recon_noiseless_act_conc=np.full(_SHAPE, 1.02, dtype=np.float32),
        )

        data = load_npz(path, true_source="smi_map", require_lesion_map=False)

        # 1.40, the configured model input — not 1.02, which the network
        # never saw.
        assert float(np.asarray(data["input"]).mean()) == pytest.approx(1.40, abs=1e-5)
        assert resolve_input_key(data) == "recon_act_conc"

    def test_noiseless_is_still_a_fallback_when_nothing_else_is_present(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "t000.npz"
        np.savez(
            path,
            recon_noiseless_act_conc=np.full(_SHAPE, 1.02, dtype=np.float32),
            smi_map=np.ones(_SHAPE, dtype=np.float32),
            segmentation=_segmentation(),
        )

        data = load_npz(path, true_source="smi_map", require_lesion_map=False)

        assert resolve_input_key(data) == "recon_noiseless_act_conc"
