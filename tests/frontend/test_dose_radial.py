"""Radial profiles read straight from a timepoint NPZ, for the Dosimetry page."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spectro_ui.services import dose_radial

SPACING_MM = 4.0


def _sphere(
    shape: tuple[int, int, int],
    center: tuple[int, int, int],
    radius_mm: float,
) -> np.ndarray:
    idx = np.indices(shape).astype(np.float64)
    dist = np.sqrt(
        sum(((i - c) * SPACING_MM) ** 2 for i, c in zip(idx, center, strict=True))
    )
    return dist <= radius_mm


def _write_npz(path: Path, *, with_prediction: bool = True, scale: float = 1.0) -> None:
    """A 31^3 phantom: one hot lesion, one kidney, a spilled input, a sharp truth."""
    shape = (31, 31, 31)
    lesion = _sphere(shape, (15, 15, 15), 12.0)
    kidney = _sphere(shape, (6, 6, 6), 8.0)

    lesion_map = np.zeros(shape, dtype=np.int16)
    lesion_map[kidney] = 1
    lesion_map[lesion] = 3

    true = scale * (np.where(lesion, 100.0, 0.0) + np.where(kidney, 40.0, 0.0))
    # "Input" leaks a ring of activity one shell out and loses it from the core.
    ring = _sphere(shape, (15, 15, 15), 20.0) & ~lesion
    inp = scale * (np.where(lesion, 70.0, 0.0) + np.where(ring, 15.0, 0.0))
    arrays = {
        "recon_act_conc": inp.astype(np.float32),
        "true_act_conc": true.astype(np.float32),
        "lesion_map": lesion_map,
    }
    if with_prediction:
        arrays["inference"] = (0.5 * (inp + true)).astype(np.float32)
    np.savez(path, **arrays)


@pytest.fixture
def npz(tmp_path: Path) -> Path:
    path = tmp_path / "phantom_24h.npz"
    _write_npz(path)
    return path


def test_profilable_rois_keeps_lesions_and_kidneys_only() -> None:
    payload = {
        "rois": {
            "lesion_1": {},
            "lesion_1_margin3": {},
            "kidney_left": {},
            "kidneys": {},
            "vertebrae_L3_marrow": {},
            "red_bone_marrow": {},
            "clean_vertebrae_l4": {},
        }
    }
    assert dose_radial.profilable_rois(payload, "_margin3") == [
        "lesion_1",
        "kidney_left",
        "kidneys",
    ]


def test_profile_frame_has_one_row_per_shell_and_source(npz: Path) -> None:
    frame, meta, error = dose_radial.profile_frame(
        npz, "lesion_1", voxel_size_mm=SPACING_MM
    )
    assert error is None
    assert set(meta["sources"]) == {"input", "prediction", "true"}
    n_shells = frame["radius_pct"].nunique()
    assert len(frame) == n_shells * 3
    assert frame["radius_pct"].max() == pytest.approx(
        dose_radial.DEFAULT_MAX_PCT - dose_radial.DEFAULT_BIN_WIDTH_PCT / 2
    )


def test_truth_is_confined_to_the_lesion_but_the_input_spills_out(npz: Path) -> None:
    frame, _, error = dose_radial.profile_frame(
        npz, "lesion_1", voxel_size_mm=SPACING_MM
    )
    assert error is None
    outside = frame[frame["bin_lo_pct"] >= dose_radial.SURFACE_PCT]
    by_source = outside.groupby("source")["activity_bq"].sum()
    assert by_source["true"] == pytest.approx(0.0)
    assert by_source["input"] > 0.0


def test_enclosed_activity_at_the_surface_is_the_roi_activity(npz: Path) -> None:
    """Ties the cumulative curve back to the number the TAC fit uses."""
    frame, _, _ = dose_radial.profile_frame(npz, "lesion_1", voxel_size_mm=SPACING_MM)
    with np.load(npz) as data:
        lesion = data["lesion_map"] >= 3
        roi_bq = data["true_act_conc"][lesion].sum() * SPACING_MM**3 / 1000.0
    at_surface = frame[
        (frame["source"] == "true") & (frame["bin_hi_pct"] == dose_radial.SURFACE_PCT)
    ]["cumulative_bq"].iloc[0]
    assert at_surface == pytest.approx(roi_bq, rel=1e-5)


def test_kidney_roi_is_profilable_too(npz: Path) -> None:
    _, meta, error = dose_radial.profile_frame(
        npz, "kidney_left", voxel_size_mm=SPACING_MM
    )
    assert error is None
    assert meta["roi_n_voxels"] > 0


def test_missing_roi_is_reported_not_raised(npz: Path) -> None:
    frame, meta, error = dose_radial.profile_frame(
        npz, "lesion_99", voxel_size_mm=SPACING_MM
    )
    assert frame.empty
    assert meta == {}
    assert error is not None
    assert "lesion_99" in error


def test_band_summary_totals_only_the_selected_shells(npz: Path) -> None:
    frame, _, _ = dose_radial.profile_frame(npz, "lesion_1", voxel_size_mm=SPACING_MM)
    summary = dose_radial.band_summary(frame, 100.0, 130.0)
    assert list(summary["source"]) == ["input", "prediction", "true"]
    band = frame[(frame["radius_pct"] >= 100.0) & (frame["radius_pct"] <= 130.0)]
    expected = band[band["source"] == "input"]["activity_bq"].sum()
    assert summary.loc[summary["source"] == "input", "activity_bq"].iloc[
        0
    ] == pytest.approx(expected)


def test_band_summary_scores_against_true_when_it_is_present(npz: Path) -> None:
    frame, _, _ = dose_radial.profile_frame(npz, "lesion_1", voxel_size_mm=SPACING_MM)
    summary = dose_radial.band_summary(frame, 0.0, 100.0)
    assert "pct_vs_true" in summary.columns
    assert summary.loc[summary["source"] == "true", "pct_vs_true"].iloc[0] == 0.0
    # The input lost activity out of the lesion core, so it under-reads.
    assert summary.loc[summary["source"] == "input", "pct_vs_true"].iloc[0] < 0.0


def test_band_summary_of_an_empty_band_is_empty(npz: Path) -> None:
    frame, _, _ = dose_radial.profile_frame(npz, "lesion_1", voxel_size_mm=SPACING_MM)
    # No 10 %-wide shell has its centre between these two.
    assert dose_radial.band_summary(frame, 191.0, 194.0).empty


def test_neighbouring_lesion_is_kept_out_of_the_outer_shells(tmp_path: Path) -> None:
    shape = (31, 31, 31)
    lesion = _sphere(shape, (15, 15, 15), 10.0)
    # Centred 16 mm out with a 5 mm radius: it starts ~1 mm past the lesion
    # surface, i.e. around 110 % — squarely inside the profiled range.
    neighbour = _sphere(shape, (15, 15, 19), 5.0) & ~lesion
    lesion_map = np.zeros(shape, dtype=np.int16)
    lesion_map[lesion] = 3
    lesion_map[neighbour] = 4
    conc = np.where(neighbour, 900.0, 0.0).astype(np.float32)
    path = tmp_path / "neighbours_24h.npz"
    np.savez(
        path,
        recon_act_conc=conc,
        true_act_conc=conc,
        lesion_map=lesion_map,
    )

    kept, _, _ = dose_radial.profile_frame(
        path, "lesion_1", voxel_size_mm=SPACING_MM, exclude_other_lesions=False
    )
    dropped, meta, _ = dose_radial.profile_frame(
        path, "lesion_1", voxel_size_mm=SPACING_MM, exclude_other_lesions=True
    )
    assert meta["excluded_n_voxels"] > 0
    assert kept["activity_bq"].sum() > 0.0
    assert dropped["activity_bq"].sum() == pytest.approx(0.0)


def test_radial_tab_renders_on_the_dosimetry_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tab body itself — the page smoke test only ever reaches its NPZ-less
    empty state."""
    import streamlit as st
    import yaml
    from streamlit.testing.v1 import AppTest

    from spectro_nn.application.dosimetry import compute_dosimetry
    from spectro_ui.components.dose_picker import SELECTED_KEY

    folder = tmp_path / "mac" / "outputs" / "pat01" / "runs" / "run_1"
    folder.mkdir(parents=True)
    for hours, decay in ((24.0, 1.0), (48.0, 0.6), (168.0, 0.1)):
        _write_npz(folder / f"pat01_{hours:g}h.npz", scale=decay)
    result = folder / "dosimetry.json"
    result.write_text(
        json.dumps(compute_dosimetry(folder, voxel_size_mm=SPACING_MM)),
        encoding="utf-8",
    )

    config = tmp_path / "workstations.yaml"
    config.write_text(
        yaml.safe_dump({"workstations": {"mac": str(tmp_path / "mac")}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(config))
    monkeypatch.setenv("SPECTRO_NN_OUTPUTS", str(tmp_path / "mac" / "outputs"))
    monkeypatch.setenv("SPECTRO_NN_PREFS", str(tmp_path / "prefs.json"))
    st.cache_data.clear()

    page = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "spectro_ui"
        / "pages"
        / "dosimetry.py"
    )
    app = AppTest.from_file(str(page), default_timeout=120)
    app.session_state[SELECTED_KEY] = str(result)
    app.run()

    assert not app.exception
    rendered = " ".join(c.value for c in app.caption)
    # Proves the tab reached its NPZ-backed body, not the "cannot locate the
    # timepoint NPZs" empty state the page smoke test stops at.
    assert "unsampled band" in rendered
    assert "R_eq" in rendered
