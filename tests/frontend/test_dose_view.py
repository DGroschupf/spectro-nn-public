"""Reshaping a dosimetry JSON into the tables the Dosimetry page charts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spectro_ui.services import dose_view


def _payload(**overrides: object) -> dict:
    payload: dict = {
        "lesion_margin_iters": 3,
        "timepoints_hours": [24.0, 48.0],
        "has_prediction": True,
        "has_true": True,
        "dose_enabled": False,
        "rois": {
            "lesion_1": {
                "n_voxels": 10,
                "volume_ml": 0.6,
                "a0_bq_input": 100.0,
                "a0_bq_prediction": 120.0,
                "a0_bq_true": 130.0,
                "eff_half_life_hours_input": 40.0,
                "r_squared_input": 0.99,
                "cumulated_activity_input": 1000.0,
                "cumulated_activity_prediction": 1200.0,
                "cumulated_activity_true": 1300.0,
                "cumulated_activity_hybrid_input": 900.0,
                "pct_diff_prediction_vs_input": 20.0,
                "pct_diff_input_vs_true": -23.0,
                "pct_diff_prediction_vs_true": -7.7,
                "timepoints": [
                    {
                        "timepoint_hours": 24.0,
                        "input": 100.0,
                        "prediction": 120.0,
                        "true": 130.0,
                    },
                    {
                        "timepoint_hours": 48.0,
                        "input": 50.0,
                        "prediction": 60.0,
                        "true": 65.0,
                    },
                ],
            },
            "vertebrae_L3": {
                "n_voxels": 100,
                "cumulated_activity_input": 400.0,
                "cumulated_activity_prediction": 300.0,
                "cumulated_activity_true": 280.0,
            },
            "vertebrae_L3_margin3": {
                "n_voxels": 80,
                "cumulated_activity_input": 300.0,
                "cumulated_activity_prediction": 260.0,
                "cumulated_activity_true": 250.0,
            },
        },
    }
    payload.update(overrides)
    return payload


def test_roi_kind_separates_the_groups_the_charts_colour_by() -> None:
    suffix = "_margin3"
    assert dose_view.roi_kind("lesion_1", suffix) == "lesion"
    assert dose_view.roi_kind("lesion_1_margin3", suffix) == "lesion (with margin)"
    assert dose_view.roi_kind("kidneys", suffix) == "kidney"
    assert dose_view.roi_kind("vertebrae_L3", suffix) == "marrow"
    assert dose_view.roi_kind("vertebrae_L3_margin3", suffix) == "marrow (ring removed)"
    assert dose_view.roi_kind("clean_vertebrae_L1", suffix) == "clean vertebra"


def test_active_sources_follows_what_the_result_actually_has() -> None:
    assert dose_view.active_sources(_payload()) == ["input", "prediction", "true"]
    assert dose_view.active_sources(_payload(has_true=False)) == [
        "input",
        "prediction",
    ]


def test_roi_table_has_one_row_per_roi_and_source() -> None:
    df = dose_view.roi_table(_payload())

    assert len(df) == 3 * 3
    row = df[(df["roi"] == "lesion_1") & (df["source"] == "prediction")].iloc[0]
    assert row[dose_view.FITTED_AUC] == 1200.0
    assert row["kind"] == "lesion"


def test_roi_table_drops_the_dose_column_when_dose_was_not_computed() -> None:
    assert "dose_gy" not in dose_view.roi_table(_payload()).columns
    assert "dose_gy" in dose_view.roi_table(_payload(dose_enabled=True)).columns


def test_curve_table_is_long_and_optionally_run_tagged() -> None:
    plain = dose_view.curve_table(_payload())
    tagged = dose_view.curve_table(_payload(), "run A")

    assert set(plain.columns) == {"roi", "source", "timepoint_hours", "activity"}
    assert (tagged["run"] == "run A").all()
    assert len(plain) == 6  # 2 timepoints × 3 sources, lesion only


def test_performance_table_marks_rois_the_prediction_improved() -> None:
    df = dose_view.performance_table(_payload())
    row = df[df["roi"] == "lesion_1"].iloc[0]

    assert row["improved"]  # |−7.7| < |−23|
    assert row["|pred−true|_%"] == 7.7


def test_performance_table_without_truth_has_no_improved_column() -> None:
    payload = _payload(has_true=False)
    for roi in payload["rois"].values():
        roi.pop("pct_diff_input_vs_true", None)
        roi.pop("pct_diff_prediction_vs_true", None)

    df = dose_view.performance_table(payload)

    assert "improved" not in df.columns
    assert not df.empty


def test_spill_table_pairs_a_bone_with_its_ring_removed_sibling() -> None:
    df = dose_view.spill_table(_payload())
    row = df[(df["bone"] == "vertebrae_L3") & (df["source"] == "input")].iloc[0]

    assert row["ring_auc"] == 100.0
    assert row["ring_share_%"] == 25.0
    # The lesion ROI and the sibling itself are never their own rows.
    assert set(df["bone"]) == {"vertebrae_L3"}


def test_spill_table_reads_the_hybrid_integral_when_asked() -> None:
    """Hybrid mode must use the hybrid keys, not silently reuse the fitted ones."""
    payload = _payload()
    payload["rois"]["vertebrae_L3"]["cumulated_activity_hybrid_input"] = 200.0
    payload["rois"]["vertebrae_L3_margin3"]["cumulated_activity_hybrid_input"] = 150.0

    df = dose_view.spill_table(payload, hybrid=True)

    assert df["ring_auc"].tolist() == [50.0]
    assert df["source"].tolist() == ["input"]


def test_timepoint_diffs_computes_each_available_pair() -> None:
    curves = dose_view.curve_table(_payload())
    diffs = dose_view.timepoint_diffs(curves[curves["roi"] == "lesion_1"])

    assert list(diffs.columns) == [
        "timepoint_hours",
        "pred_vs_input_%",
        "pred_vs_true_%",
        "input_vs_true_%",
    ]
    assert diffs["pred_vs_input_%"].iloc[0] == 20.0


def test_fit_problems_lists_failed_and_unreliable_separately() -> None:
    df = pd.DataFrame(
        [
            {
                "roi": "a",
                "source": "input",
                "fit_failed": True,
                "fit_unreliable": True,
                "fit_unreliable_reason": "poor_fit",
            },
            {
                "roi": "b",
                "source": "true",
                "fit_failed": False,
                "fit_unreliable": True,
                "fit_unreliable_reason": "half_life_exceeds_physical",
            },
        ]
    )

    failed, unreliable = dose_view.fit_problems(df)

    assert failed == ["`a` (input)"]
    assert unreliable == ["`b` (true: half_life_exceeds_physical)"]


def test_npz_folder_prefers_the_recorded_source_folder(tmp_path: Path) -> None:
    source = tmp_path / "inputs"
    source.mkdir()
    result = tmp_path / "runs" / "r1" / "dosimetry.json"
    result.parent.mkdir(parents=True)

    assert dose_view.npz_folder({"source_folder": str(source)}, result) == source
    assert dose_view.npz_folder({}, result) is None


def test_timepoint_npzs_falls_back_to_parsing_filenames(tmp_path: Path) -> None:
    for name in ("scan_48h.npz", "scan_24h.npz", "notes.txt"):
        (tmp_path / name).write_bytes(b"")

    pairs = dose_view.timepoint_npzs({}, tmp_path)

    assert [hours for hours, _ in pairs] == [24.0, 48.0]


def test_timepoint_npzs_uses_the_mapping_when_the_files_are_there(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.npz").write_bytes(b"")
    payload = {
        "timepoint_files": [
            {"filename": "a.npz", "hours": 4.0},
            {"filename": "missing.npz", "hours": 24.0},
        ]
    }

    assert dose_view.timepoint_npzs(payload, tmp_path) == [(4.0, tmp_path / "a.npz")]
