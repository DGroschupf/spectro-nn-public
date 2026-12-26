"""Staging patient timepoint NPZs into the dosimetry folder layout."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
import streamlit as st
import yaml

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import patient_export_service as export


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "mac"
    base.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    cat.registry.clear()
    st.cache_data.clear()
    return base


def _seed(
    base: Path,
    patient: str,
    label: str,
    hours: float,
    *,
    alias: str | None = None,
    create_file: bool = True,
) -> None:
    """Register one timepoint dataset, optionally without the file on disk."""
    rel = f"artifacts/{patient}_{label}/data.npz"
    if create_file:
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x00")
    catalog = Catalog(connect(default_db_path(base)), machine="mac")
    catalog.register_npz(
        alias=alias or f"{patient}_{label}",
        path_relative=rel,
        workstation="mac",
        patient_key=patient,
        pseudonym=f"{patient}_{label}",
        timepoint_label=label,
        hours_post_injection=hours,
        real_data=True,
    )


def _seed_series(base: Path, patient: str, labels: dict[str, float]) -> None:
    for label, hours in labels.items():
        _seed(base, patient, label, hours)


_FULL_SERIES = {"t24": 24.0, "t48": 48.0, "t72": 72.0, "t168": 168.0}


# -- discovery -----------------------------------------------------------------


def test_patients_lists_only_registered_ones(env: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    _seed(env, "patient008", "t24", 24.0)
    assert export.patients("mac") == ["patient007", "patient008"]


def test_available_timepoints_are_ordered_by_hours(env: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    assert export.available_timepoints("mac", ["patient007"]) == [
        "t24",
        "t48",
        "t72",
        "t168",
    ]


# -- planning ------------------------------------------------------------------


def test_plan_resolves_every_requested_timepoint(env: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    [plan] = export.plan("mac", ["patient007"], ["t24", "t48", "t72", "t168"])

    assert plan.usable
    assert plan.warnings == []
    assert [i.target_name for i in plan.items] == [
        "patient007_24h.npz",
        "patient007_48h.npz",
        "patient007_72h.npz",
        "patient007_168h.npz",
    ]


def test_plan_reports_missing_timepoints_instead_of_dropping_the_patient(
    env: Path,
) -> None:
    _seed_series(env, "patient007", {"t24": 24.0, "t72": 72.0})
    [plan] = export.plan("mac", ["patient007"], ["t24", "t48", "t72", "t168"])

    assert plan.missing == ["t48", "t168"]
    assert not plan.usable
    assert any("t48" in w for w in plan.warnings)
    assert any("dosimetry needs 3" in w for w in plan.warnings)


def test_plan_flags_two_candidates_for_one_timepoint(env: Path) -> None:
    """Two recon configs for one timepoint: newest wins, but say so."""
    _seed(env, "patient007", "t24", 24.0)
    rel = "artifacts/patient007_t24_rerun/data.npz"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_bytes(b"\x00")
    Catalog(connect(default_db_path(env)), machine="mac").register_npz(
        alias="patient007_t24_rerun",
        path_relative=rel,
        workstation="mac",
        patient_key="patient007",
        timepoint_label="t24",
        hours_post_injection=24.0,
    )

    [plan] = export.plan("mac", ["patient007"], ["t24"])

    assert plan.ambiguous["t24"] == [
        "patient007_t24_rerun",
        "patient007_t24",
    ]
    assert plan.items[0].alias == "patient007_t24_rerun"
    assert any("2 candidates" in w for w in plan.warnings)


def test_plan_derives_hours_from_the_label_when_the_column_is_null(
    env: Path,
) -> None:
    rel = "artifacts/patient007_t48/data.npz"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_bytes(b"\x00")
    Catalog(connect(default_db_path(env)), machine="mac").register_npz(
        alias="p7_t48",
        path_relative=rel,
        workstation="mac",
        patient_key="patient007",
        timepoint_label="t48",
    )
    [plan] = export.plan("mac", ["patient007"], ["t48"])
    assert plan.items[0].target_name == "patient007_48h.npz"


def test_fractional_hours_keep_the_decimal_the_cli_parses(env: Path) -> None:
    _seed(env, "patient007", "t48", 48.5)
    [plan] = export.plan("mac", ["patient007"], ["t48"])
    assert plan.items[0].target_name == "patient007_48.5h.npz"


def test_plan_covers_multiple_patients_in_order(env: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    _seed_series(env, "patient008", _FULL_SERIES)
    plans = export.plan("mac", ["patient008", "patient007"], ["t24", "t48", "t72"])
    assert [p.patient for p in plans] == ["patient008", "patient007"]
    assert all(p.usable for p in plans)


# -- manual dataset picker ------------------------------------------------------


def test_manual_plan_builds_items_from_selected_catalog_rows(env: Path) -> None:
    _seed(env, "patient007", "t24", 24.0)
    _seed(env, "patient008", "t48", 48.0)
    df = cat.npz_df("mac")
    records = df.to_dict("records")

    plan = export.manual_plan("mac", "customA", records)

    assert plan.usable is False  # only 2 timepoints, dosimetry needs 3
    assert sorted(i.target_name for i in plan.items) == [
        "customA_24h.npz",
        "customA_48h.npz",
    ]
    assert plan.skipped == []


def test_manual_plan_skips_rows_with_no_resolvable_timepoint(env: Path) -> None:
    """A pandas-derived row with a missing numeric column carries NaN, not None —
    that must still be treated as "no hours" rather than poisoning the plan."""
    _seed(env, "patient007", "t24", 24.0)
    rel = "artifacts/patient007_notime/data.npz"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_bytes(b"\x00")
    Catalog(connect(default_db_path(env)), machine="mac").register_npz(
        alias="patient007_notime", path_relative=rel, workstation="mac"
    )

    df = cat.npz_df("mac")
    records = df.to_dict("records")
    plan = export.manual_plan("mac", "customB", records)

    assert [i.alias for i in plan.items] == ["patient007_t24"]
    assert plan.skipped == ["patient007_notime"]
    assert any("skipped 1 dataset" in w for w in plan.warnings)


def test_manual_plan_uses_hand_typed_hours_for_rows_without_provenance(
    env: Path,
) -> None:
    """The manual picker's whole point: stage rows the catalog knows no
    timepoint for, by typing the delay in the UI."""
    rel = "artifacts/nolabel/data.npz"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_bytes(b"\x00")
    Catalog(connect(default_db_path(env)), machine="mac").register_npz(
        alias="nolabel", path_relative=rel, workstation="mac"
    )
    records = cat.npz_df("mac").to_dict("records")

    plan = export.manual_plan("mac", "customC", records, hours_by_alias={"nolabel": 24})

    assert [i.target_name for i in plan.items] == ["customC_24h.npz"]
    assert plan.skipped == []


def test_manual_hours_override_wins_over_the_catalog_label(env: Path) -> None:
    _seed(env, "patient007", "t24", 24.0)
    records = cat.npz_df("mac").to_dict("records")

    plan = export.manual_plan(
        "mac", "customD", records, hours_by_alias={"patient007_t24": 48.0}
    )

    assert [i.target_name for i in plan.items] == ["customD_48h.npz"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("24", 24.0),
        ("t24", 24.0),
        ("48.5h", 48.5),
        (" T168 ", 168.0),
        ("", None),
        ("late", None),
        ("t", None),
    ],
)
def test_parse_hours_accepts_the_spellings_a_user_types(
    text: str, expected: float | None
) -> None:
    assert export.parse_hours(text) == expected


def test_suggest_timepoint_falls_back_to_the_alias_suffix() -> None:
    """Export aliases encode the acquisition as a trailing '-tNN'; the digits
    inside a pseudonym must not be mistaken for one."""
    long_alias = "all-tp-patient-007-zpvctarget-t168"
    assert export.suggest_timepoint({"alias": long_alias}) == "t168"
    assert export.suggest_timepoint({"alias": "patient007_notime"}) == ""


def test_suggest_timepoint_prefers_the_catalog_columns() -> None:
    record = {"alias": "x-t24", "timepoint_label": "t72"}
    assert export.suggest_timepoint(record) == "t72"


def test_item_from_record_resolves_hours_from_label_when_column_is_nan(
    env: Path,
) -> None:
    rel = "artifacts/patient007_t48/data.npz"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).write_bytes(b"\x00")
    Catalog(connect(default_db_path(env)), machine="mac").register_npz(
        alias="p7_t48",
        path_relative=rel,
        workstation="mac",
        patient_key="patient007",
        timepoint_label="t48",
    )
    df = cat.npz_df("mac")
    [record] = df.to_dict("records")

    item = export.item_from_record("mac", "patient007", record)

    assert item is not None
    assert item.target_name == "patient007_48h.npz"


# -- staging -------------------------------------------------------------------


def test_stage_writes_the_dosimetry_folder_layout(env: Path, tmp_path: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    [plan] = export.plan("mac", ["patient007"], list(_FULL_SERIES))
    root = tmp_path / "data_inference"

    staged = export.stage(plan, root, link=False)

    assert [p.name for p in staged] == [
        "patient007_24h.npz",
        "patient007_48h.npz",
        "patient007_72h.npz",
        "patient007_168h.npz",
    ]
    assert all(p.parent == root / "patient007" / "input" for p in staged)
    assert export.staged_inputs(root, "patient007") == sorted(staged)


def test_stage_can_symlink_instead_of_copying(env: Path, tmp_path: Path) -> None:
    _seed_series(env, "patient007", _FULL_SERIES)
    [plan] = export.plan("mac", ["patient007"], list(_FULL_SERIES))
    staged = export.stage(plan, tmp_path / "root", link=True)
    assert staged[0].is_symlink()
    assert staged[0].resolve() == plan.items[0].source.resolve()


def test_restaging_clears_a_stale_timepoint(env: Path, tmp_path: Path) -> None:
    """A leftover file would silently join the curve fit — the CLI reads all."""
    _seed_series(env, "patient007", _FULL_SERIES)
    root = tmp_path / "root"
    export.stage(
        export.plan("mac", ["patient007"], list(_FULL_SERIES))[0], root, link=False
    )

    [narrower] = export.plan("mac", ["patient007"], ["t24", "t48", "t72"])
    export.stage(narrower, root, link=False)

    assert [p.name for p in export.staged_inputs(root, "patient007")] == [
        "patient007_24h.npz",
        "patient007_48h.npz",
        "patient007_72h.npz",
    ]


def test_stage_raises_when_the_source_is_not_mounted(env: Path, tmp_path: Path) -> None:
    _seed(env, "patient007", "t24", 24.0, create_file=False)
    [plan] = export.plan("mac", ["patient007"], ["t24"])
    with pytest.raises(export.ExportError, match="does not exist"):
        export.stage(plan, tmp_path / "root", link=False)


# -- paths ---------------------------------------------------------------------


def test_folder_helpers_agree_on_the_layout(tmp_path: Path) -> None:
    root = tmp_path / "data_inference"
    run = root / "patient007" / "runs" / "2026-08-18T14-32-07"
    assert export.input_dir(root, "patient007") == root / "patient007" / "input"
    assert export.run_dir(root, "patient007", "2026-08-18T14-32-07") == run
    assert export.pred_dir(root, "patient007", "2026-08-18T14-32-07") == run / "pred"
    assert (
        export.dosimetry_json(root, "patient007", "2026-08-18T14-32-07")
        == run / "dosimetry.json"
    )
    assert (
        export.models_json(root, "patient007", "2026-08-18T14-32-07")
        == run / "pred" / "models.json"
    )


# -- runs ----------------------------------------------------------------------


def test_new_run_id_is_a_sortable_path_safe_timestamp() -> None:
    run_id = export.new_run_id(datetime(2026, 8, 18, 14, 32, 7))
    assert run_id == "2026-08-18T14-32-07"
    assert not set(run_id) & set("/\\:")


def test_runs_lists_newest_first(tmp_path: Path) -> None:
    root = tmp_path / "root"
    for run_id in ("2026-08-18T09-00-00", "2026-08-18T14-32-07"):
        export.pred_dir(root, "patient007", run_id).mkdir(parents=True)
    (root / "patient007" / "runs" / "stray.txt").write_text("x", encoding="utf-8")

    assert export.runs(root, "patient007") == [
        "2026-08-18T14-32-07",
        "2026-08-18T09-00-00",
    ]
    assert export.runs(root, "unknown") == []


def test_a_second_run_does_not_overwrite_the_first(tmp_path: Path) -> None:
    """The point of the run folder: two models, two results side by side."""
    root = tmp_path / "root"
    first, second = "2026-08-18T09-00-00", "2026-08-18T14-32-07"
    for run_id in (first, second):
        path = export.dosimetry_json(root, "patient007", run_id)
        path.parent.mkdir(parents=True)
        path.write_text(run_id, encoding="utf-8")

    assert export.dosimetry_json(root, "patient007", first).read_text() == first
    assert export.dosimetry_json(root, "patient007", second).read_text() == second


def test_model_manifest_records_the_model_per_timepoint(tmp_path: Path) -> None:
    root = tmp_path / "root"
    inputs = root / "patient007" / "input"
    assignments = [
        (inputs / "patient007_48h.npz", "model-b"),
        (inputs / "patient007_24h.npz", "model-a"),
        (inputs / "patient007_168h.npz", "model-a"),
    ]
    manifest = export.model_manifest(
        run_id="2026-08-18T14-32-07",
        patient="patient007",
        workstation="mac",
        assignments=assignments,
        default_model="model-a",
        device="cuda",
    )

    # Sorted by acquisition time, not by the selection order.
    assert [tp["hours"] for tp in manifest["timepoints"]] == [24.0, 48.0, 168.0]
    assert [tp["model"] for tp in manifest["timepoints"]] == [
        "model-a",
        "model-b",
        "model-a",
    ]
    assert manifest["timepoints"][0]["prediction"] == "patient007_24h_pred.npz"
    assert manifest["models"] == ["model-a", "model-b"]
    assert manifest["default_model"] == "model-a"
    assert manifest["device"] == "cuda"

    path = export.write_model_manifest(root, manifest)
    assert path == export.models_json(root, "patient007", "2026-08-18T14-32-07")
    assert json.loads(path.read_text(encoding="utf-8")) == manifest


def test_annotate_dosimetry_json_adds_the_model_used_per_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    manifest = export.model_manifest(
        run_id="run1",
        patient="patient007",
        workstation="mac",
        assignments=[
            (Path("patient007_24h.npz"), "model-a"),
            (Path("patient007_48h.npz"), "model-b"),
        ],
    )
    json_path = export.dosimetry_json(root, "patient007", "run1")
    json_path.parent.mkdir(parents=True)
    json_path.write_text(
        json.dumps(
            {
                "timepoint_files": [
                    {"hours": 24.0, "filename": "patient007_24h_pred.npz"},
                    {"hours": 48.0, "filename": "patient007_48h_pred.npz"},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert export.annotate_dosimetry_json(json_path, manifest) is True

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["run"] == manifest
    assert [f["model"] for f in payload["timepoint_files"]] == ["model-a", "model-b"]


def test_annotate_dosimetry_json_reports_an_unreadable_result(tmp_path: Path) -> None:
    manifest = export.model_manifest(
        run_id="run1", patient="p", workstation="mac", assignments=[]
    )
    assert export.annotate_dosimetry_json(tmp_path / "missing.json", manifest) is False


def test_writable_checks_the_nearest_existing_ancestor(tmp_path: Path) -> None:
    assert export.writable(tmp_path / "does" / "not" / "exist" / "yet")
    assert not export.writable(Path("/proc/nonexistent-spectro-root"))
