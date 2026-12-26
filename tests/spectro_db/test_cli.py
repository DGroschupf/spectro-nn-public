"""Smoke tests for the `spectro db` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from spectro_db.cli.app import db_app
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog

runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point spectro_db at a temp 'mac' workstation base dir."""
    base = tmp_path / "mac_base"
    base.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    return base


def test_status_on_empty_db(env: Path) -> None:
    result = runner.invoke(db_app, ["status"])
    assert result.exit_code == 0
    assert "workstation : mac" in result.output
    assert "models      : 0" in result.output


def test_register_npz_and_list(env: Path) -> None:
    npz = env / "data" / "p1.npz"
    npz.parent.mkdir(parents=True)
    npz.write_bytes(b"\x00")

    res = runner.invoke(
        db_app,
        ["register-npz", "--alias", "patient1", "--path", str(npz)],
    )
    assert res.exit_code == 0, res.output
    assert "registered npz 'patient1'" in res.output

    listed = runner.invoke(db_app, ["list-npz"])
    assert "patient1" in listed.output
    assert "data/p1.npz" in listed.output


def test_list_models_empty(env: Path) -> None:
    res = runner.invoke(db_app, ["list-models"])
    assert res.exit_code == 0
    assert "(no models)" in res.output


def test_delete_model_unknown_exits_2(env: Path) -> None:
    res = runner.invoke(db_app, ["delete-model", "nope", "--yes"])
    assert res.exit_code == 2
    assert "error:" in res.output


def _seed_model(base: Path) -> None:
    cat = Catalog(connect(default_db_path(base)), machine="mac")
    cat.register_model(
        id="exp1",
        alias="exp1-l1",
        checkpoint_path_relative="outputs/exp1/best.pt",
        checkpoint_workstation="mac",
        config="model: unet",
        training_machine="mac",
        training_start_datetime="2026-06-25T10:00:00+00:00",
        metrics={"val_loss": 0.1},
    )


def test_show_model_includes_resolved_path(env: Path) -> None:
    _seed_model(env)
    res = runner.invoke(db_app, ["show-model", "exp1-l1"])
    assert res.exit_code == 0
    assert "checkpoint_abs" in res.output
    assert str(env / "outputs/exp1/best.pt") in res.output


def test_tag_and_filter(env: Path) -> None:
    _seed_model(env)
    runner.invoke(db_app, ["tag-model", "exp1", "--add", "best"])
    res = runner.invoke(db_app, ["list-models", "--tag", "best"])
    assert "exp1" in res.output


def _seed_trial_model(base: Path, model_id: str) -> None:
    cat = Catalog(connect(default_db_path(base)), machine="mac")
    cat.register_model(
        id=model_id,
        checkpoint_path_relative=f"outputs/search/{model_id}/final.pt",
        checkpoint_workstation="mac",
        config="model: unet",
        training_machine="mac",
        training_start_datetime="2026-08-16T10:00:00+00:00",
    )


def test_purge_trial_models_dry_run_then_delete(env: Path) -> None:
    """Legacy per-trial rows are listed, then removed; real models survive."""
    _seed_model(env)
    _seed_trial_model(env, "exp1-search-l1-trial_00007")

    dry = runner.invoke(db_app, ["purge-trial-models", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "exp1-search-l1-trial_00007" in dry.output
    assert "1 row(s) would be deleted" in dry.output

    purged = runner.invoke(db_app, ["purge-trial-models", "--yes"])
    assert purged.exit_code == 0, purged.output
    assert "deleted 1 row(s)" in purged.output

    listed = runner.invoke(db_app, ["list-models"])
    assert "trial_00007" not in listed.output
    assert "exp1" in listed.output


def test_purge_trial_models_on_clean_catalog(env: Path) -> None:
    _seed_model(env)
    res = runner.invoke(db_app, ["purge-trial-models"])
    assert res.exit_code == 0
    assert "(no hyperparameter-search trial models in the catalog)" in res.output


def _artifact_folder(
    env: Path,
    name: str,
    *,
    provenance: dict | None = None,
    artifact_id: int | None = None,
) -> Path:
    """Lay out a spectro network_prep artifact folder under the workstation base."""
    folder = env / "artifacts" / name
    folder.mkdir(parents=True)
    (folder / "data.npz").write_bytes(b"\x00")
    if provenance is not None:
        (folder / "provenance.json").write_text(json.dumps(provenance))
    if artifact_id is not None:
        (folder / "artifact_manifest.json").write_text(
            json.dumps({"artifact_id": artifact_id, "stage_type": "network_prep"})
        )
    return folder


def test_register_npz_picks_up_provenance_sidecar(env: Path) -> None:
    folder = _artifact_folder(
        env,
        "patient007_t24",
        provenance={
            "pseudonym": "patient007_t24",
            "patient_key": "patient007",
            "timepoint_label": "t24",
            "hours_post_injection": 24,
            "real_data": True,
            "npz_schema_version": 1,
        },
        artifact_id=4711,
    )

    res = runner.invoke(
        db_app,
        ["register-npz", "--alias", "p7_t24", "--path", str(folder / "data.npz")],
    )
    assert res.exit_code == 0, res.output
    assert "[patient007_t24]" in res.output

    catalog = Catalog(connect(default_db_path(env)), machine="mac")
    stored = catalog.get_npz("p7_t24")
    assert stored["patient_key"] == "patient007"
    assert stored["timepoint_label"] == "t24"
    assert stored["hours_post_injection"] == 24
    assert stored["real_data"] == 1
    assert stored["source_artifact_id"] == "4711"


def test_register_npz_without_sidecar_still_succeeds(env: Path) -> None:
    folder = _artifact_folder(env, "legacy")
    res = runner.invoke(
        db_app,
        ["register-npz", "--alias", "legacy", "--path", str(folder / "data.npz")],
    )
    assert res.exit_code == 0, res.output

    catalog = Catalog(connect(default_db_path(env)), machine="mac")
    assert catalog.get_npz("legacy")["timepoint_label"] is None


def test_register_npz_rejects_a_second_alias_for_the_same_file(env: Path) -> None:
    folder = _artifact_folder(env, "patient007_t24")
    npz = str(folder / "data.npz")
    assert (
        runner.invoke(db_app, ["register-npz", "--alias", "a", "--path", npz]).exit_code
        == 0
    )

    res = runner.invoke(db_app, ["register-npz", "--alias", "b", "--path", npz])
    assert res.exit_code == 2
    assert "overlaps alias 'a'" in res.output


def test_list_npz_filters_by_timepoint(env: Path) -> None:
    for tp in ("t24", "t72"):
        folder = _artifact_folder(
            env,
            f"patient007_{tp}",
            provenance={"patient_key": "patient007", "timepoint_label": tp},
        )
        runner.invoke(
            db_app,
            ["register-npz", "--alias", f"p7_{tp}", "--path", str(folder / "data.npz")],
        )

    res = runner.invoke(db_app, ["list-npz", "--timepoint", "t72"])
    assert res.exit_code == 0, res.output
    assert "p7_t72" in res.output
    assert "p7_t24" not in res.output
