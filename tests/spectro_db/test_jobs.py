"""Jobs table: submission provenance CRUD and CLI listing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from spectro_db.cli.app import db_app
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog, NotFoundError

runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "mac_base"
    base.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    return base


def _cat(base: Path) -> Catalog:
    return Catalog(connect(default_db_path(base)), machine="mac")


def test_register_and_get_job(env: Path) -> None:
    cat = _cat(env)
    row = cat.register_job(
        workstation="cluster",
        kind="train",
        slurm_job_id="12345",
        experiment_preset="exp1",
        overrides=["+experiment=exp1", "training.num_epochs=1"],
        resolved_config="data:\n  output_dir: /x\n",
        sbatch_script="run_job.sh",
        log_path="logs/spectro_12345.log",
    )
    assert row["last_state"] == "SUBMITTED"
    assert row["submitted_machine"] == "mac"

    by_slurm = cat.get_job("12345")
    assert by_slurm["id"] == row["id"]
    assert by_slurm["overrides"] == ["+experiment=exp1", "training.num_epochs=1"]
    assert by_slurm["resolved_config"].startswith("data:")


def test_update_job_state_and_link(env: Path) -> None:
    cat = _cat(env)
    cat.register_job(workstation="cluster", kind="train", slurm_job_id="7")
    updated = cat.update_job_state("7", "RUNNING")
    assert updated["last_state"] == "RUNNING"
    done = cat.update_job_state("7", "COMPLETED", linked_model_id="exp1")
    assert done["last_state"] == "COMPLETED"
    assert done["linked_model_id"] == "exp1"


def test_update_job_state_replaces_notes_only_when_given(env: Path) -> None:
    cat = _cat(env)
    cat.register_job(workstation="mac", kind="eval (local)", slurm_job_id="8")
    running = cat.update_job_state("8", "RUNNING", notes="pid=4242")
    assert running["notes"] == "pid=4242"
    done = cat.update_job_state("8", "COMPLETED")
    assert done["notes"] == "pid=4242"


def test_list_jobs_filter_and_order(env: Path) -> None:
    cat = _cat(env)
    cat.register_job(workstation="cluster", kind="train", slurm_job_id="1")
    cat.register_job(workstation="nuk", kind="infer", slurm_job_id="2")
    assert len(cat.list_jobs()) == 2
    only_cluster = cat.list_jobs(workstation="cluster")
    assert [j["slurm_job_id"] for j in only_cluster] == ["1"]


def test_delete_job_tombstones(env: Path) -> None:
    cat = _cat(env)
    cat.register_job(workstation="cluster", kind="train", slurm_job_id="9")
    cat.delete_job("9")
    assert cat.list_jobs() == []
    with pytest.raises(NotFoundError):
        cat.get_job("9")


def test_jobs_cli(env: Path) -> None:
    _cat(env).register_job(
        workstation="cluster",
        kind="search",
        slurm_job_id="4711",
        experiment_preset="search_l1",
    )
    res = runner.invoke(db_app, ["jobs"])
    assert res.exit_code == 0, res.output
    assert "4711" in res.output
    assert "search_l1" in res.output

    detail = runner.invoke(db_app, ["show-job", "4711"])
    assert detail.exit_code == 0, detail.output
    assert '"slurm_job_id": "4711"' in detail.output
