"""Run-dir ingest picks up ``search_results.json`` as an HP-search row."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spectro_db.io.paths import WorkstationRegistry
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_db.services.migration import import_run_dirs, ingest_run_dir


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


_SUMMARY = {
    "study_name": "spectro-search-l1",
    "direction": "minimize",
    "objective_weights": {"kidney_rc": 1.0, "lesion_rc": 1.0, "body_nmae": 1.0},
    "n_trials": 3,
    "n_complete": 2,
    "best_value": 0.1234,
    "best_params": {"learning_rate": 0.001, "pvc_weight": 0.5},
    "ranking": [
        {"number": 2, "value": 0.1234, "params": {"learning_rate": 0.001}},
        {"number": 0, "value": 0.5, "params": {"learning_rate": 0.01}},
    ],
}


def _make_search_dir(base: Path, name: str) -> Path:
    run = base / "outputs" / name
    run.mkdir(parents=True)
    (run / "search_results.json").write_text(json.dumps(_SUMMARY), encoding="utf-8")
    return run


def _make_full_run(base: Path, name: str) -> Path:
    run = base / "outputs" / name
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    (run / "checkpoints" / "config.json").write_text("{}", encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({"ssim": 0.9}), encoding="utf-8")
    (run / "case1.npz").write_bytes(b"\x00")
    (run / "case1_pred.npz").write_bytes(b"\x00")
    (run / "search_results.json").write_text(json.dumps(_SUMMARY), encoding="utf-8")
    return run


def test_ingest_search_only_dir(env: Path) -> None:
    run = _make_search_dir(env, "exp1-search-l1")
    counts = ingest_run_dir(_cat(env), run, "mac", WorkstationRegistry.load())
    assert counts["hp_searches_created"] == 1
    assert counts["models_created"] == 0

    search = _cat(env).get_hp_search("spectro-search-l1")
    assert search["best_value"] == pytest.approx(0.1234)
    assert search["n_trials"] == 3
    assert search["best_trial_id"] == 2
    assert search["best_params"]["learning_rate"] == pytest.approx(0.001)
    assert len(search["trials_metadata"]) == 2


def test_ingest_full_run_creates_everything(env: Path) -> None:
    run = _make_full_run(env, "exp1")
    counts = ingest_run_dir(_cat(env), run, "mac", WorkstationRegistry.load())
    assert counts == {
        "models_created": 1,
        "evaluations_created": 1,
        "inferences_created": 1,
        "hp_searches_created": 1,
        "skipped": 0,
    }


def test_ingest_dry_run_counts_without_writes(env: Path) -> None:
    run = _make_full_run(env, "exp1")
    cat = _cat(env)
    counts = ingest_run_dir(cat, run, "mac", WorkstationRegistry.load(), dry_run=True)
    assert counts["models_created"] == 1
    assert counts["hp_searches_created"] == 1
    assert cat.list_models() == []
    assert cat.list_hp_searches() == []


def test_ingest_search_upsert_is_idempotent(env: Path) -> None:
    run = _make_search_dir(env, "exp1-search-l1")
    reg = WorkstationRegistry.load()
    cat = _cat(env)
    ingest_run_dir(cat, run, "mac", reg)
    ingest_run_dir(cat, run, "mac", reg)
    assert len(cat.list_hp_searches()) == 1


def test_bulk_import_finds_search_dirs(env: Path) -> None:
    _make_search_dir(env, "exp1-search-l1")
    _make_full_run(env, "exp1")
    report = import_run_dirs(
        _cat(env), env / "outputs", "mac", WorkstationRegistry.load()
    )
    assert report["runs_found"] == 2
    assert report["models_created"] == 1
    # Same summary name in both dirs -> one upserted search row.
    assert report["hp_searches_created"] == 2
    assert len(_cat(env).list_hp_searches()) == 1


def test_empty_dir_warns_and_creates_nothing(env: Path) -> None:
    run = env / "outputs" / "empty"
    run.mkdir(parents=True)
    warnings: list[str] = []
    counts = ingest_run_dir(
        _cat(env), run, "mac", WorkstationRegistry.load(), warnings=warnings
    )
    assert counts["models_created"] == 0
    assert counts["hp_searches_created"] == 0
    assert warnings and "nothing to ingest" in warnings[0]
