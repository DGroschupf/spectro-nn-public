"""runs_service serves runs-shaped views of the catalog to the UI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import streamlit as st
import yaml

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import runs_service as runs


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "mac"
    base.mkdir()
    cfg = tmp_path / "ws.yaml"
    cfg.write_text(yaml.safe_dump({"workstations": {"mac": str(base)}}), "utf-8")
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    cat.registry.clear()
    st.cache_data.clear()
    st.session_state["active_workstation"] = "mac"
    return base


def _seed(base: Path) -> Catalog:
    c = Catalog(connect(default_db_path(base)), machine="mac")
    c.register_model(
        id="exp1",
        alias="exp1-l1",
        checkpoint_path_relative="outputs/exp1/checkpoints/best_model.pt",
        checkpoint_workstation="mac",
        config=json.dumps({"model": {"name": "unet"}, "lr": 0.001}),
        training_machine="mac",
        training_start_datetime="2026-06-25T10:00:00+00:00",
        metrics={"val_loss": 0.12},
        training_losses=[
            {"step": 0, "train_loss": 0.5},
            {"step": 1, "train_loss": 0.3},
        ],
    )
    return c


def test_runs_overview_shape(env: Path) -> None:
    _seed(env)
    df = runs.runs_overview()
    row = df.iloc[0]
    assert row["run_id"] == "exp1"
    assert row["name"] == "exp1-l1"
    assert row["run_type"] == "training"
    assert row["model"] == "unet"
    # output_dir is the checkpoint's grandparent (the run dir).
    assert row["output_dir"].endswith("outputs/exp1")


def test_synced_run_keeps_origin_dir_as_artifact_uri(tmp_path: Path, env: Path) -> None:
    """A cluster run synced locally: output_dir is local, artifact_uri the cluster."""
    cluster = tmp_path / "cluster"
    cfg = tmp_path / "ws.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(env), "cluster": str(cluster)}}),
        "utf-8",
    )
    cat.registry.clear()
    rel = "outputs/hydra-run/exp2/checkpoints/best_model.pt"
    (env / rel).parent.mkdir(parents=True)
    (env / rel).touch()
    c = Catalog(connect(default_db_path(env)), machine="mac")
    c.register_model(
        id="exp2",
        checkpoint_path_relative=rel,
        checkpoint_workstation="cluster",
        config="{}",
        training_machine="cluster",
        training_start_datetime="2026-09-20T10:00:00+00:00",
    )
    row = runs.runs_overview().set_index("run_id").loc["exp2"]
    assert row["output_dir"] == str(env / "outputs/hydra-run/exp2")
    assert row["artifact_uri"] == str(cluster / "outputs/hydra-run/exp2")


def test_run_params(env: Path) -> None:
    _seed(env)
    params = runs.run_params("exp1")
    assert params["lr"] == "0.001"


def test_latest_metrics_bulk_includes_eval(env: Path) -> None:
    c = _seed(env)
    c.register_evaluation(model_ref="exp1", metrics={"ssim": 0.9})
    df = runs.latest_metrics_bulk(["exp1"])
    pairs = dict(zip(df["key"], df["value"], strict=True))
    assert pairs["val_loss"] == 0.12
    assert pairs["ssim"] == 0.9


def test_metric_history_from_losses(env: Path) -> None:
    _seed(env)
    hist = runs.metric_history("exp1", "train_loss")
    assert list(hist["value"]) == [0.5, 0.3]
    assert list(hist["step"]) == [0, 1]


def test_has_test_metrics(env: Path) -> None:
    c = _seed(env)
    assert runs.has_test_metrics("exp1") is False
    c.register_evaluation(model_ref="exp1", metrics={"ssim": 0.9})
    assert runs.has_test_metrics("exp1") is True


def test_empty_overview_has_columns(env: Path) -> None:
    df = runs.runs_overview()
    assert df.empty
    assert "run_id" in df.columns and "run_type" in df.columns
