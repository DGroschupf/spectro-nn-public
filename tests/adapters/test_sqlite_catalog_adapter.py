"""Sync-aware path resolution in the catalog adapter.

Covers the case that produced "No config.json under /data2/…" while running
on nuk: a model registered on the cluster, then downloaded (or not) locally.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog


@pytest.fixture
def bases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    nuk, cluster = tmp_path / "nuk", tmp_path / "cluster"
    nuk.mkdir()
    cluster.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"nuk": str(nuk), "cluster": str(cluster)}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "nuk")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    return {"nuk": nuk, "cluster": cluster}


_REL_CKPT = "outputs/hydra-run/exp1/checkpoints/best_model.pt"
_REL_CFG = "outputs/hydra-run/exp1/checkpoints/config.json"


def _seed_cluster_model(nuk_base: Path) -> None:
    """Register a cluster-trained model into the nuk catalog (as a sync would)."""
    catalog = Catalog(connect(default_db_path(nuk_base)), machine="nuk")
    catalog.register_model(
        id="exp1",
        alias="exp1-l1",
        checkpoint_path_relative=_REL_CKPT,
        checkpoint_workstation="cluster",
        config="model: restormer",
        config_path_relative=_REL_CFG,
        config_workstation="cluster",
        training_machine="cluster",
        training_start_datetime="2026-08-20T10:00:00+00:00",
    )


def _adapter():  # noqa: ANN202 - import inside so torch stays out of collection
    from spectro_nn.adapters.sqlite_catalog_adapter import SqliteCatalogAdapter

    return SqliteCatalogAdapter()


def test_checkpoint_resolves_locally_once_downloaded(bases: dict[str, Path]) -> None:
    _seed_cluster_model(bases["nuk"])
    local = bases["nuk"] / _REL_CKPT
    local.parent.mkdir(parents=True)
    local.write_bytes(b"\x00")

    assert _adapter().resolve_model_checkpoint("exp1-l1") == local


def test_checkpoint_falls_back_to_cluster_and_warns_with_both_paths(
    bases: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    """The fallback must name the missing local path — that is the actionable one."""
    _seed_cluster_model(bases["nuk"])
    with caplog.at_level(logging.WARNING):
        got = _adapter().resolve_model_checkpoint("exp1-l1")

    assert got == bases["cluster"] / _REL_CKPT
    assert str(bases["nuk"] / _REL_CKPT) in caplog.text
    assert str(bases["cluster"] / _REL_CKPT) in caplog.text


def test_config_path_is_none_when_not_present_on_either_host(
    bases: dict[str, Path],
) -> None:
    _seed_cluster_model(bases["nuk"])
    _cfg_yaml, cfg_path = _adapter().resolve_model_config("exp1-l1")
    assert cfg_path is None


def test_config_path_resolves_to_the_local_copy(bases: dict[str, Path]) -> None:
    _seed_cluster_model(bases["nuk"])
    local = bases["nuk"] / _REL_CFG
    local.parent.mkdir(parents=True)
    local.write_text("{}", encoding="utf-8")

    _cfg_yaml, cfg_path = _adapter().resolve_model_config("exp1-l1")
    assert cfg_path == local
