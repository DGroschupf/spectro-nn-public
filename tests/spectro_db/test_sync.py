"""Diff-based sync: convergence, delete propagation, LWW conflicts, atomicity.

Note: ``sync_into`` atomically replaces the destination DB file, so any
connection opened *before* the sync points at the old inode. Production code
opens a fresh connection per CLI command; these tests mirror that by reading
the destination through :func:`_fresh` after every sync.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from spectro_db.io.store import JOURNAL_MODE_ENV, connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_db.services.sync import sync_into


def _db(tmp_path: Path, name: str) -> Path:
    return default_db_path(tmp_path / name)


def _fresh(db: Path, machine: str) -> Catalog:
    """Open a Catalog on a fresh connection (sees the latest committed file)."""
    return Catalog(connect(db), machine=machine)


def _model(cat: Catalog, model_id: str, **kw: object) -> dict:
    base = {
        "id": model_id,
        "checkpoint_path_relative": f"outputs/{model_id}/best.pt",
        "checkpoint_workstation": "cluster",
        "config": "model: unet",
        "training_machine": "cluster",
        "training_start_datetime": "2026-06-25T10:00:00+00:00",
    }
    base.update(kw)
    return cat.register_model(**base)


def test_insert_propagates(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    _model(_fresh(cluster_db, "cluster"), "exp1")
    _fresh(mac_db, "mac")  # materialise the (empty) mac DB

    report = sync_into(mac_db, cluster_db, machine="mac")

    assert report.applied
    assert report.total == 1
    assert _fresh(mac_db, "mac").get_model("exp1")["id"] == "exp1"


def test_sync_is_idempotent(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    _model(_fresh(cluster_db, "cluster"), "exp1")
    _fresh(mac_db, "mac")

    sync_into(mac_db, cluster_db, machine="mac")
    second = sync_into(mac_db, cluster_db, machine="mac")

    assert second.total == 0
    assert not second.applied


def test_delete_propagates_as_tombstone(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    cluster = _fresh(cluster_db, "cluster")
    _model(cluster, "exp1")
    _fresh(mac_db, "mac")
    sync_into(mac_db, cluster_db, machine="mac")
    assert _fresh(mac_db, "mac").get_model("exp1")

    time.sleep(1.1)  # strictly later updated_at on the delete
    cluster.delete_model("exp1")
    sync_into(mac_db, cluster_db, machine="mac")

    assert _fresh(mac_db, "mac").list_models() == []


def test_conflict_last_write_wins(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    cluster = _fresh(cluster_db, "cluster")
    _model(cluster, "exp1", allow_overwrite=True)
    _fresh(mac_db, "mac")
    sync_into(mac_db, cluster_db, machine="mac")

    # Edit on mac first, then (later) on cluster -> cluster must win.
    _fresh(mac_db, "mac").update_tags("exp1", add=["mac-edit"])
    time.sleep(1.1)
    cluster.update_tags("exp1", add=["cluster-edit"])

    sync_into(mac_db, cluster_db, machine="mac")
    assert _fresh(mac_db, "mac").get_model("exp1")["tags"] == ["cluster-edit"]


def test_dry_run_does_not_modify(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    _model(_fresh(cluster_db, "cluster"), "exp1")
    _fresh(mac_db, "mac")

    report = sync_into(mac_db, cluster_db, machine="mac", dry_run=True)

    assert report.total == 1
    assert not report.applied
    assert _fresh(mac_db, "mac").list_models() == []  # untouched


def test_child_rows_sync_with_parent(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    cluster = _fresh(cluster_db, "cluster")
    _model(cluster, "exp1")
    inf = cluster.register_inference(
        model_ref="exp1",
        input_path_relative="data/p1.npz",
        input_workstation="cluster",
        output_path_relative="out/p1_pred.npz",
        output_workstation="cluster",
    )
    cluster.register_evaluation(
        model_ref="exp1", inference_id=inf["id"], metrics={"kidney_rc": 0.9}
    )
    _fresh(mac_db, "mac")

    sync_into(mac_db, cluster_db, machine="mac")

    mac = _fresh(mac_db, "mac")
    assert mac.list_inferences(model_ref="exp1")
    assert mac.list_evaluations(model_ref="exp1")[0]["metrics"] == {"kidney_rc": 0.9}


def test_no_staging_file_left_after_sync(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    _model(_fresh(cluster_db, "cluster"), "exp1")
    _fresh(mac_db, "mac")

    sync_into(mac_db, cluster_db, machine="mac")

    assert not mac_db.with_name(mac_db.name + ".staging").exists()


def test_bidirectional_convergence(tmp_path: Path) -> None:
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    _model(_fresh(cluster_db, "cluster"), "from-cluster")
    _model(
        _fresh(mac_db, "mac"),
        "from-mac",
        checkpoint_workstation="mac",
        training_machine="mac",
    )

    sync_into(mac_db, cluster_db, machine="mac")  # cluster -> mac
    sync_into(cluster_db, mac_db, machine="cluster")  # mac -> cluster

    mac_ids = {m["id"] for m in _fresh(mac_db, "mac").list_models()}
    cluster_ids = {m["id"] for m in _fresh(cluster_db, "cluster").list_models()}
    assert mac_ids == {"from-cluster", "from-mac"}
    assert cluster_ids == {"from-cluster", "from-mac"}


def test_sync_leaves_the_remote_file_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading a remote must not give it this machine's journal mode.

    A Mac has no mount table, so it would pick WAL for the cluster's catalog
    on a mounted share and undo its rollback journal, the mode that keeps
    NFS writers from losing rows.
    """
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    monkeypatch.setenv(JOURNAL_MODE_ENV, "delete")
    cluster = connect(cluster_db)
    _model(Catalog(cluster, machine="cluster"), "exp1")
    cluster.close()
    before = cluster_db.read_bytes()
    monkeypatch.setenv(JOURNAL_MODE_ENV, "wal")
    _fresh(mac_db, "mac")

    sync_into(mac_db, cluster_db, machine="mac")

    assert before[18:20] == b"\x01\x01"  # rollback journal
    assert cluster_db.read_bytes() == before
    assert _fresh(mac_db, "mac").get_model("exp1")["id"] == "exp1"


def test_a_wal_snapshot_without_its_log_files_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The UI pushes a single-file copy of the Mac's WAL catalog to the peer."""
    cluster_db, mac_db = _db(tmp_path, "cluster"), _db(tmp_path, "mac")
    monkeypatch.setenv(JOURNAL_MODE_ENV, "wal")
    mac = connect(mac_db)
    _model(
        Catalog(mac, machine="mac"),
        "from-mac",
        checkpoint_workstation="mac",
        training_machine="mac",
    )
    mac.close()
    assert mac_db.read_bytes()[18:20] == b"\x02\x02"  # WAL
    assert not list(mac_db.parent.glob("db.sqlite3-*"))
    _fresh(cluster_db, "cluster")

    sync_into(cluster_db, mac_db, machine="cluster")

    assert _fresh(cluster_db, "cluster").get_model("from-mac")["id"] == "from-mac"
