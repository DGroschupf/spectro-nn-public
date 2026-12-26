"""Journal mode and lock waiting of catalog connections (``spectro_db.io.store``).

WAL keeps its lock index in shared memory that hosts cannot share, so on the
cluster's NFS catalog it failed three end-of-training writes with
``locking protocol``. Network filesystems get the rollback journal instead.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from spectro_db.io import store
from spectro_db.io.store import (
    BUSY_TIMEOUT_S,
    JOURNAL_MODE_ENV,
    connect,
    filesystem_type,
    journal_mode_for,
)

# Inside the cluster container: a local bind root with the NFS share below it.
_CLUSTER_MOUNTS = """\
/dev/sda5 /data2 ext4 rw,nosuid,nodev,relatime 0 0
nfs-server:/export/user /scratch/user nfs4 rw 0 0
/dev/sda1 / ext4 rw 0 0
server:/share /mnt/with\\040space cifs rw 0 0
"""


@pytest.fixture
def mounts(tmp_path: Path) -> Path:
    path = tmp_path / "mounts"
    path.write_text(_CLUSTER_MOUNTS, encoding="utf-8")
    return path


def _mode(conn: sqlite3.Connection) -> str:
    return str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/scratch/user/spectro-nn/.spectro", "nfs4"),
        ("/data2/other-group/x", "ext4"),
        ("/home/user", "ext4"),
        ("/mnt/with space/db", "cifs"),
    ],
)
def test_the_longest_containing_mount_point_decides(
    mounts: Path, path: str, expected: str
) -> None:
    assert filesystem_type(Path(path), mounts) == expected


def test_no_mount_table_means_unknown(tmp_path: Path) -> None:
    assert filesystem_type(tmp_path, tmp_path / "missing") is None


def test_network_filesystem_gets_the_rollback_journal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(JOURNAL_MODE_ENV, raising=False)
    monkeypatch.setattr(store, "filesystem_type", lambda _path: "nfs4")
    assert journal_mode_for(tmp_path / "db.sqlite3") == "DELETE"
    monkeypatch.setattr(store, "filesystem_type", lambda _path: "apfs")
    assert journal_mode_for(tmp_path / "db.sqlite3") == "WAL"


def test_the_environment_overrides_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(store, "filesystem_type", lambda _path: "nfs4")
    monkeypatch.setenv(JOURNAL_MODE_ENV, "wal")
    assert journal_mode_for(tmp_path / "db.sqlite3") == "WAL"


def test_connect_on_a_network_share_uses_delete_and_waits_for_locks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(JOURNAL_MODE_ENV, "delete")
    conn = connect(tmp_path / "db.sqlite3")

    assert _mode(conn) == "delete"
    busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert busy_ms == int(BUSY_TIMEOUT_S * 1000)


def test_a_wal_file_converts_once_no_one_else_holds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A job still connected in WAL blocks the switch; connect must not hang.

    The file stays in WAL meanwhile, and the next connection that finds
    itself alone converts it for good.
    """
    db = tmp_path / "db.sqlite3"
    monkeypatch.setenv(JOURNAL_MODE_ENV, "wal")
    old_job = connect(db)
    monkeypatch.setenv(JOURNAL_MODE_ENV, "delete")

    start = time.monotonic()
    blocked = connect(db)
    assert time.monotonic() - start < 5.0
    assert _mode(blocked) == "wal"
    blocked.close()

    old_job.close()
    assert _mode(connect(db)) == "delete"
