"""Diff-based catalog sync with last-write-wins merge and atomic commit.

Sync is one-directional and idempotent: it merges a *remote* catalog file
(brought over by rsync) into the *local* one. Running it on each machine after
the reverse rsync converges all replicas. Because deletes are soft tombstones
(``deleted_at``), additions and deletions both propagate as ordinary rows
without needing a shared baseline.

Merge rule (per row id): the row with the greater ``updated_at`` wins;
``updated_machine`` breaks ties lexicographically. This is deterministic, so
two machines that exchange the same pair of files reach identical state.

Commit is atomic: changes are applied to a checkpointed *copy* of the local
DB (the staging file); only after integrity + foreign-key checks pass is it
moved onto the live file with :func:`os.replace`. A crash mid-apply leaves the
live DB untouched and an orphan ``*.staging`` file the next sync cleans up.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spectro_db.io.store import atomic_replace, connect, connect_readonly
from spectro_db.schema import SYNCABLE_TABLES
from spectro_db.services.catalog import utcnow


class SyncError(RuntimeError):
    """Raised when the staged DB fails integrity or foreign-key validation."""


@dataclass(frozen=True)
class RowChange:
    """A single row the sync would write into the local catalog."""

    table: str
    row_id: str
    kind: str  # "insert" | "update"


@dataclass
class SyncReport:
    """Outcome of a sync (or dry-run): the set of row changes applied."""

    changes: list[RowChange] = field(default_factory=list)
    applied: bool = False

    @property
    def total(self) -> int:
        """Number of row changes."""
        return len(self.changes)

    def summary(self) -> dict[str, dict[str, int]]:
        """Per-table counts keyed by change kind (``insert`` / ``update``)."""
        out: dict[str, dict[str, int]] = {}
        for c in self.changes:
            out.setdefault(c.table, {}).setdefault(c.kind, 0)
            out[c.table][c.kind] += 1
        return out


def _remote_wins(local: sqlite3.Row, remote: sqlite3.Row) -> bool:
    """Return ``True`` if *remote* should overwrite *local* (last-write-wins)."""
    lu, ru = local["updated_at"], remote["updated_at"]
    if ru != lu:
        return ru > lu
    return remote["updated_machine"] > local["updated_machine"]


def _plan(
    local: sqlite3.Connection, remote: sqlite3.Connection
) -> tuple[list[RowChange], list[tuple[str, dict[str, Any]]]]:
    """Compute the changes needed to merge *remote* into *local*.

    Returns a ``(changes, to_apply)`` pair where ``to_apply`` holds the raw
    remote rows (table, column dict) to ``INSERT OR REPLACE`` in dependency
    order.
    """
    changes: list[RowChange] = []
    to_apply: list[tuple[str, dict[str, Any]]] = []
    for table in SYNCABLE_TABLES:
        local_rows = {
            r["id"]: r for r in local.execute(f"SELECT * FROM {table}").fetchall()
        }
        remote_rows = remote.execute(f"SELECT * FROM {table}").fetchall()
        for rrow in remote_rows:
            rid = rrow["id"]
            lrow = local_rows.get(rid)
            if lrow is None:
                changes.append(RowChange(table, rid, "insert"))
                to_apply.append((table, dict(rrow)))
            elif _remote_wins(lrow, rrow):
                changes.append(RowChange(table, rid, "update"))
                to_apply.append((table, dict(rrow)))
    return changes, to_apply


def _apply(
    conn: sqlite3.Connection,
    to_apply: list[tuple[str, dict[str, Any]]],
    machine: str,
) -> None:
    """Upsert merged remote rows by id and append sync-log entries.

    Foreign keys stay disabled during apply (rows arrive in dependency order
    anyway); ``_validate`` runs ``foreign_key_check`` afterwards.

    ``ON CONFLICT(id) DO UPDATE``, not ``INSERT OR REPLACE``: the latter
    resolves *any* UNIQUE conflict by deleting the conflicting row, so a row
    colliding on a SECONDARY unique constraint — two machines registering the
    same npz alias for different files, or each setting the same model alias —
    was destroyed rather than reconciled. When the destroyed row owned children
    that left a dangling reference, ``foreign_key_check`` then aborted every
    subsequent sync while naming neither the alias nor the model. Conflicts on
    a secondary key now surface as an IntegrityError the caller can report,
    instead of a silent delete.
    """
    now = utcnow()
    for table, row in to_apply:
        if table == "npz_datasets":
            _log_path_conflict(conn, row, machine, now)
        cols = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in row if c != "id")
        conflict = (
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
            if updates
            else "ON CONFLICT(id) DO NOTHING"
        )
        conn.execute(
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) {conflict}",
            list(row.values()),
        )
        conn.execute(
            "INSERT INTO sync_log "
            "(operation, table_name, row_id, source_machine, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("SYNC", table, row["id"], machine, now),
        )


def _log_path_conflict(
    conn: sqlite3.Connection,
    row: dict[str, Any],
    machine: str,
    now: str,
) -> None:
    """Record when an incoming dataset row will displace a local one by path.

    ``uq_npz_workstation_path`` allows only one live row per physical file, so
    ``INSERT OR REPLACE`` silently drops a local row that registered the same
    path under a different id (two machines aliasing the same file). The row is
    a genuine duplicate and the deterministic replace is the right resolution,
    but it must not vanish unaudited — this writes the losing alias into
    ``sync_log`` first.
    """
    if row.get("deleted_at") is not None:
        return
    loser = conn.execute(
        "SELECT id, alias FROM npz_datasets "
        "WHERE workstation = ? AND path_relative = ? AND deleted_at IS NULL "
        "AND id != ?",
        (row.get("workstation"), row.get("path_relative"), row["id"]),
    ).fetchone()
    if loser is None:
        return
    conn.execute(
        "INSERT INTO sync_log "
        "(operation, table_name, row_id, source_machine, conflict_details, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (
            "SYNC_PATH_CONFLICT",
            "npz_datasets",
            row["id"],
            machine,
            f"incoming alias '{row.get('alias')}' replaces local alias "
            f"'{loser['alias']}' (id={loser['id']}) for "
            f"{row.get('workstation')}:{row.get('path_relative')}",
            now,
        ),
    )


def _validate(conn: sqlite3.Connection) -> None:
    """Raise :class:`SyncError` if the staged DB is corrupt or FK-inconsistent."""
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_violations:
        raise SyncError(f"Foreign-key violations after merge: {fk_violations}")
    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok":
        raise SyncError(f"Integrity check failed after merge: {integrity}")


def _sidecars(db_path: Path) -> list[Path]:
    """Return the WAL/SHM sidecar paths for *db_path*."""
    return [db_path.with_name(db_path.name + suffix) for suffix in ("-wal", "-shm")]


def sync_into(
    local_db_path: Path,
    remote_db_path: Path,
    machine: str,
    *,
    dry_run: bool = False,
) -> SyncReport:
    """Merge the catalog at *remote_db_path* into *local_db_path*.

    Args:
        local_db_path: The live local catalog (modified in place on commit).
        remote_db_path: A catalog file copied over by rsync (or another
            machine's live file on a share). Opened read-only, so the sync
            never changes it.
        machine: Name of the local workstation (recorded in the sync log).
        dry_run: When ``True``, compute and return the change set without
            touching the local DB.

    Returns:
        A :class:`SyncReport`. ``applied`` is ``True`` only on a committed sync.
    """
    local_db_path = Path(local_db_path)
    remote_db_path = Path(remote_db_path)
    local = connect(local_db_path, create=False)
    remote = connect_readonly(remote_db_path)
    try:
        changes, to_apply = _plan(local, remote)
        if dry_run or not to_apply:
            return SyncReport(changes=changes, applied=False)

        staging = local_db_path.with_name(local_db_path.name + ".staging")
        for path in (staging, *_sidecars(staging)):
            path.unlink(missing_ok=True)

        staging_conn = sqlite3.connect(staging)
        try:
            local.backup(staging_conn)  # consistent committed snapshot of local
            _apply(staging_conn, to_apply, machine)
            _validate(staging_conn)
            staging_conn.commit()
            staging_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            staging_conn.close()
    finally:
        local.close()
        remote.close()

    # Drop the live DB's stale WAL/SHM before swapping in the staged file so
    # SQLite can't replay old frames over the new database.
    for path in _sidecars(local_db_path):
        path.unlink(missing_ok=True)
    atomic_replace(staging, local_db_path)
    return SyncReport(changes=changes, applied=True)
