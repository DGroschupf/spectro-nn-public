"""Low-level SQLite connection management and schema initialisation.

Stateless helpers only: open a connection with the right pragmas, create or
validate the schema, and perform atomic file replacement. All business logic
lives in the services layer.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from spectro_db.schema import (
    ADDED_COLUMNS,
    INDEX_SQL,
    SCHEMA_SQL,
    SCHEMA_VERSION,
    UNIQUE_NPZ_PATH_SQL,
)


class SchemaVersionError(RuntimeError):
    """Raised when an existing DB's ``user_version`` is newer than supported."""


class SchemaMigrationError(RuntimeError):
    """Raised when existing rows block a migration and need manual cleanup."""


BUSY_TIMEOUT_S = 30.0
"""How long a connection waits for another writer's lock before failing."""

JOURNAL_MODE_ENV = "SPECTRO_DB_JOURNAL_MODE"
"""Forces the journal mode (``wal`` or ``delete``) instead of detecting it."""

NETWORK_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "smbfs",
        "lustre",
        "gpfs",
        "beegfs",
        "ceph",
        "glusterfs",
        "fuse.glusterfs",
        "fuse.sshfs",
        "9p",
        "afs",
    }
)
"""Filesystems where SQLite's WAL mode is unsafe (no shared memory across hosts)."""

_MOUNTS_FILE = Path("/proc/self/mounts")


def default_db_path(base_dir: Path) -> Path:
    """Return the canonical catalog location ``<base_dir>/.spectro/db.sqlite3``."""
    return Path(base_dir) / ".spectro" / "db.sqlite3"


def filesystem_type(path: Path, mounts_file: Path = _MOUNTS_FILE) -> str | None:
    """The type of the filesystem holding *path*, from the Linux mount table.

    The longest mount point that contains *path* wins, so a network share
    mounted below a local bind root (``/data2`` ext4, ``/data2/<group>``
    nfs4, as inside the cluster container) is found. ``None`` where there is
    no mount table (macOS, Windows) or *path* matches no entry.
    """
    try:
        table = mounts_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    target = str(Path(path).resolve())
    best_point, best_type = "", None
    for line in table.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        # The mount table escapes spaces in mount points as \040.
        point = fields[1].replace("\\040", " ")
        inside = target == point or target.startswith(point.rstrip("/") + "/")
        if inside and len(point) > len(best_point):
            best_point, best_type = point, fields[2]
    return best_type


def journal_mode_for(db_path: Path) -> str:
    """``DELETE`` (rollback journal) on a network filesystem, else ``WAL``.

    WAL keeps its lock index in a shared-memory file (``-shm``) that
    processes on different hosts cannot share, so over NFS concurrent
    writers from several nodes fail with ``locking protocol`` — what cost
    the cluster the catalog rows of three trainings that finished close
    together. The rollback journal locks through the filesystem instead.
    ``SPECTRO_DB_JOURNAL_MODE`` overrides the detection.
    """
    forced = os.environ.get(JOURNAL_MODE_ENV, "").strip().upper()
    if forced in {"WAL", "DELETE"}:
        return forced
    fs_type = filesystem_type(Path(db_path).parent)
    return "DELETE" if fs_type in NETWORK_FS_TYPES else "WAL"


def _set_journal_mode(conn: sqlite3.Connection, mode: str) -> None:
    """Switch the journal mode, or keep the current one if another process blocks it.

    Leaving WAL needs every other connection closed. A long-running job may
    still hold one, so the switch is tried without waiting; the file stays
    in its mode, and the first connection that finds itself alone converts
    it (the mode is stored in the file and persists).
    """
    conn.execute("PRAGMA busy_timeout = 0")
    try:
        conn.execute(f"PRAGMA journal_mode = {mode}")
    except sqlite3.OperationalError:
        pass
    finally:
        conn.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT_S * 1000)}")


def connect(db_path: Path, *, create: bool = True) -> sqlite3.Connection:
    """Open a catalog connection with foreign keys and the safe journal mode.

    WAL on a local disk, the rollback journal on a network filesystem (see
    :func:`journal_mode_for`); either way a writer waits up to
    :data:`BUSY_TIMEOUT_S` for another one's lock instead of failing at once.

    Args:
        db_path: Path to the SQLite file.
        create: When ``True`` (default) create the parent directory, the file,
            and the schema if missing. When ``False`` a missing file raises.

    Returns:
        An open connection with ``row_factory`` set to ``sqlite3.Row``.

    Raises:
        FileNotFoundError: If ``create`` is ``False`` and the file is absent.
    """
    path = Path(db_path)
    if not path.exists() and not create:
        msg = f"Catalog database not found: {path}"
        raise FileNotFoundError(msg)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT_S)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _set_journal_mode(conn, journal_mode_for(path))
    if create:
        init_schema(conn)
    else:
        _validate_version(conn)
    return conn


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open another machine's catalog for reading, leaving the file as it is.

    :func:`connect` gives a file the journal mode *this* machine picks for
    it, which is right for its own catalog but not for the remote side of a
    sync. macOS has no mount table, so to a Mac the cluster's catalog on a
    mounted share looks like a local disk, and :func:`connect` would turn its
    rollback journal back into WAL, the mode that lost rows on NFS. A
    read-only connection writes nothing, the journal mode included; a WAL
    file is read through its log as usual.

    Args:
        db_path: Path to the SQLite file.

    Returns:
        A read-only connection with ``row_factory`` set to ``sqlite3.Row``.

    Raises:
        FileNotFoundError: If the file is absent.
        SchemaVersionError: If the file was written by a newer schema.
    """
    path = Path(db_path)
    if not path.is_file():
        msg = f"Catalog database not found: {path}"
        raise FileNotFoundError(msg)
    conn = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=BUSY_TIMEOUT_S
    )
    conn.row_factory = sqlite3.Row
    _validate_version(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the schema if absent and validate / stamp the version.

    Idempotent: safe to call on every connect. Raises
    :class:`SchemaVersionError` if the file was written by a newer schema.
    """
    current = _user_version(conn)
    if current > SCHEMA_VERSION:
        msg = (
            f"Catalog schema version {current} is newer than supported "
            f"{SCHEMA_VERSION}; upgrade spectro_db."
        )
        raise SchemaVersionError(msg)
    # Tables first, then additive column migrations, then indices — an index
    # over a v4 column cannot exist before the ALTER TABLE that adds it.
    conn.executescript(SCHEMA_SQL)
    _add_missing_columns(conn)
    conn.executescript(INDEX_SQL)
    _create_npz_path_unique_index(conn)
    if current != SCHEMA_VERSION:
        # Migrations so far are purely additive (v2 -> v3 added salience_maps,
        # v3 -> v4 added the npz_datasets provenance columns), so replaying the
        # DDL above upgrades an older file in place; a destructive change
        # (dropped/renamed column) would need a step here.
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Apply :data:`ADDED_COLUMNS` that the open catalog does not have yet."""
    for table, column, sql_type in ADDED_COLUMNS:
        info = conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {str(row[1]) for row in info}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")


def _create_npz_path_unique_index(conn: sqlite3.Connection) -> None:
    """Create the one-live-row-per-path index, reporting pre-existing dupes.

    Raises:
        SchemaMigrationError: If the catalog already holds two live
            ``npz_datasets`` rows for the same ``(workstation, path_relative)``,
            which the index cannot cover. The message names the aliases so the
            operator can soft-delete the redundant one with
            ``spectro db delete-npz <alias>`` and reconnect.
    """
    try:
        conn.executescript(UNIQUE_NPZ_PATH_SQL)
    except sqlite3.IntegrityError as exc:
        dupes = conn.execute(
            "SELECT workstation, path_relative, GROUP_CONCAT(alias, ', ') AS aliases "
            "FROM npz_datasets WHERE deleted_at IS NULL "
            "GROUP BY workstation, path_relative HAVING COUNT(*) > 1"
        ).fetchall()
        listing = "; ".join(
            f"{r['workstation']}:{r['path_relative']} -> {r['aliases']}" for r in dupes
        )
        msg = (
            "Cannot enforce one dataset per NPZ path: the catalog already has "
            f"duplicate registrations ({listing}). Soft-delete the redundant "
            "aliases with 'spectro db delete-npz <alias>' and retry."
        )
        raise SchemaMigrationError(msg) from exc


def _validate_version(conn: sqlite3.Connection) -> None:
    """Ensure an existing DB's schema version is compatible (no writes)."""
    current = _user_version(conn)
    if current > SCHEMA_VERSION:
        msg = (
            f"Catalog schema version {current} is newer than supported "
            f"{SCHEMA_VERSION}; upgrade spectro_db."
        )
        raise SchemaVersionError(msg)


def _user_version(conn: sqlite3.Connection) -> int:
    """Return the SQLite ``PRAGMA user_version`` integer."""
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def atomic_replace(staging_path: Path, target_path: Path) -> None:
    """Atomically move *staging_path* onto *target_path*.

    Uses ``Path.replace`` which is atomic on POSIX when both paths share a
    filesystem — the invariant behind the staging-DB sync commit (spec 4.3).
    """
    Path(staging_path).replace(target_path)
