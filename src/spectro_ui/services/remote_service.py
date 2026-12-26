"""SSH + rsync helpers for cluster file access."""

from __future__ import annotations

import functools
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _progress_args() -> list[str]:
    """Pick a progress flag the local rsync actually understands.

    ``--info=progress2`` (single total-transfer line) needs rsync >= 3.1.0.
    macOS ships 2.6.9 / openrsync, which reject it — so probe once and fall
    back to the universally supported ``--progress``.
    """
    try:
        res = subprocess.run(
            ["rsync", "--info=progress2", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return ["--info=progress2"]
    except (OSError, subprocess.SubprocessError):
        pass
    return ["--progress"]


#: Exit code reported when the ``ssh`` binary itself is missing (the shell's
#: "command not found") or the call timed out (``timeout(1)``'s code).
SSH_NOT_FOUND_RC = 127
SSH_TIMEOUT_RC = 124


def ssh(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
    """Run *cmd* on *host*; return ``(stdout, stderr, returncode)``.

    Never raises for the two ways the call can fail before the remote side
    answers: a machine without an ``ssh`` client (a CI container, say) and a
    connection that hangs past *timeout*. Both come back as a non-zero return
    code with the reason in ``stderr``, so every caller's ``rc == 0`` check
    reads them as "not reachable" instead of crashing the page.
    """
    try:
        result = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return "", "ssh: client not installed on this machine", SSH_NOT_FOUND_RC
    except subprocess.TimeoutExpired:
        return "", f"ssh: {host} did not answer within {timeout}s", SSH_TIMEOUT_RC
    return result.stdout, result.stderr, result.returncode


def check_connection(host: str) -> bool:
    """Probe ssh host. True if reachable."""
    _, _, rc = ssh(host, "echo ok", timeout=12)
    return rc == 0


def remote_path_exists(host: str, path: str) -> bool:
    """True if ``path`` is a directory on the remote host."""
    _, _, rc = ssh(host, f"test -d {shlex.quote(path)}", timeout=15)
    return rc == 0


def ensure_remote_dir(host: str, path: str) -> bool:
    """``mkdir -p`` on the remote host. True on success."""
    _, _, rc = ssh(host, f"mkdir -p {shlex.quote(path)}", timeout=15)
    return rc == 0


def list_remote_dir(host: str, path: str) -> list[str]:
    """List entries in a remote directory (basename only)."""
    stdout, _, rc = ssh(host, f"ls -1 {shlex.quote(path)} 2>/dev/null || true")
    if rc != 0 or not stdout.strip():
        return []
    return [line.strip() for line in stdout.strip().splitlines() if line.strip()]


_PROGRESS_RE = re.compile(r"^\s*[\d,.]+[KMGT]?\s+\d+%")
"""An rsync ``--progress`` / ``--info=progress2`` status line."""

_PROGRESS_EVERY_S = 2.0
"""Minimum seconds between forwarded progress lines (100% lines always pass)."""


def rsync(
    src: str,
    dst: str,
    extra_args: list[str] | None = None,
    on_line: Callable[[str], None] | None = None,
    timeout: int = 3600,
) -> tuple[bool, str]:
    """Rsync with optional live line callback. Returns (ok, last_stderr_or_msg)."""
    cmd = [
        "rsync",
        "-az",
        *_progress_args(),
        "--timeout=60",
        *(extra_args or []),
        src,
        dst,
    ]

    if on_line is None:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        ok = result.returncode == 0
        msg = result.stderr.strip() or result.stdout.strip() or "rsync ok"
        return ok, msg

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    last = ""
    last_progress = 0.0
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip()
        if not line:
            continue
        last = line
        if _PROGRESS_RE.match(line):
            # rsync redraws progress with \r, which text mode turns into one
            # line per redraw; forward a heartbeat, not hundreds of lines.
            now = time.monotonic()
            if "100%" not in line and now - last_progress < _PROGRESS_EVERY_S:
                continue
            last_progress = now
        on_line(line.strip())
    rc = proc.wait(timeout=timeout)
    return rc == 0, last or ("rsync ok" if rc == 0 else "rsync failed")


def rsync_file(
    host: str,
    remote_path: str,
    local_path: Path,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Rsync a single remote file to ``local_path``.

    Hardened against the failure modes that produced a stray remote-DB-file
    *directory*:

    - empty host/path → fail fast with a clear message (an empty host makes
      rsync choke on ``:/path``);
    - a stale directory squatting on the target is cleared first;
    - the file is copied *into the parent directory* (trailing slash) rather
      than named directly — unambiguous across rsync / openrsync;
    - if the remote path is itself a directory (which ``-a`` would mirror
      locally), report it instead of leaving a directory behind.
    """
    host = (host or "").strip()
    remote_path = (remote_path or "").strip()
    if not host or not remote_path:
        return False, "remote host or path is empty — set them in the sidebar"

    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.is_dir():
        shutil.rmtree(local_path, ignore_errors=True)

    remote_name = remote_path.rstrip("/").rsplit("/", 1)[-1]
    src = f"{host}:{remote_path}"
    dst = str(local_path.parent).rstrip("/") + "/"
    ok, msg = rsync(src, dst, on_line=on_line, timeout=600)

    # rsync drops the file under its remote basename in the parent dir.
    landed = local_path.parent / remote_name
    if ok and landed != local_path and landed.exists():
        if local_path.is_dir():
            shutil.rmtree(local_path, ignore_errors=True)
        elif local_path.exists():
            local_path.unlink()
        landed.replace(local_path)

    if ok and local_path.is_dir():
        # Remote source was a directory — not a usable single file.
        shutil.rmtree(local_path, ignore_errors=True)
        return False, f"remote path '{remote_path}' is a directory, not a file"

    return ok, msg


def rsync_sqlite_db(
    host: str,
    remote_path: str,
    local_path: Path,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Rsync a live SQLite catalog (main file plus ``-wal``/``-shm`` siblings).

    In WAL mode the most recent writes live in ``<db>-wal`` until a checkpoint
    folds them into the main file. Copying only the main file would silently
    drop them, so the write-ahead log and shared-memory index are pulled
    alongside; SQLite replays the WAL when the copy is next opened. This needs
    no write access on the remote (no checkpoint) and is safe to re-run.

    The main file is required; the siblings are best-effort (absent when the
    remote DB has already been checkpointed).
    """
    ok, msg = rsync_file(host, remote_path, local_path, on_line=on_line)
    if not ok:
        return ok, msg
    for suffix in ("-wal", "-shm"):
        sibling = local_path.parent / (local_path.name + suffix)
        # Clear any stale sibling from a previous pull so a since-checkpointed
        # remote (no WAL) does not leave us replaying an outdated log.
        if sibling.exists():
            sibling.unlink()
        s_ok, _ = rsync_file(host, remote_path + suffix, sibling, on_line=on_line)
        if not s_ok and sibling.exists():
            sibling.unlink()
    return True, msg


def merge_db_on_remote(
    host: str,
    spectro_cmd: str,
    workstation: str,
    snapshot: Path,
    *,
    dry_run: bool = False,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Merge a local catalog *snapshot* into *workstation*'s catalog on *host*.

    The push half of a two-way sync. Replacing the peer's DB file would clobber
    rows its jobs wrote meanwhile (and orphan its ``-wal``), so the snapshot is
    uploaded to a scratch dir and merged there by the peer's own
    ``spectro db sync`` — atomic and last-write-wins, like the pull. The scratch
    dir is removed afterwards whatever the outcome.

    Args:
        host: ssh host of the peer.
        spectro_cmd: Shell prefix running the spectro CLI on the peer.
        workstation: Peer workstation name; pinned via ``SPECTRO_WORKSTATION``
            so the peer merges into its own catalog, whatever its hostname says.
        snapshot: Single-file local catalog copy (see ``snapshot_db``).
        dry_run: Preview the merge on the peer without applying it.
        on_line: Optional callback for rsync progress and the peer's report.

    Returns:
        ``(ok, message)``; the message is the peer's sync report on success.
    """
    out, err, rc = ssh(host, "mktemp -d /tmp/spectro_sync_XXXXXX")
    remote_dir = out.strip()
    if rc != 0 or not remote_dir:
        return False, f"could not create scratch dir on {host}: {err.strip()}"
    remote_db = f"{remote_dir}/db.sqlite3"
    try:
        ok, msg = rsync(str(snapshot), f"{host}:{remote_db}", on_line=on_line)
        if not ok:
            return False, f"upload failed: {msg}"
        return _run_remote_sync(
            host, spectro_cmd, workstation, remote_db, dry_run, on_line
        )
    finally:
        ssh(host, f"rm -rf {shlex.quote(remote_dir)}")


def _run_remote_sync(
    host: str,
    spectro_cmd: str,
    workstation: str,
    remote_db: str,
    dry_run: bool,
    on_line: Callable[[str], None] | None,
) -> tuple[bool, str]:
    """Run ``spectro db sync --remote-db`` on *host*; see ``merge_db_on_remote``."""
    cmd = (
        f"SPECTRO_WORKSTATION={shlex.quote(workstation)} {spectro_cmd} "
        f"db sync --remote-db {shlex.quote(remote_db)}"
        + (" --dry-run" if dry_run else "")
    )
    out, err, rc = ssh(host, cmd, timeout=600)
    report, err = out.strip(), err.strip()
    if on_line is not None:
        for line in f"{report}\n{err}".splitlines():
            if line.strip():
                on_line(line)
    if rc != 0:
        return False, err or report or f"remote merge exited {rc}"
    return True, report


def rsync_dir(
    host: str,
    remote_dir: str,
    local_dir: Path,
    excludes: list[str] | None = None,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Rsync a remote directory (contents) into local_dir."""
    local_dir.mkdir(parents=True, exist_ok=True)
    src = f"{host}:{remote_dir.rstrip('/')}/"
    dst = str(local_dir).rstrip("/") + "/"
    extra: list[str] = []
    for pattern in excludes or []:
        extra += [f"--exclude={pattern}"]
    return rsync(src, dst, extra_args=extra, on_line=on_line)


def push_dir(
    host: str,
    local_dir: Path,
    remote_dir: str,
    excludes: list[str] | None = None,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Rsync a local directory (contents) up into ``host:remote_dir``.

    The mirror image of :func:`rsync_dir`. rsync creates ``remote_dir`` if it
    is missing. Trailing slashes make it copy *contents*, not nest the folder.
    """
    src = str(Path(local_dir)).rstrip("/") + "/"
    dst = f"{host}:{remote_dir.rstrip('/')}/"
    extra: list[str] = []
    for pattern in excludes or []:
        extra += [f"--exclude={pattern}"]
    return rsync(src, dst, extra_args=extra, on_line=on_line)
