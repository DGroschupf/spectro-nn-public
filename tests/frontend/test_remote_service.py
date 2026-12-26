"""``remote_service.ssh`` must degrade, not crash, when ssh cannot run."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from spectro_ui.services import remote_service


def test_missing_ssh_client_is_reported_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_binary(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError(2, "No such file or directory", "ssh")

    monkeypatch.setattr(remote_service.subprocess, "run", no_binary)

    out, err, rc = remote_service.ssh("cluster", "echo ok")

    assert (out, rc) == ("", remote_service.SSH_NOT_FOUND_RC)
    assert "not installed" in err
    assert remote_service.check_connection("cluster") is False
    assert remote_service.remote_path_exists("cluster", "/x") is False
    assert remote_service.list_remote_dir("cluster", "/x") == []


def test_a_hanging_connection_is_reported_as_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hangs(*_args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="ssh", timeout=kwargs["timeout"])

    monkeypatch.setattr(remote_service.subprocess, "run", hangs)

    out, err, rc = remote_service.ssh("cluster", "echo ok", timeout=3)

    assert (out, rc) == ("", remote_service.SSH_TIMEOUT_RC)
    assert "3s" in err


def _fake_transport(monkeypatch: pytest.MonkeyPatch, *, sync_rc: int = 0) -> list[str]:
    """Record ssh/rsync calls; the remote sync answers with *sync_rc*."""
    calls: list[str] = []

    def fake_ssh(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        calls.append(f"ssh {host} {cmd}")
        if cmd.startswith("mktemp"):
            return "/tmp/spectro_sync_abc\n", "", 0
        if "db sync" in cmd:
            return "applied 3 change(s)\n", "" if sync_rc == 0 else "boom", sync_rc
        return "", "", 0

    def fake_rsync(src: str, dst: str, **_kwargs: object) -> tuple[bool, str]:
        calls.append(f"rsync {src} {dst}")
        return True, "rsync ok"

    monkeypatch.setattr(remote_service, "ssh", fake_ssh)
    monkeypatch.setattr(remote_service, "rsync", fake_rsync)
    return calls


def test_merge_db_on_remote_uploads_merges_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _fake_transport(monkeypatch)
    snap = tmp_path / "db.sqlite3"

    ok, msg = remote_service.merge_db_on_remote(
        "core", "uv run spectro", "cluster", snap, dry_run=True
    )

    assert ok and msg == "applied 3 change(s)"
    assert calls[1] == f"rsync {snap} core:/tmp/spectro_sync_abc/db.sqlite3"
    assert calls[2] == (
        "ssh core SPECTRO_WORKSTATION=cluster uv run spectro db sync "
        "--remote-db /tmp/spectro_sync_abc/db.sqlite3 --dry-run"
    )
    assert calls[-1] == "ssh core rm -rf /tmp/spectro_sync_abc"


def test_merge_db_on_remote_reports_failure_and_still_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _fake_transport(monkeypatch, sync_rc=1)

    ok, msg = remote_service.merge_db_on_remote(
        "core", "spectro", "cluster", tmp_path / "db.sqlite3"
    )

    assert not ok and msg == "boom"
    assert calls[-1] == "ssh core rm -rf /tmp/spectro_sync_abc"


def test_rsync_forwards_a_progress_heartbeat_not_every_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text-mode Popen turns each ``\\r`` redraw into a line; keep the log readable."""
    out = [
        "sending incremental file list\n",
        "run/best_model.pt\n",
        *(f"  {i * 1000:,}  {i}%   10.00MB/s    0:00:10\n" for i in range(1, 100)),
        "  100,000 100%   10.00MB/s    0:00:10 (xfr#1, to-chk=0/1)\n",
    ]

    class FakeProc:
        stdout = iter(out)

        def wait(self, timeout: int) -> int:
            return 0

    monkeypatch.setattr(remote_service, "_progress_args", lambda: ["--progress"])
    monkeypatch.setattr(remote_service.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(remote_service.time, "monotonic", lambda: 1000.0)
    lines: list[str] = []

    ok, _ = remote_service.rsync("a", "b", on_line=lines.append)

    assert ok
    assert lines[:2] == ["sending incremental file list", "run/best_model.pt"]
    assert len(lines) == 4  # first redraw + the 100% line, not all 100
    assert "100%" in lines[-1]
