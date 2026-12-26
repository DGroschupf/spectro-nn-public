"""compute_service builds the right CLI commands / env (no real subprocess)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import psutil
import pytest

from spectro_ui.services import compute_service


class _FakeProc:
    def __init__(self, lines: list[str], rc: int = 0) -> None:
        self.stdout = iter(lines)
        self._rc = rc

    def wait(self, timeout: int | None = None) -> int:
        return self._rc


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {}

    def fake_popen(cmd, *, cwd, env, **_kw: object):  # noqa: ANN001, ANN202
        seen["cmd"] = cmd
        seen["cwd"] = cwd
        seen["env"] = env
        return _FakeProc(["line-1", "line-2"])

    monkeypatch.setattr(compute_service.subprocess, "Popen", fake_popen)
    return seen


def test_run_inference_command(capture: dict) -> None:
    lines: list[str] = []
    rc = compute_service.run_inference(
        "nuk", "exp1-l1", "patient1", Path("/out"), "auto", False, lines.append
    )
    assert rc == 0
    assert lines == ["line-1", "line-2"]
    cmd = capture["cmd"]
    assert cmd[1:3] == ["-m", "spectro_nn.main"]
    assert cmd[3] == "infer"
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "exp1-l1"
    assert cmd[cmd.index("--input") + 1] == "patient1"
    assert cmd[cmd.index("--output") + 1] == "/out"
    assert capture["env"]["SPECTRO_WORKSTATION"] == "nuk"
    assert str(compute_service.REPO_ROOT / "src") in capture["env"]["PYTHONPATH"]


def test_run_eval_preds_command(capture: dict) -> None:
    compute_service.run_eval_preds(
        "mac", Path("/preds"), Path("/preds/metrics.json"), lambda _l: None
    )
    cmd = capture["cmd"]
    assert cmd[3] == "eval-preds"
    assert cmd[cmd.index("--folder-preds") + 1] == "/preds"
    assert cmd[cmd.index("--output") + 1] == "/preds/metrics.json"
    # The CLI sizes its own process pool; the numbers do not depend on it.
    assert cmd[cmd.index("--workers") + 1] == "0"
    assert capture["env"]["SPECTRO_WORKSTATION"] == "mac"


def test_nonzero_exit_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        compute_service.subprocess,
        "Popen",
        lambda *a, **k: _FakeProc([], rc=2),
    )
    rc = compute_service.run_inference(
        "mac", "m", "i", Path("/o"), "cpu", False, lambda _l: None
    )
    assert rc == 2


def test_run_inference_batch_calls_each_pair_with_its_own_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_popen(cmd, *, cwd, env, **_kw: object):  # noqa: ANN001, ANN202
        calls.append(cmd)
        return _FakeProc([])

    monkeypatch.setattr(compute_service.subprocess, "Popen", fake_popen)
    lines: list[str] = []
    rc = compute_service.run_inference_batch(
        "mac",
        [("modelA", "/in/t24.npz"), ("modelB", "/in/t48.npz")],
        Path("/out"),
        "auto",
        False,
        lines.append,
    )

    assert rc == 0
    assert [c[c.index("--model") + 1] for c in calls] == ["modelA", "modelB"]
    assert [c[c.index("--input") + 1] for c in calls] == ["/in/t24.npz", "/in/t48.npz"]
    assert "== t24.npz (model=modelA) ==" in lines
    assert "== t48.npz (model=modelB) ==" in lines


def test_run_inference_batch_runs_every_pair_and_reports_first_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rcs = iter([2, 0])
    calls: list[object] = []

    def fake_popen(cmd, *, cwd, env, **_kw: object):  # noqa: ANN001, ANN202
        calls.append(cmd)
        return _FakeProc([], rc=next(rcs))

    monkeypatch.setattr(compute_service.subprocess, "Popen", fake_popen)
    rc = compute_service.run_inference_batch(
        "mac",
        [("m1", "/in/a.npz"), ("m2", "/in/b.npz")],
        Path("/out"),
        "cpu",
        False,
        lambda _l: None,
    )

    assert rc == 2
    assert len(calls) == 2  # both pairs ran despite the first failing


def test_run_inference_batch_stops_early_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def fake_popen(cmd, *, cwd, env, **_kw: object):  # noqa: ANN001, ANN202
        calls.append(cmd)
        return _FakeProc([])

    monkeypatch.setattr(compute_service.subprocess, "Popen", fake_popen)
    cancel = threading.Event()
    cancel.set()

    rc = compute_service.run_inference_batch(
        "mac",
        [("m1", "/in/a.npz"), ("m2", "/in/b.npz")],
        Path("/out"),
        "cpu",
        False,
        lambda _l: None,
        cancel_event=cancel,
    )

    assert rc == 0
    assert calls == []  # cancelled before the first pair ever launched


def test_run_inference_populates_proc_holder(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _FakeProc(["line-1"])
    monkeypatch.setattr(compute_service.subprocess, "Popen", lambda *a, **k: proc)
    holder: dict = {"proc": None}

    compute_service.run_inference(
        "mac", "m", "i", Path("/o"), "cpu", False, lambda _l: None, proc_holder=holder
    )

    assert holder["proc"] is proc


class _FakeRunningProc:
    def __init__(self) -> None:
        self.terminated = False

    def poll(self) -> int | None:
        return None if not self.terminated else 0

    def terminate(self) -> None:
        self.terminated = True


def test_terminate_proc_holder_terminates_live_process() -> None:
    proc = _FakeRunningProc()
    holder = {"proc": proc}

    assert compute_service.terminate_proc_holder(holder) is True
    assert proc.terminated is True


def test_terminate_proc_holder_false_when_already_finished() -> None:
    proc = _FakeRunningProc()
    proc.terminated = True  # poll() now returns 0, i.e. already exited
    holder = {"proc": proc}

    assert compute_service.terminate_proc_holder(holder) is False


def test_terminate_proc_holder_false_when_nothing_running() -> None:
    assert compute_service.terminate_proc_holder({"proc": None}) is False


def test_start_eval_job_spawns_the_worker_detached_into_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    class _Spawned:
        pid = 777

    def fake_popen(cmd, **kwargs: object):  # noqa: ANN001, ANN202
        seen.update(cmd=cmd, **kwargs)
        return _Spawned()

    monkeypatch.setattr(compute_service.subprocess, "Popen", fake_popen)
    log = tmp_path / "out" / "eval.log"

    pid = compute_service.start_eval_job("nuk", ["--job-id", "j1"], log)

    assert pid == 777
    assert seen["cmd"][1:] == [
        "-m",
        compute_service.EVAL_WORKER_MODULE,
        "--job-id",
        "j1",
    ]
    assert seen["start_new_session"] is True
    assert seen["stdin"] is compute_service.subprocess.DEVNULL
    assert seen["env"]["SPECTRO_WORKSTATION"] == "nuk"
    # eval-preds prints without flushing; buffered, the log would lag behind.
    assert seen["env"]["PYTHONUNBUFFERED"] == "1"
    assert log.is_file()


def test_stop_process_group_takes_the_worker_child_down_too(tmp_path: Path) -> None:
    """A worker waiting on a CLI step: SIGTERM must reach both processes."""
    child_pid_file = tmp_path / "child.pid"
    worker = subprocess.Popen(
        ["sh", "-c", f"sleep 30 & echo $! > {child_pid_file}; wait"],
        start_new_session=True,
    )
    deadline = time.monotonic() + 5
    while not (child_pid_file.exists() and child_pid_file.read_text().strip()):
        assert time.monotonic() < deadline, "worker never started its child"
        time.sleep(0.05)
    child = psutil.Process(int(child_pid_file.read_text()))

    assert compute_service.stop_process_group(worker.pid) is True

    worker.wait(timeout=5)
    child.wait(timeout=5)  # raises TimeoutExpired if the child outlived the stop
    assert not compute_service.pid_running(child.pid)


def test_stop_process_group_false_once_the_process_is_gone() -> None:
    gone = subprocess.Popen(["true"], start_new_session=True)
    gone.wait(timeout=5)

    assert compute_service.stop_process_group(gone.pid) is False


def test_cmdline_contains_matches_only_the_process_own_command() -> None:
    me = os.getpid()

    assert compute_service.cmdline_contains(me, "pytest")
    assert not compute_service.cmdline_contains(me, "spectro_ui.services.eval_jobs")
