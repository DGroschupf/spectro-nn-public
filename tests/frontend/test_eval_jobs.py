"""eval_jobs: evaluations run as detached workers tracked in the jobs table."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from spectro_nn.core.preprocessing_version import (
    INFERENCE_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION_KEY,
)
from spectro_ui.services import compute_service, eval_jobs
from spectro_ui.services.eval_jobs import EVAL_KIND, EvalSpec

MODEL = "unet_test"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``mac`` workstation with one catalog model to record evaluations on."""
    base = tmp_path / "mac"
    checkpoint = base / "outputs" / "exp" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"\x00")
    config = tmp_path / "workstations.yaml"
    config.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(config))
    eval_jobs.open_catalog("mac").register_model(
        id=MODEL,
        checkpoint_path_relative="outputs/exp/checkpoints/best.pt",
        checkpoint_workstation="mac",
        config="{}",
        training_machine="mac",
        training_start_datetime="2026-01-01T00:00:00",
    )
    return base


class _FakeCli:
    """Records each ``spectro`` call; ``eval-preds`` writes a metrics JSON."""

    def __init__(self, rcs: dict[str, int] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.rcs = rcs or {}

    def __call__(self, args: list[str], workstation: str) -> int:
        assert workstation == "mac"
        self.calls.append(args)
        rc = self.rcs.get(args[0], 0)
        if args[0] == "eval-preds" and rc == 0:
            out = Path(args[args.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"ssim": 0.9, "dice": 0.8}), encoding="utf-8")
        return rc


def _evaluations(model: str = MODEL) -> list[dict]:
    return eval_jobs.open_catalog("mac").list_evaluations(model_ref=model)


# ---------------------------------------------------------------------------
# EvalSpec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        EvalSpec.for_model(MODEL, "/data/test", Path("/out"), "cuda", True),
        EvalSpec.for_model(MODEL, "/data/test", Path("/out"), "auto", False),
        EvalSpec(source="/preds", metrics_path=Path("/preds/metrics.json")),
        EvalSpec(source="/preds", metrics_path=Path("/m.json"), model_ref=MODEL),
        EvalSpec(source="/preds", metrics_path=Path("/m.json"), workers=3),
        EvalSpec(
            source="/preds",
            metrics_path=Path("/m.json"),
            model_ref=MODEL,
            config=Path("/run/checkpoints/config.json"),
        ),
    ],
)
def test_spec_round_trips_through_its_argv(spec: EvalSpec) -> None:
    assert EvalSpec.from_argv(spec.to_argv()) == spec


def test_model_eval_writes_in_the_training_time_layout() -> None:
    """metrics.json in the output dir, predictions one level below it."""
    spec = EvalSpec.for_model(MODEL, "/data/test", Path("/out"), "auto", False)

    assert spec.metrics_path == Path("/out/metrics.json")
    assert spec.output_dir == Path("/out")
    assert spec.npz_dir == Path("/out/test")


def test_absolute_anchors_typed_paths_to_the_ui_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker runs from the repo root; a relative path must not follow it."""
    (tmp_path / "preds").mkdir()
    monkeypatch.chdir(tmp_path)
    spec = EvalSpec(source="preds", metrics_path=Path("out/metrics.json"))

    absolute = spec.absolute()

    assert absolute.source == str((tmp_path / "preds").resolve())
    assert absolute.metrics_path == (tmp_path / "out" / "metrics.json").resolve()
    # Nothing there: may be a catalog alias, which `spectro infer` resolves.
    assert (
        EvalSpec(source="patient001_t24", metrics_path=Path("m.json")).absolute().source
        == "patient001_t24"
    )


def test_from_argv_rejects_a_foreign_argument_list() -> None:
    with pytest.raises(ValueError, match="not an eval job"):
        EvalSpec.from_argv(["+experiment=exp1"])


# ---------------------------------------------------------------------------
# Worker: run / main
# ---------------------------------------------------------------------------


def test_model_eval_infers_then_scores_then_records(ws: Path, tmp_path: Path) -> None:
    spec = EvalSpec.for_model(MODEL, "/data/test", tmp_path / "out", "cpu", False, 3)
    cli = _FakeCli()

    rc = eval_jobs.run(spec, "mac", cli=cli)

    assert rc == 0
    infer, score = cli.calls
    assert infer[0] == "infer"
    assert infer[infer.index("--output") + 1] == str(spec.npz_dir)
    assert infer[infer.index("--device") + 1] == "cpu"
    assert score[0] == "eval-preds"
    assert score[score.index("--folder-preds") + 1] == str(spec.npz_dir)
    assert score[score.index("--output") + 1] == str(spec.metrics_path)
    assert score[score.index("--workers") + 1] == "3"
    (recorded,) = _evaluations()
    assert recorded["metrics"] == {"ssim": 0.9, "dice": 0.8}
    assert recorded["evaled_files"] == [{"folder": "/data/test"}]


def test_scoring_uses_the_model_run_config(ws: Path, tmp_path: Path) -> None:
    """With a run config, eval-preds takes the keys and weights from it."""
    config = tmp_path / "config.json"
    spec = EvalSpec(
        source=str(tmp_path), metrics_path=tmp_path / "metrics.json", config=config
    )
    cli = _FakeCli()

    eval_jobs.run(spec, "mac", cli=cli)

    (score,) = cli.calls
    assert score[score.index("--config") + 1] == str(config)


def test_failed_inference_skips_metrics_and_record(ws: Path, tmp_path: Path) -> None:
    spec = EvalSpec.for_model(MODEL, "/data/test", tmp_path / "out", "cpu", False)
    cli = _FakeCli(rcs={"infer": 3})

    rc = eval_jobs.run(spec, "mac", cli=cli)

    assert rc == 3
    assert [c[0] for c in cli.calls] == ["infer"]
    assert _evaluations() == []


def test_predictions_without_a_model_are_scored_not_recorded(
    ws: Path, tmp_path: Path
) -> None:
    spec = EvalSpec(source=str(tmp_path), metrics_path=tmp_path / "metrics.json")
    cli = _FakeCli()

    rc = eval_jobs.run(spec, "mac", cli=cli)

    assert rc == 0
    assert [c[0] for c in cli.calls] == ["eval-preds"]
    assert spec.metrics_path.is_file()
    assert _evaluations() == []


def test_unknown_model_fails_after_writing_metrics(ws: Path, tmp_path: Path) -> None:
    """The metrics survive on disk; the job still reads as failed."""
    spec = EvalSpec(
        source=str(tmp_path), metrics_path=tmp_path / "m.json", model_ref="ghost"
    )

    rc = eval_jobs.run(spec, "mac", cli=_FakeCli())

    assert rc == 1
    assert spec.metrics_path.is_file()


@pytest.mark.parametrize(
    ("rcs", "state"), [({}, "COMPLETED"), ({"eval-preds": 2}, "FAILED")]
)
def test_main_stamps_the_final_state_on_its_job(
    ws: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rcs: dict[str, int],
    state: str,
) -> None:
    spec = EvalSpec(source=str(tmp_path), metrics_path=tmp_path / "m.json")
    job = eval_jobs.open_catalog("mac").register_job(workstation="mac", kind=EVAL_KIND)
    monkeypatch.setattr(compute_service, "run_cli", _FakeCli(rcs))

    eval_jobs.main(["--workstation", "mac", "--job-id", job["id"], *spec.to_argv()])

    assert eval_jobs.open_catalog("mac").get_job(job["id"])["last_state"] == state


# ---------------------------------------------------------------------------
# Page side: launch / list / busy / stop
# ---------------------------------------------------------------------------


def test_launch_registers_a_running_job_carrying_the_worker_pid(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    def fake_start(workstation: str, worker_args: list[str], log_path: Path) -> int:
        seen.update(workstation=workstation, args=worker_args, log=log_path)
        return 4242

    monkeypatch.setattr(compute_service, "start_eval_job", fake_start)
    spec = EvalSpec.for_model(MODEL, "/data/test", tmp_path / "out", "auto", False)

    job_id = eval_jobs.launch("mac", spec)

    job = eval_jobs.open_catalog("mac").get_job(job_id)
    assert job["kind"] == EVAL_KIND
    assert job["last_state"] == "RUNNING"
    assert job["notes"] == "pid=4242"
    assert job["overrides"] == spec.to_argv()
    assert job["output_dir"] == str(spec.output_dir.resolve())
    assert seen["args"] == ["--workstation", "mac", "--job-id", job_id, *spec.to_argv()]
    assert seen["log"].parent == spec.output_dir
    assert job["log_path"] == str(seen["log"])


def test_launch_marks_the_job_failed_when_the_spawn_fails(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_start(*_args: object) -> int:
        raise OSError("no python")

    monkeypatch.setattr(compute_service, "start_eval_job", broken_start)
    spec = EvalSpec(source=str(tmp_path), metrics_path=tmp_path / "m.json")

    with pytest.raises(OSError):
        eval_jobs.launch("mac", spec)

    (job,) = eval_jobs.list_jobs("mac")
    assert job.state == "failed"


def _job(
    tmp_path: Path, name: str, state: str, notes: str = "", workstation: str = "mac"
) -> str:
    spec = EvalSpec(source="/preds", metrics_path=tmp_path / name / "metrics.json")
    catalog = eval_jobs.open_catalog("mac")
    row = catalog.register_job(
        workstation=workstation, kind=EVAL_KIND, overrides=spec.to_argv()
    )
    catalog.update_job_state(row["id"], state, notes=notes)
    return row["id"]


def test_list_jobs_derives_each_state(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final states are trusted; an open one runs only while its worker lives."""
    live = {101: True, 102: True, 103: False}
    workers = {101}
    monkeypatch.setattr(
        compute_service, "pid_running", lambda pid: live.get(pid, False)
    )
    monkeypatch.setattr(
        compute_service, "cmdline_contains", lambda pid, _needle: pid in workers
    )
    ids = {
        "done": _job(tmp_path, "a", "COMPLETED", "pid=103"),
        "failed": _job(tmp_path, "b", "FAILED", "pid=103"),
        "running": _job(tmp_path, "c", "RUNNING", "pid=101"),
        "reused": _job(tmp_path, "d", "RUNNING", "pid=102"),
        "dead": _job(tmp_path, "e", "RUNNING", "pid=103"),
    }
    _job(tmp_path, "peer", "RUNNING", "pid=101", workstation="cluster")
    eval_jobs.open_catalog("mac").register_job(workstation="mac", kind="train (local)")

    states = {j.id: j.state for j in eval_jobs.list_jobs("mac")}

    assert states == {
        ids["done"]: "done",
        ids["failed"]: "failed",
        ids["running"]: "running",
        ids["reused"]: "stopped",
        ids["dead"]: "stopped",
    }


def _listed(
    job_id: str, state: str, spec: EvalSpec, pid: int | None = 7
) -> eval_jobs.EvalJob:
    return eval_jobs.EvalJob(
        id=job_id, spec=spec, state=state, pid=pid, started="", log_path=None
    )


def test_busy_names_the_running_job_on_the_same_output_dir(tmp_path: Path) -> None:
    spec = EvalSpec(source="/p", metrics_path=tmp_path / "out" / "metrics.json")
    other = EvalSpec(source="/p", metrics_path=tmp_path / "other" / "metrics.json")
    jobs = [
        _listed("finished", "done", spec),
        _listed("elsewhere", "running", other),
        _listed("clash", "running", spec),
    ]

    clash = eval_jobs.busy(jobs, spec)

    assert clash is not None and clash.id == "clash"
    assert eval_jobs.busy(jobs[:2], spec) is None


def test_stop_signals_the_process_group_and_marks_the_job(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signalled: list[int] = []
    monkeypatch.setattr(
        compute_service, "stop_process_group", lambda pid: signalled.append(pid) or True
    )
    job_id = _job(tmp_path, "a", "RUNNING", "pid=55")
    spec = EvalSpec(source="/preds", metrics_path=tmp_path / "a" / "metrics.json")

    assert eval_jobs.stop("mac", _listed(job_id, "running", spec, pid=55))

    assert signalled == [55]
    assert eval_jobs.open_catalog("mac").get_job(job_id)["last_state"] == "STOPPED"
    assert not eval_jobs.stop("mac", _listed(job_id, "stopped", spec, pid=55))


# ---------------------------------------------------------------------------
# End to end: the real worker, detached, with nobody reading its output
# ---------------------------------------------------------------------------


def _prediction_npz(path: Path) -> None:
    """A body with a kidney block and a lesion; the prediction equals the target."""
    shape = (8, 8, 8)
    target = np.full(shape, 1.0, dtype=np.float32)
    target[0:3, 0:3, 0:3] = 4.0
    target[5:7, 5:7, 5:7] = 6.0
    seg = np.zeros(shape, dtype=np.int16)
    seg[0:3, 0:3, 0:3] = 2  # TotalSegmentator kidney label
    lesion_map = np.zeros(shape, dtype=np.int16)
    lesion_map[0:3, 0:3, 0:3] = 1
    lesion_map[5:7, 5:7, 5:7] = 3
    np.savez(
        path,
        inference=target.copy(),
        target=target,
        segmentation=seg,
        segmentation_body=np.ones(shape, dtype=np.uint8),
        lesion_maps=lesion_map,
        recon_noisy_act_conc=target * 0.5,
        **{PREPROCESSING_VERSION_KEY: np.array(INFERENCE_PREPROCESSING_VERSION)},
    )


@pytest.mark.slow
def test_detached_worker_scores_and_records_on_its_own(
    ws: Path, tmp_path: Path
) -> None:
    preds = tmp_path / "preds"
    preds.mkdir()
    for name in ("pat001", "pat002"):
        _prediction_npz(preds / f"{name}_pred.npz")
    spec = EvalSpec(
        source=str(preds),
        metrics_path=tmp_path / "out" / "metrics.json",
        model_ref=MODEL,
    )

    job_id = eval_jobs.launch("mac", spec)
    deadline = time.monotonic() + 180
    while True:
        (job,) = [j for j in eval_jobs.list_jobs("mac") if j.id == job_id]
        if not job.running or time.monotonic() > deadline:
            break
        time.sleep(0.5)

    log = job.log_path.read_text(encoding="utf-8") if job.log_path else ""
    assert job.state == "done", log
    assert eval_jobs.read_metrics(spec) is not None
    assert len(_evaluations()) == 1
    assert "== metrics:" in log
    assert "== completed (exit 0)" in log
