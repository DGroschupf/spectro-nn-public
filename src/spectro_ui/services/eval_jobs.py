"""Evaluations that outlive the page: a detached worker and its catalog rows.

An evaluation used to stream inside the Streamlit script run. Switching page
or starting a second one reran the script and abandoned the stream: the CLI
process lost its reader (and stalled for good once its pipe buffer filled),
the metrics step and the catalog record never ran, and nothing listed the job
again.

Now the page registers a ``jobs`` row (kind :data:`EVAL_KIND`) and spawns this
module detached — ``python -m spectro_ui.services.eval_jobs``, via
:func:`compute_service.start_eval_job`. The worker's stdout is the job's log
file, handed straight to each CLI step; it records the evaluation and stamps
its own final state. Any page, in any tab, can then list the run, follow its
log and stop it — the same contract as a detached training run.

Nothing here calls Streamlit: the worker runs outside any Streamlit runtime,
where the cached ``catalog_service`` helpers print warnings into the log —
hence :func:`open_catalog` talking to ``spectro_db`` directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from spectro_db.io.paths import WorkstationRegistry
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_ui.config import METRICS_JSON_NAME
from spectro_ui.services import compute_service

EVAL_KIND = "eval (local)"
"""``jobs.kind`` of an evaluation launched from the Evaluate page."""

_FINAL_STATES = {"COMPLETED": "done", "FAILED": "failed"}
"""Catalog states only the worker writes, mapped to the page's labels."""

CliRunner = Callable[[list[str], str], int]
"""``(spectro args, workstation) -> exit code`` — injectable for tests."""


@dataclass(frozen=True)
class EvalSpec:
    """What one evaluation scores and where it writes.

    With ``infer`` set, ``source`` is a folder of test NPZs the model runs over
    first; otherwise it is a folder of prediction NPZs to score as they are.
    ``model_ref`` is the catalog model the result is recorded against —
    optional only without ``infer``, where the metrics are then just written.
    ``workers`` is the ``eval-preds`` process count (``0`` = auto).
    ``config`` is the scored model's run ``config.json`` — its target/input
    keys and objective weights; ``None`` leaves ``eval-preds`` to guess them.
    """

    source: str
    metrics_path: Path
    model_ref: str | None = None
    infer: bool = False
    device: str = "auto"
    rescale: bool = False
    workers: int = 0
    config: Path | None = None

    @classmethod
    def for_model(
        cls,
        model_ref: str,
        test_dir: str,
        output_dir: Path,
        device: str,
        rescale: bool,
        workers: int = 0,
        config: Path | None = None,
    ) -> EvalSpec:
        """Inference over *test_dir*, then metrics — all under *output_dir*."""
        return cls(
            config=config,
            source=test_dir,
            metrics_path=Path(output_dir) / METRICS_JSON_NAME,
            model_ref=model_ref,
            infer=True,
            device=device,
            rescale=rescale,
            workers=workers,
        )

    def absolute(self) -> EvalSpec:
        """This spec with its paths made absolute against the current directory.

        The worker and its CLI steps run from the repo root
        (``compute_service._cwd``), not from wherever the UI was started, so a
        relative path typed into the page would point somewhere else. A
        ``source`` that does not exist stays as typed: ``spectro infer`` also
        takes a catalog alias.
        """
        source = Path(self.source).expanduser()
        return replace(
            self,
            source=str(source.resolve()) if source.exists() else self.source,
            metrics_path=self.metrics_path.expanduser().resolve(),
            config=self.config.expanduser().resolve() if self.config else None,
        )

    @property
    def output_dir(self) -> Path:
        """The directory this evaluation writes into (holds the metrics JSON)."""
        return self.metrics_path.parent

    @property
    def npz_dir(self) -> Path:
        """Where inference writes its predictions.

        One level below ``metrics.json``, like training-time evaluation
        (``checkpoints/evaluation/test/test/*.npz`` — the inner ``test`` is the
        source split, see ``Evaluator._save_inference_npz``).
        ``download_service.INFERENCE_NPZ_SUBPATH`` and ``volume_service`` rely
        on that exact layout for remote listing and download.
        """
        return self.output_dir / "test"

    def to_argv(self) -> list[str]:
        """Worker arguments; also stored as the job's ``overrides``."""
        argv = ["--source", self.source, "--metrics", str(self.metrics_path)]
        argv += ["--workers", str(self.workers)]
        if self.config is not None:
            argv += ["--config", str(self.config)]
        if self.model_ref:
            argv += ["--model", self.model_ref]
        if self.infer:
            argv += ["--infer", "--device", self.device]
            if self.rescale:
                argv.append("--rescale")
        return argv

    @classmethod
    def from_argv(cls, argv: list[str]) -> EvalSpec:
        """Inverse of :meth:`to_argv`. Raises ``ValueError`` on a bad list."""
        try:
            args, _ = _spec_parser().parse_known_args(argv)
        except (argparse.ArgumentError, SystemExit) as exc:
            raise ValueError(f"not an eval job argument list: {argv}") from exc
        return cls._from_namespace(args)

    @classmethod
    def _from_namespace(cls, args: argparse.Namespace) -> EvalSpec:
        return cls(
            source=args.source,
            metrics_path=Path(args.metrics),
            model_ref=args.model,
            infer=args.infer,
            device=args.device,
            rescale=args.rescale,
            workers=args.workers,
            config=Path(args.config) if args.config else None,
        )


@dataclass(frozen=True)
class EvalJob:
    """One launched evaluation, as the page lists it."""

    id: str
    spec: EvalSpec
    state: str
    """``running``, ``done``, ``failed`` or ``stopped`` (killed, or the
    process vanished before it could record an outcome)."""
    pid: int | None
    started: str
    log_path: Path | None

    @property
    def running(self) -> bool:
        """Whether the worker process is still alive."""
        return self.state == "running"


def _spec_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--source", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--model")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rescale", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--config")
    return parser


def _worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m {compute_service.EVAL_WORKER_MODULE}",
        description="Run one Evaluate-page evaluation (started by the UI).",
        parents=[_spec_parser()],
    )
    parser.add_argument("--workstation", required=True)
    parser.add_argument("--job-id", required=True)
    return parser


def open_catalog(workstation: str) -> Catalog:
    """Fresh catalog connection — ``catalog_service.open_catalog`` sans Streamlit."""
    base = WorkstationRegistry.load().base_dir(workstation)
    return Catalog(connect(default_db_path(base)), machine=workstation)


# ---------------------------------------------------------------------------
# Page side: launch, list, stop
# ---------------------------------------------------------------------------


def launch(workstation: str, spec: EvalSpec) -> str:
    """Register the job, spawn its worker detached, record the PID. Job id."""
    spec = spec.absolute()
    log_path = spec.output_dir / f"eval_{time.strftime('%Y%m%d-%H%M%S')}.log"
    catalog = open_catalog(workstation)
    row = catalog.register_job(
        workstation=workstation,
        kind=EVAL_KIND,
        experiment_preset=spec.model_ref,
        overrides=spec.to_argv(),
        output_dir=str(spec.output_dir),
        log_path=str(log_path),
    )
    worker_args = ["--workstation", workstation, "--job-id", row["id"]]
    try:
        pid = compute_service.start_eval_job(
            workstation, [*worker_args, *spec.to_argv()], log_path
        )
    except OSError as exc:
        catalog.update_job_state(row["id"], "FAILED", notes=f"spawn failed: {exc}")
        raise
    # Lands long before the worker can write its final state: that takes an
    # interpreter start, imports and at least one CLI run.
    catalog.update_job_state(row["id"], "RUNNING", notes=f"pid={pid}")
    return row["id"]


def list_jobs(workstation: str) -> list[EvalJob]:
    """Evaluations launched on *workstation*, newest first."""
    jobs = []
    for row in open_catalog(workstation).list_jobs(workstation=workstation):
        if row.get("kind") != EVAL_KIND:
            continue
        try:
            spec = EvalSpec.from_argv(list(row.get("overrides") or []))
        except ValueError:
            continue
        state, pid = _state(row)
        log_path = row.get("log_path")
        jobs.append(
            EvalJob(
                id=str(row["id"]),
                spec=spec,
                state=state,
                pid=pid,
                started=str(row.get("submitted_at") or "")[:16].replace("T", " "),
                log_path=Path(log_path) if log_path else None,
            )
        )
    return jobs


def busy(jobs: list[EvalJob], spec: EvalSpec) -> EvalJob | None:
    """A running job already writing into *spec*'s output dir, if any."""
    target = spec.absolute().output_dir
    return next(
        (j for j in jobs if j.running and j.spec.output_dir.resolve() == target),
        None,
    )


def stop(workstation: str, job: EvalJob) -> bool:
    """SIGTERM the worker and the CLI step under it; mark the job STOPPED."""
    if not job.running or job.pid is None:
        return False
    stopped = compute_service.stop_process_group(job.pid)
    open_catalog(workstation).update_job_state(job.id, "STOPPED")
    return stopped


def read_metrics(spec: EvalSpec) -> dict | None:
    """The metrics JSON *spec* wrote, or ``None`` if missing or unreadable."""
    try:
        data = json.loads(spec.metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _state(row: dict) -> tuple[str, int | None]:
    """Page label and PID of one job row.

    A final state is trusted as written — only the worker writes it. Anything
    else is running only while the PID is alive *and* still the worker (a PID
    is reused once its process is gone); otherwise the worker was killed or
    died before it could record an outcome.
    """
    pid = _pid_of(str(row.get("notes") or ""))
    final = _FINAL_STATES.get(str(row.get("last_state") or "").upper())
    if final is not None:
        return final, pid
    alive = (
        pid is not None
        and compute_service.pid_running(pid)
        and compute_service.cmdline_contains(pid, compute_service.EVAL_WORKER_MODULE)
    )
    return ("running" if alive else "stopped"), pid


def _pid_of(notes: str) -> int | None:
    """PID recorded in a job's notes (``pid=<n>``) when it was launched here."""
    if "pid=" not in notes:
        return None
    tail = notes.rsplit("pid=", maxsplit=1)[-1].split(";", maxsplit=1)[0].strip()
    return int(tail) if tail.isdigit() else None


# ---------------------------------------------------------------------------
# Worker side: python -m spectro_ui.services.eval_jobs
# ---------------------------------------------------------------------------


def _say(message: str) -> None:
    # Flushed: the CLI steps write to the same file through their own handle.
    print(message, flush=True)


def run(spec: EvalSpec, workstation: str, *, cli: CliRunner | None = None) -> int:
    """The evaluation itself: optional inference, metrics, catalog record."""
    cli = cli or compute_service.run_cli
    folder = Path(spec.source)
    if spec.infer:
        if not spec.model_ref:
            _say("Inference needs a model (--model).")
            return 2
        _say(f"== inference: {spec.model_ref} on {spec.source} -> {spec.npz_dir}")
        args = compute_service.infer_args(
            spec.model_ref, spec.source, spec.npz_dir, spec.device, spec.rescale
        )
        rc = cli(args, workstation)
        if rc != 0:
            return rc
        folder = spec.npz_dir
    _say(f"== metrics: {folder} -> {spec.metrics_path}")
    args = compute_service.eval_preds_args(
        folder, spec.metrics_path, spec.workers, spec.config
    )
    rc = cli(args, workstation)
    if rc != 0:
        return rc
    if not spec.model_ref:
        _say("No model linked — metrics written, not recorded in the catalog.")
        return 0
    return _record(spec, spec.model_ref, workstation)


def _record(spec: EvalSpec, model_ref: str, workstation: str) -> int:
    """Store *spec*'s metrics JSON as an evaluation of *model_ref*."""
    metrics = read_metrics(spec)
    if metrics is None:
        _say(f"Could not read metrics JSON {spec.metrics_path}.")
        return 1
    notes = f"test-set eval → {spec.output_dir}" if spec.infer else ""
    try:
        row = open_catalog(workstation).register_evaluation(
            model_ref=model_ref,
            metrics=metrics,
            evaled_files=[{"folder": spec.source}],
            notes=notes,
        )
    except Exception as exc:  # noqa: BLE001 - reported in the log, job marked failed
        _say(f"Metrics written to {spec.metrics_path} but not recorded: {exc}")
        return 1
    _say(f"Recorded evaluation {row['id']} for '{model_ref}' (Catalog → Evaluations).")
    return 0


def _finish(workstation: str, job_id: str, rc: int) -> None:
    """Stamp the job's final state; a catalog hiccup must not hide the result."""
    state = "COMPLETED" if rc == 0 else "FAILED"
    try:
        open_catalog(workstation).update_job_state(job_id, state)
    except Exception as exc:  # noqa: BLE001 - the log still carries the outcome
        _say(f"Could not mark job {job_id} {state}: {exc}")
    _say(f"== {state.lower()} (exit {rc})")


def main(argv: list[str] | None = None) -> int:
    """Worker entry point — run the evaluation, then record how it ended."""
    args = _worker_parser().parse_args(argv)
    spec = EvalSpec._from_namespace(args)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    _say(f"== eval job {args.job_id} · pid {os.getpid()} · {started}")
    try:
        rc = run(spec, args.workstation)
    except Exception:  # noqa: BLE001 - the traceback belongs in the job log
        traceback.print_exc()
        sys.stderr.flush()
        rc = 1
    _finish(args.workstation, args.job_id, rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
