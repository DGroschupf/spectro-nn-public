#!/usr/bin/env python
"""Register a finished training run in the catalog after the fact.

The SQLite tracking adapter buffers a run in memory and writes it to the
catalog once, when training ends. If that single write fails — on the cluster
the catalog sits on NFS, and several jobs finishing near each other have hit
``sqlite3.OperationalError: locking protocol`` — the run trains and saves its
checkpoints normally but never appears in ``spectro db list-models``, so a
catalog sync to another machine cannot carry it either. The run log then has::

    sqlite tracking: failed to register model '<id>': locking protocol

A run on current code saved its row as ``catalog_pending.json`` in the run
directory before the write; when that file is there, this script writes it
as it is (loss components included) and removes it. The next run that
registers from the same outputs folder does the same on its own, so the
script is only needed when no such run follows.

Otherwise (runs that predate the file) it rebuilds the model row from what
the run left on disk and writes it the way the trainer would have:

* ``config``: the trainer's own flat parameter dict, built from
  ``checkpoints/config.json`` by the same function, plus the normalization
  stats and the phase / best-epoch tags;
* ``metrics``: the last training epoch (``grokking_trace.jsonl``) and the
  last validation pass (``validation_trace.jsonl``);
* ``training_losses``: one entry per epoch and per validation pass;
* start / end: the first line of ``run.log`` and its failed-registration line
  (UTC, as the log writes it);
* checkpoint: ``final_model.pt`` (the best weights, reloaded at the end), as
  the trainer logs it.

The per-epoch loss components the live run tracked are not on disk and are
missing from ``training_losses``; everything the Models page and a sync need is
there. Writes retry with back-off on SQLite lock errors.

Usage (inside the cluster container, repo root, ``SPECTRO_WORKSTATION=cluster``):
    python scripts/register_finished_run.py RUN_DIR [RUN_DIR ...] --dry-run
    python scripts/register_finished_run.py outputs/hydra-run/exp1-v7d2-v8c2-safe-48h
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from spectro_db.io.paths import current_workstation
from spectro_nn.adapters.sqlite_catalog_adapter import SqliteCatalogAdapter
from spectro_nn.adapters.sqlite_tracking_adapter import (
    PENDING_RECORD_NAME,
    read_pending_record,
)
from spectro_nn.application.inference import load_config
from spectro_nn.application.trainer_artifacts import RunArtifactsMixin

_LOG_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})")
_FAILED_LINE = "sqlite tracking: failed to register model"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _log_times(run_log: Path) -> tuple[str, str | None]:
    """ISO start (first stamped line) and end (failed-registration line), UTC."""
    start, end = None, None
    for line in run_log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _LOG_STAMP.match(line)
        if not match:
            continue
        stamp = f"{match.group(1)}T{match.group(2)}+00:00"
        start = start or stamp
        if _FAILED_LINE in line:
            end = stamp
    if start is None:
        msg = f"{run_log}: no timestamped line"
        raise ValueError(msg)
    return start, end


def _params(run_dir: Path, epochs: list[dict], passes: list[dict]) -> dict[str, Any]:
    config = load_config(run_dir, None)
    # The builder reads nothing from ``self``; call it with the run's config.
    params: dict[str, Any] = RunArtifactsMixin._build_tracking_params(None, config)  # type: ignore[arg-type]
    stats_file = run_dir / config.input_normalization.stats_filename
    if stats_file.is_file():
        stats = (yaml.safe_load(stats_file.read_text()) or {}).get("stats", {})
        params.update({f"norm_{k}": v for k, v in stats.items()})
    params.update(
        {
            "tag.phase.active": "train",
            "tag.phase.train.epoch_offset": "0",
            "tag.phase.train.epochs": str(config.training.num_epochs),
        }
    )
    scored = [p for p in passes if p.get("selection_smoothed") is not None]
    if scored:
        best = min(scored, key=lambda p: p["selection_smoothed"])
        params["tag.best.train.epoch"] = str(best["step"])
        params["tag.best.train.prune_metric"] = f"{best['selection_smoothed']:.6f}"
    if epochs:
        params["tag.phase.train.final_epoch_loss"] = f"{epochs[-1]['train_loss']:.8f}"
    return params


def _metrics_and_losses(
    epochs: list[dict], passes: list[dict]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    metrics: dict[str, float] = {}
    losses: list[dict[str, Any]] = []
    for row in epochs:
        entry = {
            "train/epoch_loss": row["train_loss"],
            "train/learning_rate": row["lr"],
        }
        losses.append({"step": row["step"], **entry})
        metrics.update(entry)
    for row in passes:
        values = {k: v for k, v in row["metrics"].items() if isinstance(v, int | float)}
        losses.append({"step": row["step"], **values})
        metrics.update(values)
    return metrics, losses


def _rebuilt_record(run_dir: Path) -> dict[str, Any]:
    """The model row rebuilt from config, traces and run log."""
    checkpoints = run_dir / "checkpoints"
    checkpoint = checkpoints / "final_model.pt"
    if not checkpoint.is_file():
        msg = f"{checkpoint} missing — the run did not finish"
        raise FileNotFoundError(msg)
    epochs = _read_jsonl(checkpoints / "grokking_trace.jsonl")
    passes = _read_jsonl(checkpoints / "validation_trace.jsonl")
    started, ended = _log_times(run_dir / "run.log")
    params = _params(run_dir, epochs, passes)
    metrics, losses = _metrics_and_losses(epochs, passes)
    return {
        "model_id": run_dir.name,
        "checkpoint_path": checkpoint,
        "config_yaml": json.dumps(params, default=str),
        "training_machine": current_workstation(),
        "started_at": started,
        "ended_at": ended,
        "metrics": metrics or None,
        "training_losses": losses or None,
        "alias": run_dir.name,
    }


def register(run_dir: Path, *, dry_run: bool, retries: int) -> None:
    """Write one run's model row, from its pending record if it left one."""
    pending = run_dir / PENDING_RECORD_NAME
    if pending.is_file():
        record, source = read_pending_record(pending), "pending record"
    else:
        record, source = _rebuilt_record(run_dir), "rebuilt"
    params = json.loads(record["config_yaml"])
    print(
        f"{record['model_id']} ({source}): {len(params)} params, "
        f"{len(record['metrics'] or {})} metrics, "
        f"{len(record['training_losses'] or [])} loss entries, "
        f"{record['started_at']} -> {record['ended_at']}, "
        f"best epoch {params.get('tag.best.train.epoch')}"
    )
    if dry_run:
        return
    for attempt in range(1, retries + 1):
        try:
            # A fresh connection per attempt: a "locking protocol" error can
            # leave the old one unusable.
            SqliteCatalogAdapter().register_trained_model(**record)
        except sqlite3.OperationalError as exc:
            if attempt == retries:
                raise
            wait = 2.0 * attempt
            print(f"  {exc} — retry {attempt}/{retries - 1} in {wait:.0f} s")
            time.sleep(wait)
        else:
            print(f"  registered '{record['model_id']}'")
            pending.unlink(missing_ok=True)
            return


def main(argv: list[str]) -> int:
    """Register every run dir given on the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument(
        "--dry-run", action="store_true", help="Build and print; write nothing."
    )
    ap.add_argument(
        "--retries", type=int, default=6, help="Attempts on SQLite lock errors."
    )
    args = ap.parse_args(argv)
    for run_dir in args.run_dirs:
        register(run_dir.resolve(), dry_run=args.dry_run, retries=args.retries)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
