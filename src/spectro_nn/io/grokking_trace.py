"""Reading the per-epoch grokking trace the trainer appends.

``core.grokking`` deliberately knows nothing about storage — it takes plain
mappings — so the JSON-lines format lives here, with the two readers that
need it: the ``spectro grok`` command and the Streamlit page.

Tolerance is the whole job. The trace is appended while training runs, so a
reader will routinely catch it mid-write: the last line can be half a record,
and on a crashed run it stays that way forever. A diagnostic that raises on a
torn final line is a diagnostic that is unavailable exactly when someone is
trying to work out why a run died, so a line that will not parse is dropped
with a debug note and the rest is returned.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from spectro_nn.core.grokking import GrokkingTrace

logger = logging.getLogger(__name__)

TRACE_NAME = "grokking_trace.jsonl"
"""Per-epoch diagnostic sidecar the trainer writes beside the checkpoints.

Defined here, torch-free, because ``spectro grok`` and the Streamlit grokking
page read it and may not import the trainer."""


def trace_path(run_dir: Path) -> Path:
    """Where the trace lives for a run, given its output directory.

    Accepts either the run directory or its ``checkpoints`` subdirectory, so
    a path pasted from a log or a file browser works either way.
    """
    run_dir = Path(run_dir)
    if run_dir.name == "checkpoints":
        return run_dir / TRACE_NAME
    return run_dir / "checkpoints" / TRACE_NAME


def read_records(path: Path) -> list[dict[str, Any]]:
    """Parse the trace into records, skipping anything unreadable.

    Raises ``FileNotFoundError`` when the file is absent — that is a different
    situation from a corrupt one (an older run, or a run that has not reached
    its first epoch) and the caller says so differently.
    """
    path = Path(path)
    records: list[dict[str, Any]] = []
    skipped = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except ValueError:
                skipped += 1
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                skipped += 1
    if skipped:
        logger.debug(
            "Skipped %d unparsable line(s) in %s (a torn final line is normal "
            "while a run is still writing)",
            skipped,
            path,
        )
    return records


def load_trace(run_dir: Path) -> GrokkingTrace:
    """Read a run's trace into the dataclass ``core.grokking.analyse`` takes."""
    return GrokkingTrace.from_records(read_records(trace_path(run_dir)))
