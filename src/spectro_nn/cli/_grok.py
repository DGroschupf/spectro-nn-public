"""Glue for ``spectro grok`` — the regime read-out for a training run.

Thin on purpose, like the other ``cli/_*.py`` modules: the diagnosis lives in
``core.grokking`` and the file format in ``io.grokking_trace``, so the same
answer is available to the Streamlit page and to a notebook without going
through the CLI.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

from spectro_nn.core.grokking import GrokkingReport, Regime, analyse
from spectro_nn.io.grokking_trace import load_trace, trace_path

logger = logging.getLogger(__name__)

#: Exit codes. 0/1/2 match the other verbs (`check-data`): 0 is a usable
#: answer, 2 is "the question could not be asked at all". A diagnosed regime
#: is never an error exit — MEMORISING and UNDERFITTING are findings, not
#: failures, and a script that wants to branch on them reads the JSON.
EXIT_OK = 0
EXIT_NO_TRACE = 2


def _as_dict(report: GrokkingReport) -> dict[str, object]:
    return {
        "regime": str(report.regime),
        "headline": report.headline,
        "memorization_step": report.memorization_step,
        "norm_ratio": report.norm_ratio,
        "compression_rate": report.compression_rate,
        "projected_transition_step": report.projected_transition_step,
        "detected_transition_step": report.detected_transition_step,
        "notes": list(report.notes),
    }


def _fmt(value: float | int | None, spec: str = ".4g") -> str:
    return "n/a" if value is None else format(value, spec)


def _render(report: GrokkingReport, *, run_dir: Path, steps: int) -> str:
    lines = [
        f"run:     {run_dir}",
        f"epochs:  {steps}",
        f"regime:  {report.regime}",
        "",
        report.headline,
        "",
        f"  memorisation onset (T_mem)   {_fmt(report.memorization_step, 'd')}",
        f"  weight-norm ratio            {_fmt(report.norm_ratio)}",
        f"  compression rate (per epoch) {_fmt(report.compression_rate, '.3e')}",
        f"  projected transition         {_fmt(report.projected_transition_step, 'd')}",
        f"  observed transition          {_fmt(report.detected_transition_step, 'd')}",
    ]
    if report.notes:
        lines += ["", "notes:"]
        lines += [f"  - {note}" for note in report.notes]
    return "\n".join(lines)


def run_grok(
    run_dir: Path,
    *,
    window: int,
    as_json: bool,
    echo: Callable[[str], None],
) -> int:
    """Diagnose one run's trace; return the process exit code.

    ``echo`` is the printer (``typer.echo``), injected so this stays testable
    without capturing stdout.
    """
    path = trace_path(run_dir)
    try:
        trace = load_trace(run_dir)
    except FileNotFoundError:
        echo(
            f"No {path.name} under {path.parent}.\n"
            "Runs trained before the grokking diagnostics existed have none, "
            "and a run writes its first line only after its first epoch."
        )
        return EXIT_NO_TRACE
    except OSError as exc:
        echo(f"Could not read {path}: {exc}")
        return EXIT_NO_TRACE

    report = analyse(trace, window=window)
    if as_json:
        echo(json.dumps(_as_dict(report), indent=2))
    else:
        echo(_render(report, run_dir=Path(run_dir), steps=len(trace.steps)))
    if report.regime is Regime.INSUFFICIENT_DATA:
        logger.info("Trace is shorter than the %d-epoch window", window)
    return EXIT_OK
