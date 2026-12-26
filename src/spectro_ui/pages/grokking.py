"""Grokking — the weight-norm read-out for a run, while it is still training.

The question this page exists for ("is this run memorising, compressing, or
being decayed into underfitting?") is only worth asking while there is still
time to act on the answer — and the catalog cannot answer it then. Per-epoch
metrics are held in RAM by ``adapters/sqlite_tracking_adapter.py`` and flushed
once at ``end_run()``, so a run that is still going has no rows to read. The
live surface is the JSON-lines trace the trainer appends one line per epoch;
this page tails that file the way the log panel tails a log, and hands it to
``core.grokking.analyse``.

Tolerance is not politeness here. The trace is absent for runs trained before
these diagnostics existed, empty until the first epoch closes, and its last
line is routinely half-written because a reader catches it mid-append — a page
that raises on any of those is unavailable exactly when someone is watching a
run they are worried about. Every one of those states renders a sentence
instead.

The projected transition is an extrapolation, and the page says so on screen
rather than only here: nothing has shown that the norm-ratio band measured on
modular-arithmetic classifiers transfers to voxel regression.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from spectro_ui.components import run_controls
from spectro_ui.config import init_session_defaults
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import colors, runs_service

if TYPE_CHECKING:  # heavy-ish imports stay out of page load
    from collections.abc import Sequence

    from spectro_nn.core.grokking import GrokkingReport, GrokkingTrace

init_session_defaults()

workstation = run_controls.page_header(
    "Grokking",
    ":material/psychology:",
    "Reads the per-epoch trace off disk, so a run that is still training "
    "answers as well as a finished one.",
)

#: Same band :func:`core.grokking.analyse` defaults to, passed in explicitly so
#: the shaded region on the chart and the regime in the report can never drift
#: apart. It is the IQR of the norm ratio at the transitions arXiv:2609.10657
#: measured (median 0.42).
RATIO_BAND: tuple[float, float] = (0.3, 0.5)

#: Repaint interval of the live block, matching the loss fragment on the Train
#: page. The trace gains one line per epoch, so anything faster only costs
#: reruns.
_POLL_SECONDS = 10.0

# Same margins as ``components/metric_charts.py`` so the three panels here line
# up with the figures on the Analyze pages.
_MARGIN = {"l": 60, "r": 20, "t": 50, "b": 40}
_CHART_HEIGHT = 260

_NORM_COLOR = colors.PALETTE[0]
_LOSS_COLOR = colors.PALETTE[1]
_GAP_COLOR = colors.PALETTE[4]
# Markers must stay legible against the light and the dark theme; a mid grey is
# the only thing that does, which is the reason metric_charts draws its
# reference lines the same way.
_MARKER_COLOR = "rgba(130,130,130,0.9)"

#: Alert style per ``core.grokking.Regime`` *value* (the wire names), keyed by
#: string so importing the enum is not needed to draw the page.
_REGIME_STYLE: dict[str, tuple[str, str]] = {
    "insufficient_data": ("info", ":material/hourglass_top:"),
    "unregularised": ("info", ":material/info:"),
    "fitting": ("info", ":material/trending_down:"),
    "memorising": ("warning", ":material/psychology_alt:"),
    "compressing": ("info", ":material/compress:"),
    "transition": ("success", ":material/bolt:"),
    "generalised": ("success", ":material/check_circle:"),
    "underfitting": ("error", ":material/warning:"),
}


def _cell(value: object) -> str:
    """A DataFrame cell as text, with missing values as an empty string."""
    if value is None or (not isinstance(value, list | tuple) and pd.isna(value)):
        return ""
    return str(value).strip()


def _fmt(value: float | int | None, spec: str = ".4g") -> str:
    """Numbers the way ``spectro grok`` prints them; ``None`` is not zero."""
    return "n/a" if value is None else format(value, spec)


def _candidate_runs(workstation: str) -> dict[str, str]:
    """Label -> run directory for every run that could carry a trace.

    Both catalogs of "a run happened here" are read: the jobs table, which is
    the only one that knows about a run still in flight, and the registered
    models, which is the only one that knows about a run imported from
    somewhere else. A directory listed by both appears once.

    Runs whose trace file exists are listed first, so the picker opens on one
    this page can actually say something about.
    """
    from spectro_nn.io.grokking_trace import trace_path

    found: list[tuple[str, str, bool]] = []
    seen: set[str] = set()

    def add(name: str, output_dir: str, stamp: str) -> None:
        if not output_dir or output_dir in seen:
            return
        seen.add(output_dir)
        has_trace = trace_path(Path(output_dir)).is_file()
        mark = "trace" if has_trace else "no trace"
        label = f"{name or Path(output_dir).name} · {stamp[:19]} · {mark}"
        found.append((label, output_dir, has_trace))

    jobs = cat.jobs_df(workstation)
    if not jobs.empty:
        training = jobs[
            jobs["kind"].astype(str).str.contains("train|search", case=False, na=False)
        ]
        for _, row in training.sort_values(
            "submitted_at", ascending=False, kind="stable"
        ).iterrows():
            add(
                _cell(row.get("experiment_preset")),
                _cell(row.get("output_dir")),
                _cell(row.get("submitted_at")),
            )

    models = runs_service.runs_overview()
    if not models.empty:
        for _, row in models.iterrows():
            add(
                _cell(row.get("name")),
                _cell(row.get("output_dir")),
                _cell(row.get("start_time")),
            )

    found.sort(key=lambda entry: not entry[2])
    return {label: output_dir for label, output_dir, _ in found}


def _pick_run_dir() -> str:
    """Run directory to tail: a catalog run, or a pasted path as the fallback."""
    runs = _candidate_runs(workstation)
    mode = st.segmented_control(
        "Run source",
        options=["Catalog run", "Path"],
        default="Catalog run" if runs else "Path",
        required=True,
        key="grok_mode",
    )
    if mode == "Path":
        return st.text_input(
            "Run output directory (or its checkpoints/ subdirectory)",
            value="",
            key="grok_path",
            icon=":material/folder:",
        ).strip()
    if not runs:
        st.caption(
            "No training runs in this workstation's catalog — switch to "
            "**Path** and paste a run output directory."
        )
        return ""
    label = st.selectbox("Run", options=list(runs), key="grok_run")
    return runs.get(label or "", "")


def _caveats() -> None:
    """The two things a reader must not take from this page. Not an expander.

    Both statements are load-bearing: the first is why the projection is a
    hypothesis, the second is the failure mode a weight-norm chart invites all
    by itself. Folding them away would make the page confidently misleading at
    a glance, which is the one thing it must not be.
    """
    st.warning(
        "**What these numbers are not.** The projected transition extrapolates "
        "the 0.30-0.50 weight-norm band of arXiv:2609.10657 — measured on small "
        "MLPs trained on modular arithmetic, where a solution is exactly "
        "correct or exactly wrong — onto dense voxel regression, where it is "
        "neither. Nothing has shown the band transfers: it is a conjecture to "
        "test on this cohort, not a validated predictor and not a schedule to "
        "plan a training budget around. In the same work the *absolute* norm "
        "at the transition carried almost no signal (Spearman rho 0.06), which "
        "is why the compression rate is the headline here and the ratio is "
        "not.\n\n"
        "**A falling weight norm is not by itself compression.** If the norm "
        "falls while the training loss *rises*, the decay is overwhelming the "
        "fit — that is underfitting, and it looks identical on the norm chart "
        "alone. Read the two charts together; the regime above is classified "
        "from both for exactly this reason.",
        icon=":material/science:",
    )


def _report_block(report: GrokkingReport, trace: GrokkingTrace, path: Path) -> None:
    """Regime, the sentence behind it, then the five numbers."""
    style, icon = _REGIME_STYLE.get(str(report.regime), ("info", ":material/info:"))
    alert = getattr(st, style)
    alert(
        f"**{str(report.regime).replace('_', ' ').upper()}** — {report.headline}",
        icon=icon,
    )

    st.caption(f"{len(trace.steps)} epoch(s) · `{path}`{_written_at(path)}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "T_mem",
        _fmt(report.memorization_step, "d"),
        help="First epoch of the training plateau — the regression analogue of "
        "the paper's 'train accuracy > 99%'. Every number right of here is "
        "measured against it.",
        border=False,
    )
    m2.metric(
        "Norm ratio",
        _fmt(report.norm_ratio, ".2f"),
        help="‖w‖ now, over ‖w‖ at T_mem. The paper's transitions fell around "
        "0.42 (IQR 0.31-0.54), but the absolute level was not predictive.",
        border=False,
    )
    m3.metric(
        "Compression rate",
        _fmt(report.compression_rate, ".2e"),
        help="-d ln‖w‖ / d epoch over the trailing window. Positive = "
        "shrinking. This is the number the paper found predictive.",
        border=False,
    )
    m4.metric(
        "Projected transition",
        _fmt(report.projected_transition_step, "d"),
        help="Where this compression rate would reach the top of the band. An "
        "extrapolation of a conjecture from another task family — see the note "
        "below.",
        border=False,
    )
    m5.metric(
        "Observed transition",
        _fmt(report.detected_transition_step, "d"),
        help="Epoch of the largest drop in val_selection, when it clears 10%. "
        "This one is measured, not projected.",
        border=False,
    )

    if report.notes:
        st.markdown("\n".join(f"- {note}" for note in report.notes))


def _written_at(path: Path) -> str:
    """Last-modified suffix — how a stalled run is told from a live one."""
    try:
        stamp = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return ""
    return f" · last line {stamp:%Y-%m-%d %H:%M:%S}"


def _line_figure(
    steps: Sequence[int],
    values: Sequence[float],
    *,
    title: str,
    y_title: str,
    color: str,
    log_y: bool = False,
) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=list(steps),
            y=list(values),
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate="epoch %{x}: %{y:.4g}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="epoch",
        yaxis_title=y_title,
        yaxis_type="log" if log_y else "linear",
        height=_CHART_HEIGHT,
        margin=_MARGIN,
    )
    return fig


def _mark_step(fig: go.Figure, step: int | None, label: str, dash: str) -> None:
    """Vertical marker for an epoch the report named, skipped when there is none."""
    if step is None:
        return
    fig.add_vline(
        x=step,
        line={"color": _MARKER_COLOR, "width": 2, "dash": dash},
        annotation_text=label,
        annotation_position="top right",
    )


def _reference_norm(trace: GrokkingTrace, mem_step: int | None) -> float | None:
    """‖w‖ at T_mem, the denominator of the ratio band.

    The report names the *step*, not the row, and a resumed run restarts its
    step counter — so a step number can appear twice. The first match is the
    right one: the plateau scan that produced it walks the trace forward.
    """
    if mem_step is None or mem_step not in trace.steps:
        return None
    reference = trace.weight_norm[trace.steps.index(mem_step)]
    return reference if reference > 0.0 else None


def _norm_chart(trace: GrokkingTrace, report: GrokkingReport) -> None:
    fig = _line_figure(
        trace.steps,
        trace.weight_norm,
        title="Weight norm",
        y_title="‖w‖",
        color=_NORM_COLOR,
    )
    reference = _reference_norm(trace, report.memorization_step)
    if reference is not None:
        low, high = RATIO_BAND
        fig.add_hrect(
            y0=low * reference,
            y1=high * reference,
            fillcolor=colors.with_alpha(colors.STATUS_COLOR["good"], 0.10),
            line_width=0,
            layer="below",
            annotation_text=f"{low:.2f}-{high:.2f} × ‖w(T_mem)‖",
            annotation_position="top left",
        )
    _mark_step(fig, report.memorization_step, "T_mem", "solid")
    _mark_step(fig, report.detected_transition_step, "observed", "dot")
    st.plotly_chart(fig, width="stretch", key="grok_norm_chart")


def _loss_chart(trace: GrokkingTrace, report: GrokkingReport) -> None:
    # Log scale only when every value is positive: a loss with a negative term
    # (a log-likelihood, say) would silently lose points on a log axis.
    log_y = bool(trace.train_loss) and min(trace.train_loss) > 0.0
    fig = _line_figure(
        trace.steps,
        trace.train_loss,
        title="Train loss",
        y_title="train loss",
        color=_LOSS_COLOR,
        log_y=log_y,
    )
    _mark_step(fig, report.memorization_step, "T_mem", "solid")
    st.plotly_chart(fig, width="stretch", key="grok_loss_chart")


def _gap_chart(trace: GrokkingTrace, report: GrokkingReport) -> None:
    points = [
        (step, value)
        for step, value in zip(trace.steps, trace.train_val_gap, strict=True)
        if value is not None
    ]
    if not points:
        st.caption(
            "No train/val gap recorded yet — it is written on validation epochs only."
        )
        return
    fig = _line_figure(
        [step for step, _ in points],
        [value for _, value in points],
        title="Train / val gap",
        y_title="val - train",
        color=_GAP_COLOR,
    )
    _mark_step(fig, report.memorization_step, "T_mem", "solid")
    _mark_step(fig, report.detected_transition_step, "observed", "dot")
    st.plotly_chart(fig, width="stretch", key="grok_gap_chart")


def _render(run_dir: str, window: int) -> None:
    """Report + charts for one run, or the reason there are none."""
    from spectro_nn.core.grokking import analyse
    from spectro_nn.io.grokking_trace import load_trace, trace_path

    path = trace_path(Path(run_dir))
    try:
        trace = load_trace(Path(run_dir))
    except FileNotFoundError:
        st.info(
            f"No `{path.name}` under `{path.parent}`. Runs trained before the "
            "grokking diagnostics existed have none, and a run writes its "
            "first line only after its first epoch closes.",
            icon=":material/hourglass_top:",
        )
        return
    except OSError as exc:
        st.error(f"Could not read `{path}` → {exc}", icon=":material/error:")
        return

    if not trace.steps:
        st.info(
            f"`{path.name}` is there but carries no usable epoch yet"
            f"{_written_at(path)}. A half-written last line is normal while a "
            "run is appending; it is dropped and the rest is read.",
            icon=":material/hourglass_top:",
        )
        return

    report = analyse(trace, window=window, ratio_band=RATIO_BAND)
    _report_block(report, trace, path)
    _caveats()
    _norm_chart(trace, report)
    _loss_chart(trace, report)
    _gap_chart(trace, report)


run_dir = _pick_run_dir()

controls = st.columns([1, 1, 2])
window = controls[0].number_input(
    "Window (epochs)",
    min_value=2,
    max_value=500,
    value=20,
    step=1,
    key="grok_window",
    help="Trailing epochs the compression rate is fitted over, and the "
    "shortest run of flat epochs that counts as a plateau. Same default as "
    "`spectro grok`.",
)
follow = controls[1].toggle(
    "Follow",
    value=True,
    key="grok_follow",
    help=f"Re-read the trace every {_POLL_SECONDS:.0f}s while a run appends to it.",
)

if not run_dir:
    st.info(
        "Pick a run above, or paste a run output directory, to read its "
        "`checkpoints/grokking_trace.jsonl`.",
        icon=":material/folder_open:",
    )
    _caveats()
else:

    def _live() -> None:
        _render(run_dir, int(window))

    # A live run's diagnosis should move on its own, and only this block should
    # repaint when it does — the picker above must not reset under the cursor.
    if follow:
        st.fragment(run_every=_POLL_SECONDS)(_live)()
    else:
        _live()
