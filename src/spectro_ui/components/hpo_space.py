"""The search's parameter space as one 3-D star-coordinate vector space.

A hyperparameter search lives in N dimensions, and every 2-D view of it has
to give something up: pick two axes and the other N-2 vanish, project with
PCA and the axes stop carrying units. This module takes the third option —
keep *all* chosen dimensions, give each one its own **unit-length vector**
in a 3-D space, and place a trial at the sum of its per-parameter
contributions (star coordinates).

Two consequences make that readable rather than merely compact:

* Every vector is the same length, so no dimension looks more important than
  another just because it is measured in bigger numbers. What differs is the
  **calibration**: ticks sit at the real values the search actually sampled,
  spaced linearly, logarithmically or per-category as that parameter
  demands. ``learning_rate`` spanning 1e-5 … 1e-2 and ``num_blocks`` ∈ {4, 5}
  are then both readable off the same picture.
* Trials are joined in sampling order, so the search reads as a propagating
  path, and coloured red → yellow → green by the study's objective, so a
  converging run visibly greens as it advances.

The projection is deliberately not distance-preserving — no 3-D embedding of
N dimensions can be. It is a *calibrated* layout: each axis can be read
exactly, and the path between trials is what carries the story.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from spectro_ui.components.hpo_charts import (
    LOSS_GRADIENT_COLORS,
    format_param_value,
    param_delta_text,
    robust_loss_bounds,
)
from spectro_ui.services.study_journal_service import hpo_target_column

AxisKind = Literal["linear", "log", "categorical"]

# Every axis vector is drawn to exactly this length; only its ticks differ.
_AXIS_LENGTH = 1.0
# Ratio between a parameter's largest and smallest sampled value above which
# a linear axis would pile every trial into one end.
_LOG_SPAN_THRESHOLD = 50.0
# At or below this many distinct values, tick each one exactly rather than
# inventing intermediate stops the search could never have sampled.
_DISCRETE_TICK_LIMIT = 6
# Evenly spaced stops used for a continuous axis.
_TICK_COUNT = 4
# Below this magnitude plain decimals collapse into a row of zeros.
_SCIENTIFIC_BELOW = 0.01

_AXIS_COLOR = "#64748b"
_TICK_COLOR = "#94a3b8"
_PATH_WIDTH = 4


@dataclass(frozen=True)
class ParamAxis:
    """One parameter's calibrated unit vector in the 3-D space.

    *lo* / *hi* are the ends of the **transformed** domain (log10 values for a
    log axis, category indices for a categorical one), which is what maps a
    sampled value onto the 0…1 position along :attr:`direction`.
    """

    name: str
    direction: np.ndarray
    kind: AxisKind
    lo: float
    hi: float
    categories: tuple[str, ...] = ()
    ticks: tuple[tuple[float, str], ...] = ()


def axis_directions(n: int) -> np.ndarray:
    """*n* unit vectors spread as evenly as possible over the sphere.

    Up to three parameters get the plain orthogonal basis — the familiar,
    maximally separated arrangement. Beyond that a Fibonacci sphere keeps the
    directions near-uniformly spread and, importantly, *deterministic*: the
    same tick-box selection always produces the same picture, so a user can
    compare two searches by eye.
    """
    if n <= 0:
        return np.zeros((0, 3))
    if n <= 3:
        return np.eye(3)[:n]
    idx = np.arange(n) + 0.5
    z = 1.0 - 2.0 * idx / n
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])


def axis_candidates(df: pd.DataFrame, param_names: list[str]) -> list[str]:
    """Parameters that can carry an axis — anything the search actually varied.

    A parameter fixed at a single value adds a dimension with no extent; it
    would draw a vector nothing ever moves along, which reads as information
    when it is not.
    """
    return [p for p in param_names if p in df.columns and df[p].dropna().nunique() >= 2]


# Optuna states that mean the trial reached a score of its own, rather than
# being stopped on someone else's judgement.
COMPLETED_STATES = frozenset({"COMPLETE", "COMPLETED"})


def objective_bounds(df: pd.DataFrame) -> tuple[float, float] | None:
    """The span of scores this search produced — the ends of a range filter."""
    target_col, _ = hpo_target_column(df)
    if df.empty or target_col not in df.columns:
        return None
    clean = pd.to_numeric(df[target_col], errors="coerce").dropna()
    if clean.empty:
        return None
    return float(clean.min()), float(clean.max())


def filter_trials(
    df: pd.DataFrame,
    objective_range: tuple[float, float] | None = None,
    stride: int = 1,
    completed_only: bool = False,
) -> pd.DataFrame:
    """Narrow *which* trials get drawn, in sampling order.

    A long search draws a path that crosses itself into a ball of wool. These
    three cuts each answer a different question — *where do the good scores
    live* (``objective_range``), *what is the coarse shape of the walk*
    (``stride``), and *what did the sampler actually learn from*
    (``completed_only``, since a pruned trial's score is a stopping decision,
    not a result).

    Thinning happens last, so it thins whatever the other two left rather
    than dropping trials that were about to be filtered out anyway.
    """
    target_col, _ = hpo_target_column(df)
    out = df
    if completed_only and "state" in out.columns:
        states = out["state"].astype(str).str.upper()
        out = out[states.isin(COMPLETED_STATES)]
    if objective_range is not None and target_col in out.columns:
        scores = pd.to_numeric(out[target_col], errors="coerce")
        out = out[scores.between(*objective_range)]
    if stride > 1:
        ordered = out.sort_values("trial") if "trial" in out.columns else out
        out = ordered.iloc[::stride]
    return out.reset_index(drop=True)


def _axis_kind(values: pd.Series) -> AxisKind:
    """Which calibration this parameter's sampled values call for."""
    if not pd.api.types.is_numeric_dtype(values):
        return "categorical"
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return "linear"
    if bool((clean > 0).all()) and clean.max() / clean.min() >= _LOG_SPAN_THRESHOLD:
        return "log"
    return "linear"


def _tick_label(raw: float, scientific: bool) -> str:
    return f"{raw:.1e}" if scientific else f"{raw:.4g}"


def _numeric_tick_values(clean: pd.Series, kind: AxisKind) -> list[float]:
    """Real sampled values to calibrate a numeric axis with."""
    uniques = sorted(float(v) for v in clean.unique())
    if len(uniques) <= _DISCRETE_TICK_LIMIT:
        return uniques
    if kind == "log":
        return [
            float(v)
            for v in np.logspace(
                np.log10(clean.min()), np.log10(clean.max()), _TICK_COUNT
            )
        ]
    return [float(v) for v in np.linspace(clean.min(), clean.max(), _TICK_COUNT)]


def _numeric_axis(name: str, values: pd.Series, direction: np.ndarray) -> ParamAxis:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    kind = _axis_kind(values)
    transform = np.log10 if kind == "log" else (lambda v: v)
    lo, hi = float(transform(clean.min())), float(transform(clean.max()))
    if hi <= lo:
        hi = lo + 1.0
    scientific = bool(clean.abs().max() < _SCIENTIFIC_BELOW)
    ticks = tuple(
        ((float(transform(raw)) - lo) / (hi - lo), _tick_label(raw, scientific))
        for raw in _numeric_tick_values(clean, kind)
    )
    return ParamAxis(
        name=name, direction=direction, kind=kind, lo=lo, hi=hi, ticks=ticks
    )


def _categorical_axis(name: str, values: pd.Series, direction: np.ndarray) -> ParamAxis:
    """Categories at even stops along the vector, each labelled by name."""
    categories = tuple(sorted({str(v) for v in values.dropna()}))
    hi = float(max(len(categories) - 1, 1))
    # Too many categories and the labels overplot into an unreadable smear;
    # keep evenly spaced ones so the ends of the vector stay identifiable.
    step = max(1, len(categories) // (_DISCRETE_TICK_LIMIT + 2) + 1)
    ticks = tuple(
        (i / hi, label) for i, label in enumerate(categories) if i % step == 0
    )
    return ParamAxis(
        name=name,
        direction=direction,
        kind="categorical",
        lo=0.0,
        hi=hi,
        categories=categories,
        ticks=ticks,
    )


def build_axes(df: pd.DataFrame, selected: list[str]) -> list[ParamAxis]:
    """Calibrate one unit vector per selected parameter."""
    directions = axis_directions(len(selected))
    axes: list[ParamAxis] = []
    for param, direction in zip(selected, directions, strict=False):
        values = df[param]
        if _axis_kind(values) == "categorical":
            axes.append(_categorical_axis(param, values, direction))
        else:
            axes.append(_numeric_axis(param, values, direction))
    return axes


def _axis_fractions(axis: ParamAxis, values: pd.Series) -> np.ndarray:
    """Each trial's position along *axis*, as a fraction of its length."""
    if axis.kind == "categorical":
        index = {c: i for i, c in enumerate(axis.categories)}
        raw = np.array([float(index.get(str(v), 0)) for v in values], dtype=float)
    else:
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        raw = np.log10(np.maximum(numeric, 1e-300)) if axis.kind == "log" else numeric
    span = axis.hi - axis.lo or 1.0
    return np.clip((raw - axis.lo) / span, 0.0, 1.0)


def project(df: pd.DataFrame, axes: list[ParamAxis]) -> np.ndarray:
    """Star-coordinate positions: the sum of every parameter's contribution."""
    coords = np.zeros((len(df), 3))
    for axis in axes:
        fractions = _axis_fractions(axis, df[axis.name])
        coords += fractions[:, None] * axis.direction[None, :] * _AXIS_LENGTH
    return coords


def _objective_colorscale() -> list[list[Any]]:
    """Green (best) → yellow → red (worst), as plotly wants it.

    ``LOSS_GRADIENT_COLORS`` is ordered best-first and the objective is
    minimised, so colour position 0 is the *low* end of the value range.
    """
    stops = np.linspace(0.0, 1.0, len(LOSS_GRADIENT_COLORS))
    return [[float(p), c] for p, c in zip(stops, LOSS_GRADIENT_COLORS, strict=True)]


def _axis_traces(axes: list[ParamAxis], show_ticks: bool) -> list[go.Scatter3d]:
    """A labelled vector per parameter, with its own real-value ticks."""
    traces: list[go.Scatter3d] = []
    for axis in axes:
        end = axis.direction * _AXIS_LENGTH
        traces.append(
            go.Scatter3d(
                x=[0.0, end[0]],
                y=[0.0, end[1]],
                z=[0.0, end[2]],
                mode="lines",
                line={"color": _AXIS_COLOR, "width": 3},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        label = end * 1.14
        traces.append(
            go.Scatter3d(
                x=[label[0]],
                y=[label[1]],
                z=[label[2]],
                mode="text",
                text=[f"<b>{axis.name}</b>"],
                textfont={"size": 11, "color": _AXIS_COLOR},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if show_ticks and axis.ticks:
            traces.append(_tick_trace(axis))
    return traces


def _tick_trace(axis: ParamAxis) -> go.Scatter3d:
    """Marks on one vector at the values the search actually reached."""
    positions = np.array(
        [axis.direction * frac * _AXIS_LENGTH for frac, _ in axis.ticks]
    )
    labels = [label for _, label in axis.ticks]
    return go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode="markers+text",
        marker={"size": 3, "color": _TICK_COLOR, "symbol": "circle"},
        text=labels,
        textposition="bottom center",
        textfont={"size": 9, "color": _TICK_COLOR},
        hovertext=[f"{axis.name} = {label}" for label in labels],
        hoverinfo="text",
        showlegend=False,
    )


def _delta_text(delta: float | None, label: str) -> str:
    """The objective move since the previous trial, in plain words."""
    if delta is None or pd.isna(delta):
        return "first trial in the study"
    if delta == 0:
        return f"{label} unchanged"
    verb = "better" if delta < 0 else "worse"
    return f"{abs(delta):.5g} {verb} than previous trial"


def _hover_rows(
    ordered: pd.DataFrame,
    param_names: list[str],
    selected: list[str],
    target: tuple[str, str],
) -> list[str]:
    """One hover card per trial: score, move since the last one, full config.

    The card reports every searched parameter, not only the plotted axes —
    the point's *position* only encodes the ticked ones, and a move that
    looks unexplained on screen is usually a parameter left off the axes.
    """
    target_col, label = target
    cards: list[str] = []
    for i in range(len(ordered)):
        curr = ordered.iloc[i]
        prev = ordered.iloc[i - 1] if i > 0 else None
        delta = None if prev is None else float(curr[target_col] - prev[target_col])
        changes = "—" if prev is None else param_delta_text(prev, curr, param_names)
        values = "<br>".join(
            f"{'▪' if p in selected else '·'} {p} = {format_param_value(curr[p])}"
            for p in param_names
            if p in curr.index and not pd.isna(curr[p])
        )
        trial_id = curr["trial"] if "trial" in curr.index else i
        cards.append(
            f"<b>Trial {trial_id}</b><br>"
            f"{label}: <b>{float(curr[target_col]):.6g}</b><br>"
            f"{_delta_text(delta, label)}<br>"
            f"<br><b>Changed since previous</b><br>{changes}<br>"
            f"<br><b>Configuration</b><br>{values}"
        )
    return cards


def _path_trace(
    coords: np.ndarray, scores: np.ndarray, lo: float, hi: float
) -> go.Scatter3d:
    """The search's propagation, coloured by where it stood at each step."""
    return go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode="lines",
        line={
            "color": scores,
            "colorscale": _objective_colorscale(),
            "cmin": lo,
            "cmax": hi,
            "width": _PATH_WIDTH,
        },
        opacity=0.55,
        hoverinfo="skip",
        showlegend=False,
    )


def _point_trace(
    coords: np.ndarray,
    scores: np.ndarray,
    hover: list[str],
    trial_labels: list[str] | None,
    bounds: tuple[float, float],
    target_label: str,
) -> go.Scatter3d:
    lo, hi = bounds
    return go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode="markers+text" if trial_labels else "markers",
        marker={
            "size": 6,
            "color": scores,
            "colorscale": _objective_colorscale(),
            "cmin": lo,
            "cmax": hi,
            "line": {"color": "#1e293b", "width": 0.5},
            "colorbar": {
                "title": {
                    "text": f"{target_label}<br>(green = better)",
                    "side": "right",
                },
                "thickness": 12,
                "len": 0.6,
            },
        },
        text=trial_labels or None,
        textposition="top center",
        textfont={"size": 9, "color": "#64748b"},
        hovertext=hover,
        hoverinfo="text",
        showlegend=False,
    )


def _scene_layout(height: int) -> dict[str, Any]:
    """Hide the ambient x/y/z — only the parameter vectors carry meaning."""
    blank = {
        "showticklabels": False,
        "showgrid": False,
        "zeroline": False,
        "showbackground": False,
        "title": "",
    }
    return {
        "scene": {
            "xaxis": blank,
            "yaxis": blank,
            "zaxis": blank,
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.6, "y": 1.5, "z": 1.1}},
        },
        "height": height,
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
        "showlegend": False,
    }


def _calibration_frame(
    calibration_df: pd.DataFrame | None, drawn: pd.DataFrame, usable: list[str]
) -> pd.DataFrame:
    """The trials the axes are scaled against — never fewer than those drawn.

    Falls back to the drawn trials whenever the supplied frame cannot serve:
    absent, missing a ticked column, or empty once incomplete rows are
    dropped. An axis scaled on nothing would put every point at the origin.
    """
    if calibration_df is None or not set(usable) <= set(calibration_df.columns):
        return drawn
    complete = calibration_df.dropna(subset=usable)
    return complete if not complete.empty else drawn


def build_vector_space_figure(
    df: pd.DataFrame,
    param_names: list[str],
    selected: list[str],
    height: int = 620,
    show_ticks: bool = True,
    show_trial_labels: bool = True,
    calibration_df: pd.DataFrame | None = None,
) -> go.Figure | None:
    """The ticked parameters as a calibrated 3-D vector space of the search.

    *selected* chooses which dimensions span the space; every one of them
    becomes a unit vector, so adding a parameter re-arranges the layout
    rather than stretching it.

    *calibration_df* is what the axes are scaled against, defaulting to *df*
    itself. Passing the **unfiltered** search here while *df* holds a filtered
    subset is what makes a filter readable: the axes hold still, so narrowing
    to the best scores shows those trials sitting in one region of the whole
    space instead of re-spreading to fill it.

    Returns ``None`` when nothing can be drawn — no ticked parameter present
    in *df*, or no trial with both a score and a complete set of ticked
    values.
    """
    target_col, target_label = hpo_target_column(df)
    usable = list(dict.fromkeys(p for p in selected if p in df.columns))
    if df.empty or not usable or target_col not in df.columns:
        return None

    plot_df = df.dropna(subset=[target_col, *usable])
    if plot_df.empty:
        return None
    ordered = (
        plot_df.sort_values("trial") if "trial" in plot_df.columns else plot_df
    ).reset_index(drop=True)

    axes = build_axes(_calibration_frame(calibration_df, ordered, usable), usable)
    coords = project(ordered, axes)
    scores = pd.to_numeric(ordered[target_col], errors="coerce").to_numpy(dtype=float)
    bounds = robust_loss_bounds(pd.Series(scores).dropna())

    trial_labels = (
        [str(t) for t in ordered["trial"]]
        if show_trial_labels and "trial" in ordered.columns
        else None
    )

    fig = go.Figure()
    for trace in _axis_traces(axes, show_ticks):
        fig.add_trace(trace)
    if len(ordered) > 1:
        fig.add_trace(_path_trace(coords, scores, *bounds))
    fig.add_trace(
        _point_trace(
            coords,
            scores,
            _hover_rows(ordered, param_names, usable, (target_col, target_label)),
            trial_labels,
            bounds,
            target_label,
        )
    )
    fig.update_layout(**_scene_layout(height))
    return fig


def axis_legend_rows(axes: list[ParamAxis]) -> pd.DataFrame:
    """What each vector spans — the table that makes the picture readable."""
    rows = []
    for axis in axes:
        if axis.kind == "categorical":
            covered = " → ".join(axis.categories)
        else:
            ends = [axis.ticks[0][1], axis.ticks[-1][1]] if axis.ticks else ["—", "—"]
            covered = f"{ends[0]} → {ends[1]}"
        rows.append(
            {
                "parameter": axis.name,
                "scale": axis.kind,
                "explored_range": covered,
                "stops": len(axis.ticks),
            }
        )
    return pd.DataFrame(rows)
