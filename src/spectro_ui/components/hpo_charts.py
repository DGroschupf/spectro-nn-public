"""Altair charts and helpers for a hyperparameter search's trials."""

from __future__ import annotations

from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd

from spectro_ui.services import study_journal_service


def build_parameter_scatter_chart(
    df: pd.DataFrame,
    param_name: str,
    scale_type: str = "Log",
    height: int = 190,
) -> alt.Chart | None:
    """Build scatter plot showing parameter values vs trial loss / objective."""
    if df.empty or param_name not in df.columns:
        return None
    target_col, target_label = study_journal_service.hpo_target_column(df)
    if target_col not in df.columns:
        return None
    valid_df = df.dropna(subset=[param_name, target_col]).copy()
    if valid_df.empty:
        return None

    is_numeric = pd.api.types.is_numeric_dtype(valid_df[param_name])
    x_type = "Q" if is_numeric else "N"
    y_scale = alt.Scale(type="log") if scale_type == "Log" else alt.Scale(zero=False)

    base = alt.Chart(valid_df)
    points = base.mark_circle(size=75, opacity=0.85).encode(
        x=alt.X(f"{param_name}:{x_type}", title=param_name),
        y=alt.Y(f"{target_col}:Q", title=target_label, scale=y_scale),
        color=alt.Color(
            "state:N",
            scale=alt.Scale(
                domain=["COMPLETE", "PRUNED", "FAIL", "RUNNING"],
                range=["#2563eb", "#f59e0b", "#ef4444", "#3b82f6"],
            ),
            legend=alt.Legend(title="State", orient="top"),
        ),
        tooltip=[
            alt.Tooltip("trial:Q", title="Trial"),
            alt.Tooltip(f"{param_name}:{x_type}", title=param_name),
            alt.Tooltip(f"{target_col}:Q", title=target_label, format=".5f"),
            alt.Tooltip("state:N", title="State"),
        ],
    )

    chart = points
    if is_numeric and len(valid_df) >= 3:
        try:
            line = (
                base.transform_loess(param_name, target_col, bandwidth=0.8)
                .mark_line(color="#64748b", strokeDash=[3, 3], opacity=0.7)
                .encode(
                    x=alt.X(f"{param_name}:Q"),
                    y=alt.Y(f"{target_col}:Q", scale=y_scale),
                )
            )
            chart = chart + line
        except Exception:  # noqa: BLE001 - an un-plottable trend line is simply omitted
            pass

    return chart.properties(height=height).interactive()


def build_optimization_history_chart(
    df: pd.DataFrame,
    x_col: str = "trial",
    scale_type: str = "Log",
    height: int = 220,
) -> alt.Chart | None:
    """Loss per trial plus the running best-so-far.

    The "is the search actually converging" read — distinct from a raw
    per-trial scatter, which shows spread but not trend.
    """
    target_col, target_label = study_journal_service.hpo_target_column(df)
    if df.empty or target_col not in df.columns or x_col not in df.columns:
        return None
    plot_df = df.dropna(subset=[target_col]).sort_values(x_col).copy()
    if plot_df.empty:
        return None
    plot_df["best_so_far"] = plot_df[target_col].cummin()

    is_log = scale_type.lower() == "log" and (plot_df[target_col] > 0).all()
    y_scale = alt.Scale(type="log") if is_log else alt.Scale(zero=False)

    points = (
        alt.Chart(plot_df)
        .mark_circle(size=55, opacity=0.55, color="#94a3b8")
        .encode(
            x=alt.X(
                f"{x_col}:Q", title=x_col.capitalize(), axis=alt.Axis(tickMinStep=1)
            ),
            y=alt.Y(f"{target_col}:Q", title=target_label, scale=y_scale),
            tooltip=[
                alt.Tooltip(f"{x_col}:Q", title=x_col.capitalize()),
                alt.Tooltip(f"{target_col}:Q", title=target_label, format=".6f"),
            ],
        )
    )
    best_line = (
        alt.Chart(plot_df)
        .mark_line(color="#dc2626", strokeWidth=2, interpolate="step-after")
        .encode(
            x=f"{x_col}:Q",
            y=alt.Y("best_so_far:Q", title=target_label, scale=y_scale),
            tooltip=[
                alt.Tooltip(f"{x_col}:Q", title=x_col.capitalize()),
                alt.Tooltip("best_so_far:Q", title="Best so far", format=".6f"),
            ],
        )
    )
    return (points + best_line).properties(height=height).interactive(bind_y=False)


def _numeric_importance(param_vals: pd.Series, losses: pd.Series) -> float:
    valid = param_vals.notna() & losses.notna()
    if valid.sum() < 3 or param_vals[valid].nunique() <= 1:
        return 0.0
    corr = (
        param_vals[valid]
        .astype(float)
        .corr(losses[valid].astype(float), method="spearman")
    )
    return abs(corr) if not pd.isna(corr) else 0.0


def _categorical_importance(param_vals: pd.Series, losses: pd.Series) -> float:
    valid = param_vals.notna() & losses.notna()
    if valid.sum() < 3 or param_vals[valid].nunique() <= 1:
        return 0.0
    sub = pd.DataFrame({"p": param_vals[valid], "l": losses[valid].astype(float)})
    grand_mean = sub["l"].mean()
    ss_total = ((sub["l"] - grand_mean) ** 2).sum()
    if ss_total == 0:
        return 0.0
    ss_between = (
        sub.groupby("p")["l"]
        .apply(lambda g: len(g) * (g.mean() - grand_mean) ** 2)
        .sum()
    )
    return float(ss_between / ss_total)


def compute_param_importance(df: pd.DataFrame, param_names: list[str]) -> pd.DataFrame:
    """Rank parameters by association with loss.

    ``|Spearman rho|`` for numeric params, eta-squared (between-group
    variance share) for categorical ones — a cheap, dependency-free stand-in
    for Optuna's fANOVA importances. Not a rigorous sensitivity analysis, but
    enough to answer "what's actually worth tuning further" from a
    lightweight frontend with no access to the live Optuna study.
    """
    target_col, _ = study_journal_service.hpo_target_column(df)
    if df.empty or target_col not in df.columns:
        return pd.DataFrame(columns=["parameter", "importance", "is_numeric"])
    losses = df[target_col]
    rows = []
    for p in param_names:
        if p not in df.columns:
            continue
        vals = df[p]
        is_numeric = pd.api.types.is_numeric_dtype(vals)
        score = (
            _numeric_importance(vals, losses)
            if is_numeric
            else _categorical_importance(vals, losses)
        )
        rows.append({"parameter": p, "importance": score, "is_numeric": is_numeric})
    if not rows:
        return pd.DataFrame(columns=["parameter", "importance", "is_numeric"])
    return (
        pd.DataFrame(rows)
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def build_param_importance_chart(
    importance_df: pd.DataFrame, height: int = 220
) -> alt.Chart | None:
    """Horizontal bar ranking of :func:`compute_param_importance`'s scores."""
    if importance_df.empty:
        return None
    return (
        alt.Chart(importance_df)
        .mark_bar(color="#2563eb")
        .encode(
            x=alt.X(
                "importance:Q",
                title="Association with loss",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("parameter:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("parameter:N", title="Parameter"),
                alt.Tooltip("importance:Q", title="Score", format=".3f"),
            ],
        )
        .properties(height=height)
    )


def build_param_contour_chart(
    df: pd.DataFrame,
    param_x: str,
    param_y: str,
    bins: int = 6,
    height: int = 280,
) -> alt.Chart | None:
    """Binned mean-loss heatmap over two numeric params.

    Approximates a contour plot without needing a smoothing/GP dependency:
    which joint region of the search space actually produced low loss, not
    just which single-parameter values did.
    """
    target_col, target_label = study_journal_service.hpo_target_column(df)
    needed = {param_x, param_y, target_col}
    if df.empty or not needed.issubset(df.columns):
        return None
    plot_df = df.dropna(subset=[param_x, param_y, target_col]).copy()
    if (
        len(plot_df) < 4
        or not pd.api.types.is_numeric_dtype(plot_df[param_x])
        or not pd.api.types.is_numeric_dtype(plot_df[param_y])
        or plot_df[param_x].nunique() < 2
        or plot_df[param_y].nunique() < 2
    ):
        return None

    try:
        plot_df["_bin_x"] = pd.cut(
            plot_df[param_x], bins=min(bins, plot_df[param_x].nunique())
        )
        plot_df["_bin_y"] = pd.cut(
            plot_df[param_y], bins=min(bins, plot_df[param_y].nunique())
        )
    except ValueError:
        return None

    grid = (
        plot_df.groupby(["_bin_x", "_bin_y"], observed=True)[target_col]
        .agg(["mean", "count"])
        .reset_index()
    )
    if grid.empty:
        return None
    grid["x_mid"] = grid["_bin_x"].apply(lambda i: i.mid).astype(float)
    grid["y_mid"] = grid["_bin_y"].apply(lambda i: i.mid).astype(float)

    return (
        alt.Chart(grid)
        .mark_rect()
        .encode(
            x=alt.X("x_mid:O", title=param_x, sort="ascending"),
            y=alt.Y("y_mid:O", title=param_y, sort="ascending"),
            color=alt.Color(
                "mean:Q",
                title=f"Mean {target_label.lower()}",
                scale=alt.Scale(scheme="turbo", reverse=True),
            ),
            tooltip=[
                alt.Tooltip("x_mid:Q", title=param_x, format=".4g"),
                alt.Tooltip("y_mid:Q", title=param_y, format=".4g"),
                alt.Tooltip(
                    "mean:Q", title=f"Mean {target_label.lower()}", format=".5f"
                ),
                alt.Tooltip("count:Q", title="Trials in bin"),
            ],
        )
        .properties(height=height)
    )


@dataclass(frozen=True)
class _Projection:
    """A 2-D PCA projection plus the stats needed to calibrate its axes."""

    scores: np.ndarray  # trial coordinates, (n_trials, 2)
    loadings: np.ndarray  # per-parameter (PC1, PC2) direction, (n_params, 2)
    var_pct: np.ndarray  # variance explained by each of the two axes
    mean: np.ndarray  # per-parameter mean used to standardise
    std: np.ndarray  # per-parameter std used to standardise


def _pca_project(values: np.ndarray) -> _Projection | None:
    """Z-score *values* (n_trials x n_params) and project onto its top-2 PCs.

    The standardisation stats come back with the projection because reading a
    real parameter value off the plot requires undoing the z-scoring.
    ``None`` when there are fewer than 2 usable dimensions or 3 trials.
    """
    n_trials, n_params = values.shape
    if n_trials < 3 or n_params < 2:
        return None
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1.0
    z = (values - mean) / std

    cov = np.cov(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    pcs = eigvecs[:, :2]
    scores = z @ pcs
    total_var = eigvals.sum()
    var_pct = (eigvals[:2] / total_var * 100) if total_var > 0 else np.zeros(2)
    return _Projection(scores=scores, loadings=pcs, var_pct=var_pct, mean=mean, std=std)


def format_param_value(value: object) -> str:
    """Compact display of one sampled parameter value."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _relative_change(before: object, after: object) -> float:
    """How big a move this was, scale-free, for ranking purposes."""
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        denom = abs(float(before)) or 1.0
        return abs(float(after) - float(before)) / denom
    return 1.0  # categorical flip: always a notable move


def param_delta_text(prev: pd.Series, curr: pd.Series, param_names: list[str]) -> str:
    """Human-readable "what changed" between two consecutive trials.

    Every parameter that moved is listed, ranked by relative change so the
    dimensions that dominated the step read first.
    """
    moves: list[tuple[float, str]] = []
    for p in param_names:
        if p not in prev.index or p not in curr.index:
            continue
        before, after = prev[p], curr[p]
        if pd.isna(before) or pd.isna(after) or before == after:
            continue
        moves.append(
            (
                _relative_change(before, after),
                f"{p}: {format_param_value(before)} → {format_param_value(after)}",
            )
        )
    if not moves:
        return "(no parameter change)"

    moves.sort(key=lambda m: m[0], reverse=True)
    return " · ".join(text for _, text in moves)


def _delta_fields(param_names: list[str]) -> list[tuple[str, str]]:
    """``(vega_field, display_title)`` per parameter.

    Indexed keys rather than the parameter name itself: names like
    ``model.num_filters`` contain characters Vega treats as field-path
    separators, which would silently break the tooltip.
    """
    return [(f"d{i}", p) for i, p in enumerate(param_names)]


def _param_delta_columns(
    prev: pd.Series, curr: pd.Series, param_names: list[str]
) -> dict[str, str]:
    """One tooltip cell per parameter: ``before → after``, or ``—`` if untouched.

    Listing every parameter (not only the changed ones) keeps the tooltip
    rows in a fixed order across segments, so the eye can compare successive
    moves in the same position instead of re-reading a reshuffled list.
    """
    cells: dict[str, str] = {}
    for key, p in _delta_fields(param_names):
        if p not in prev.index or p not in curr.index:
            cells[key] = "—"
            continue
        before, after = prev[p], curr[p]
        if pd.isna(before) or pd.isna(after):
            cells[key] = "—"
        elif before == after:
            cells[key] = f"— ({format_param_value(before)})"
        else:
            cells[key] = f"{format_param_value(before)} → {format_param_value(after)}"
    return cells


def _axis_tick_values(values: pd.Series, max_ticks: int = 3) -> list[float]:
    """Real parameter values to calibrate an axis with.

    Small choice sets (``num_blocks`` ∈ {4, 5}) are labelled exactly; wider
    ranges get evenly spaced stops across what was actually sampled.
    """
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return []
    uniques = sorted(float(v) for v in clean.unique())
    if len(uniques) <= max_ticks + 1:
        return uniques
    return [float(v) for v in np.linspace(clean.min(), clean.max(), max_ticks)]


def _calibrate_axis(
    param: str,
    values: pd.Series,
    direction: np.ndarray,
    mean: float,
    std: float,
    limit: float,
) -> tuple[dict, list[dict]]:
    """Place one parameter's axis line and its real-value tick marks.

    Biplot calibration: the projection approximates a trial's standardised
    value for this parameter as ``score · direction``, so the point that reads
    a given value sits at ``z * direction / |direction|²`` along the axis.
    That spacing is what lets a raw number like 1e-5 be marked on a shared,
    unitless plane.
    """
    norm_sq = float(direction @ direction)
    unit = direction / (np.linalg.norm(direction) or 1.0)
    fmt_sci = pd.to_numeric(values, errors="coerce").abs().max() < _SCIENTIFIC_BELOW

    ticks: list[dict] = []
    for raw in _axis_tick_values(values):
        if norm_sq <= 1e-12:
            break
        position = ((raw - mean) / std) * direction / norm_sq
        if float(np.hypot(*position)) > limit:
            continue
        ticks.append(
            {
                "parameter": param,
                "pc1": float(position[0]),
                "pc2": float(position[1]),
                "label": f"{raw:.1e}" if fmt_sci else f"{raw:.4g}",
            }
        )

    # An axis nearly perpendicular to this plane has no usable ticks, but it
    # must still appear: a missing axis reads as "not searched".
    if ticks:
        far = max(ticks, key=lambda t: np.hypot(t["pc1"], t["pc2"]))
        end = np.array([far["pc1"], far["pc2"]])
    else:
        end = unit * limit
    # Ticks can fall on either side of the origin (a below-mean value maps to
    # a negative multiple of `direction`), so the label must be pushed further
    # out along the end point's *own* direction — pushing along +unit
    # unconditionally could pull it back toward, or past, the origin.
    end_norm = float(np.linalg.norm(end))
    end_unit = end / end_norm if end_norm > 1e-12 else unit
    label_pos = end + end_unit * limit * 0.08
    axis_row = {
        "parameter": param,
        "pc1": float(end[0]),
        "pc2": float(end[1]),
        "zero": 0.0,
        "label_pc1": float(label_pos[0]),
        "label_pc2": float(label_pos[1]),
        "magnitude": float(np.linalg.norm(direction)),
        "calibrated": bool(ticks),
    }
    return axis_row, ticks


def _pca_frames(
    df: pd.DataFrame, param_names: list[str], target_col: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray] | None:
    """Project trials into PC space with calibrated per-parameter axes.

    Returns ``(points, axes, ticks, variance %)``.
    """
    numeric_cols = [
        p
        for p in param_names
        if p in df.columns and pd.api.types.is_numeric_dtype(df[p])
    ]
    if len(numeric_cols) < 2:
        return None

    plot_df = df.dropna(subset=[target_col, *numeric_cols]).copy()
    proj = _pca_project(plot_df[numeric_cols].to_numpy(dtype=float))
    if proj is None:
        return None

    points_df = plot_df.reset_index(drop=True)
    points_df["pc1"] = proj.scores[:, 0]
    points_df["pc2"] = proj.scores[:, 1]

    spread = float(np.abs(proj.scores).max()) if proj.scores.size else 1.0
    limit = (spread or 1.0) * 1.15

    axis_rows, tick_rows = [], []
    for j, param in enumerate(numeric_cols):
        axis_row, ticks = _calibrate_axis(
            param,
            plot_df[param],
            proj.loadings[j],
            float(proj.mean[j]),
            float(proj.std[j]),
            limit,
        )
        axis_rows.append(axis_row)
        tick_rows.extend(ticks)

    return (
        points_df,
        pd.DataFrame(axis_rows),
        pd.DataFrame(tick_rows),
        proj.var_pct,
    )


def _trajectory_segments(
    points_df: pd.DataFrame,
    param_names: list[str],
    target_col: str,
    x_col: str = "pc1",
    y_col: str = "pc2",
) -> pd.DataFrame:
    """One row per consecutive trial pair: where the search moved, and why.

    *x_col* / *y_col* pick the plane the path is drawn in — PCA components
    or two real parameters — so both trajectory views share this logic.
    """
    if "trial" not in points_df.columns or len(points_df) < 2:
        return pd.DataFrame()
    if x_col not in points_df.columns or y_col not in points_df.columns:
        return pd.DataFrame()
    ordered = points_df.sort_values("trial").reset_index(drop=True)
    rows = []
    for i in range(1, len(ordered)):
        prev, curr = ordered.iloc[i - 1], ordered.iloc[i]
        changed = sum(
            1
            for p in param_names
            if p in prev.index
            and p in curr.index
            and not pd.isna(prev[p])
            and not pd.isna(curr[p])
            and prev[p] != curr[p]
        )
        rows.append(
            {
                "x": prev[x_col],
                "y": prev[y_col],
                "x_to": curr[x_col],
                "y_to": curr[y_col],
                "from_trial": prev["trial"],
                "to_trial": curr["trial"],
                "loss_to": curr[target_col],
                "loss_delta": curr[target_col] - prev[target_col],
                "changes": param_delta_text(prev, curr, param_names),
                "n_changed": f"{changed} of {len(param_names)}",
                **_param_delta_columns(prev, curr, param_names),
            }
        )
    return pd.DataFrame(rows)


LOSS_GRADIENT_COLORS = (
    "#1a9850",  # best
    "#a6d96a",
    "#fee08b",
    "#fc8d59",
    "#d73027",  # worst
)


def robust_loss_bounds(clean: pd.Series) -> tuple[float, float]:
    """Colour-ramp end points that ignore blown-up trials.

    A failed trial can score orders of magnitude above the rest; anchoring on
    min/max would then squeeze every ordinary trial into one colour, which is
    what makes a ramp look like just "red and green". The Tukey fence
    (median ± 1.5·IQR) tracks the bulk of the distribution instead, and holds
    up with only a handful of trials — where a high quantile still interpolates
    toward the outlier. Anything past the fence clamps to the end colour.
    """
    q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
    iqr = q3 - q1
    lo, hi = float(clean.min()), float(clean.max())
    if iqr > 0:
        lo = max(lo, q1 - 1.5 * iqr)
        hi = min(hi, q3 + 1.5 * iqr)
    if lo >= hi:  # every trial effectively tied
        lo, hi = (lo, lo + 1e-9) if lo == hi else (min(lo, hi), max(lo, hi) + 1e-9)
    return lo, hi


def _loss_gradient_scale(values: pd.Series) -> alt.Scale:
    """Five-stop green→yellow→red ramp anchored on the loss distribution."""
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return alt.Scale(range=list(LOSS_GRADIENT_COLORS))
    lo, hi = robust_loss_bounds(clean)
    domain = [float(v) for v in np.linspace(lo, hi, len(LOSS_GRADIENT_COLORS))]
    return alt.Scale(
        domain=domain, range=list(LOSS_GRADIENT_COLORS), clamp=True, type="linear"
    )


def _trajectory_segment_layer(
    segments: pd.DataFrame, param_names: list[str], scale: alt.Scale
) -> list[alt.Chart]:
    """Coloured path plus a fat invisible copy that makes it hoverable.

    A 2px rule is nearly impossible to hit with the cursor, so the tooltip
    lives on a transparent 14px-wide twin drawn over it.
    """
    tooltip = [
        alt.Tooltip("from_trial:N", title="From trial"),
        alt.Tooltip("to_trial:N", title="To trial"),
        alt.Tooltip("loss_to:Q", title="Loss after", format=".5f"),
        alt.Tooltip("loss_delta:Q", title="Loss change", format="+.5f"),
        alt.Tooltip("n_changed:N", title="Params changed"),
        *[
            alt.Tooltip(f"{key}:N", title=name)
            for key, name in _delta_fields(param_names)
            if key in segments.columns
        ],
    ]
    # Axes are owned by the points layer; leaving them on here would let Vega
    # title the shared axis after the raw "x"/"y" helper fields.
    position = {
        "x": alt.X("x:Q", axis=None),
        "y": alt.Y("y:Q", axis=None),
        "x2": "x_to:Q",
        "y2": "y_to:Q",
    }
    visible = (
        alt.Chart(segments)
        .mark_rule(strokeWidth=2, opacity=0.75)
        .encode(
            **position,
            color=alt.Color("loss_to:Q", scale=scale, legend=None),
            tooltip=tooltip,
        )
    )
    hover_target = (
        alt.Chart(segments)
        .mark_rule(strokeWidth=14, opacity=0.001, color="#000000")
        .encode(**position, tooltip=tooltip)
    )
    return [visible, hover_target]


def _param_vector_layers(
    axes_df: pd.DataFrame, ticks_df: pd.DataFrame, show_ticks: bool = True
) -> list[alt.Chart]:
    """Calibrated axis line, value ticks and name label for every parameter."""
    vec_tooltip = [
        alt.Tooltip("parameter:N", title="Parameter"),
        alt.Tooltip("magnitude:Q", title="Influence on PC1/PC2", format=".3f"),
    ]
    layers = [
        alt.Chart(axes_df)
        .mark_rule(color="#94a3b8", strokeWidth=1.1, opacity=0.8)
        .encode(x="zero:Q", y="zero:Q", x2="pc1:Q", y2="pc2:Q", tooltip=vec_tooltip),
        alt.Chart(axes_df)
        .mark_text(color="#0f172a", fontWeight="bold", fontSize=10)
        .encode(
            x="label_pc1:Q",
            y="label_pc2:Q",
            text="parameter:N",
            tooltip=vec_tooltip,
        ),
    ]
    if show_ticks and not ticks_df.empty:
        tick_tooltip = [
            alt.Tooltip("parameter:N", title="Parameter"),
            alt.Tooltip("label:N", title="Value"),
        ]
        layers.extend(
            [
                alt.Chart(ticks_df)
                .mark_point(
                    shape="stroke", size=45, strokeWidth=2, color="#64748b", angle=45
                )
                .encode(x="pc1:Q", y="pc2:Q", tooltip=tick_tooltip),
                alt.Chart(ticks_df)
                .mark_text(color="#475569", fontSize=8, dy=9)
                .encode(x="pc1:Q", y="pc2:Q", text="label:N", tooltip=tick_tooltip),
            ]
        )
    return layers


def numeric_param_names(df: pd.DataFrame, param_names: list[str]) -> list[str]:
    """Searched parameters that can carry a numeric axis."""
    return [
        p
        for p in param_names
        if p in df.columns and pd.api.types.is_numeric_dtype(df[p])
    ]


# Below this many distinct values a parameter is really a small choice set
# (num_blocks ∈ {4, 5}); tick exactly on those values rather than inventing
# fractional ones like 4.5 that the search could never have sampled.
_DISCRETE_TICK_LIMIT = 8
# A range this wide only reads sensibly on a log axis.
_LOG_SPAN_THRESHOLD = 50.0
# Below this magnitude plain decimals turn into a row of zeros (1e-05).
_SCIENTIFIC_BELOW = 0.01


def _param_axis_spec(values: pd.Series, title: str) -> tuple[alt.Scale, alt.Axis]:
    """Scale + ticks that suit one parameter's actual sampled values.

    Search dimensions differ by orders of magnitude — ``learning_rate`` at
    1e-5 next to ``num_blocks`` at 5 — so each axis picks its own scale type,
    tick positions and number format instead of sharing one default.
    """
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return alt.Scale(zero=False), alt.Axis(title=title)

    uniques = sorted(float(v) for v in clean.unique())
    fmt = ".1e" if clean.abs().max() < _SCIENTIFIC_BELOW else ".4g"

    if len(uniques) <= _DISCRETE_TICK_LIMIT:
        return (
            alt.Scale(zero=False, nice=False, padding=30),
            alt.Axis(title=title, values=uniques, format=fmt, grid=True),
        )

    positive = bool((clean > 0).all())
    span = (clean.max() / clean.min()) if positive else 1.0
    if positive and span >= _LOG_SPAN_THRESHOLD:
        return (
            alt.Scale(type="log", nice=False, padding=12),
            alt.Axis(title=title, format=fmt, grid=True),
        )
    return (
        alt.Scale(zero=False, padding=12),
        alt.Axis(title=title, format=fmt, tickCount=6, grid=True),
    )


def build_param_plane_chart(
    df: pd.DataFrame,
    param_x: str,
    param_y: str,
    param_names: list[str],
    height: int = 460,
) -> alt.Chart | None:
    """The search path plotted against two real parameters, with real ticks.

    The PCA view answers "how does the whole configuration move", but its
    axes carry no units. Here the axes *are* two chosen search dimensions at
    their sampled values, each with a scale suited to its own magnitude, so a
    point can be read directly as "lr 2e-5, 5 blocks — and that scored green".
    Consecutive trials stay connected, and hovering a segment still reports
    every parameter that changed, including ones not on either axis.
    """
    target_col, target_label = study_journal_service.hpo_target_column(df)
    needed = {param_x, param_y, target_col}
    if df.empty or not needed.issubset(df.columns):
        return None
    points_df = df.dropna(subset=[param_x, param_y, target_col]).reset_index(drop=True)
    if points_df.empty:
        return None

    color_scale = _loss_gradient_scale(points_df[target_col])
    x_scale, x_axis = _param_axis_spec(points_df[param_x], param_x)
    y_scale, y_axis = _param_axis_spec(points_df[param_y], param_y)

    layers: list[alt.Chart] = []
    segments = _trajectory_segments(
        points_df, param_names, target_col, x_col=param_x, y_col=param_y
    )
    if not segments.empty:
        layers.extend(_trajectory_segment_layer(segments, param_names, color_scale))

    other_params = [
        p
        for p in numeric_param_names(points_df, param_names)
        if p not in (param_x, param_y)
    ]
    layers.append(
        alt.Chart(points_df)
        .mark_circle(size=150, opacity=0.95, stroke="#1e293b", strokeWidth=0.7)
        .encode(
            x=alt.X(f"{param_x}:Q", scale=x_scale, axis=x_axis),
            y=alt.Y(f"{param_y}:Q", scale=y_scale, axis=y_axis),
            color=alt.Color(
                f"{target_col}:Q",
                title=f"{target_label} (green = better)",
                scale=color_scale,
                legend=alt.Legend(orient="right", gradientLength=200, format=".4g"),
            ),
            tooltip=[
                *(
                    [alt.Tooltip("trial:N", title="Trial")]
                    if "trial" in points_df.columns
                    else []
                ),
                alt.Tooltip(f"{target_col}:Q", title=target_label, format=".5f"),
                alt.Tooltip(f"{param_x}:Q", title=param_x, format=".4g"),
                alt.Tooltip(f"{param_y}:Q", title=param_y, format=".4g"),
                *[alt.Tooltip(f"{p}:Q", title=p, format=".4g") for p in other_params],
            ],
        )
    )

    if "trial" in points_df.columns:
        layers.append(
            alt.Chart(points_df)
            .mark_text(fontSize=9, dy=-14, color="#475569")
            .encode(
                x=alt.X(f"{param_x}:Q", scale=x_scale, axis=x_axis),
                y=alt.Y(f"{param_y}:Q", scale=y_scale, axis=y_axis),
                text="trial:N",
            )
        )

    return alt.layer(*layers).properties(height=height).interactive()


def build_search_trajectory_chart(
    df: pd.DataFrame,
    param_names: list[str],
    height: int = 460,
    show_ticks: bool = True,
) -> alt.Chart | None:
    """The whole search space as one calibrated vector space.

    Every numeric parameter is PCA-projected into a single plane, so a point's
    position encodes the entire configuration rather than one axis at a time,
    and every parameter keeps its own axis through the origin — carrying tick
    marks at its real sampled values. That calibration is what lets
    dimensions of wildly different magnitude (``learning_rate`` at 1e-5 next
    to ``num_blocks`` at 5) be read off the same unitless plane.

    Consecutive trials are joined in sampling order, and each connecting
    segment reports exactly which parameters the sampler changed to get there
    — hover a line to read the move. Points and lines run red → yellow →
    green by the study's objective (lower is better), so a converging run
    shows as a path that greens as it goes.
    """
    if df.empty or not param_names:
        return None
    target_col, target_label = study_journal_service.hpo_target_column(df)
    if target_col not in df.columns:
        return None

    frames = _pca_frames(df, param_names, target_col)
    if frames is None:
        return None
    points_df, axes_df, ticks_df, var_pct = frames

    zero_df = pd.DataFrame({"zero": [0.0]})
    dashed = {"color": "#cbd5e1", "strokeDash": [4, 4]}
    layers: list[alt.Chart] = [
        alt.Chart(zero_df).mark_rule(**dashed).encode(y="zero:Q"),
        alt.Chart(zero_df).mark_rule(**dashed).encode(x="zero:Q"),
    ]

    color_scale = _loss_gradient_scale(points_df[target_col])

    segments = _trajectory_segments(points_df, param_names, target_col)
    if not segments.empty:
        layers.extend(_trajectory_segment_layer(segments, param_names, color_scale))

    trial_tooltip = (
        [alt.Tooltip("trial:N", title="Trial")] if "trial" in points_df.columns else []
    )
    layers.append(
        alt.Chart(points_df)
        .mark_circle(size=150, opacity=0.95, stroke="#1e293b", strokeWidth=0.7)
        .encode(
            x=alt.X("pc1:Q", title=f"PC1 ({var_pct[0]:.0f}% of variance)"),
            y=alt.Y("pc2:Q", title=f"PC2 ({var_pct[1]:.0f}% of variance)"),
            color=alt.Color(
                f"{target_col}:Q",
                title=f"{target_label} (green = better)",
                scale=color_scale,
                legend=alt.Legend(orient="right", gradientLength=200, format=".4g"),
            ),
            tooltip=[
                *trial_tooltip,
                alt.Tooltip(f"{target_col}:Q", title=target_label, format=".5f"),
                *[
                    alt.Tooltip(f"{p}:Q", title=p, format=".4g")
                    for p in param_names
                    if p in points_df.columns
                    and pd.api.types.is_numeric_dtype(points_df[p])
                ],
            ],
        )
    )

    if "trial" in points_df.columns:
        layers.append(
            alt.Chart(points_df)
            .mark_text(fontSize=9, dy=-14, color="#475569")
            .encode(x="pc1:Q", y="pc2:Q", text="trial:N")
        )

    layers.extend(_param_vector_layers(axes_df, ticks_df, show_ticks=show_ticks))

    return alt.layer(*layers).properties(height=height).interactive()
