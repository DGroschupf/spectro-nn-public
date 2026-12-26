"""Plotly figures for per-patient metric distributions.

A cohort of a dozen patients is not summarised by a bar with an error whisker.
The mean hides which patients the model failed, whether it improved *every*
patient or only won on average, and whether a good score comes from a tight
distribution or from two outliers cancelling.  These builders show the spread
and keep the patient identity attached.

Every figure carries the metric's ideal value as a reference line, taken from
:mod:`spectro_ui.services.metric_catalog`, so a chart can be read without
remembering which way each metric points.

Builders are pure — they take tidy frames and return figures, no ``st.``
calls — so the layout decisions in ``pages/compare.py`` stay separable from
the chart definitions and both can be tested.

Expected frame columns (as produced by ``metric_service``):
``run, patient_id, organ, metric, value, source`` with ``source`` in
``{"output", "input"}``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from spectro_ui.services import colors
from spectro_ui.services import metric_catalog as mc

# Signed-gain scale: red = the model moved this patient away from the ideal,
# green = toward it. Diverging around 0 because 0 is the meaningful midpoint.
GAIN_SCALE = "RdYlGn"

# Reference lines are drawn in a mid grey with transparency rather than a flat
# colour: it is the one element that has to stay legible against both the light
# and the dark Streamlit theme, and neither black nor white does.
_IDEAL_LINE = {"color": "rgba(130,130,130,0.9)", "width": 2, "dash": "dash"}
_ZERO_LINE = {"color": "rgba(130,130,130,0.9)", "width": 1}
_EMPTY_NOTE = "No data for the current selection."

# Paired-slope line colours — the same green/red the scorecard grades with, so
# "improved" means one colour across the whole page.
_IMPROVED_COLOR = colors.STATUS_COLOR["good"]
_REGRESSED_COLOR = colors.STATUS_COLOR["poor"]


def empty_figure(message: str = _EMPTY_NOTE) -> go.Figure:
    """Placeholder that says why a panel is blank instead of rendering nothing."""
    fig = go.Figure()
    fig.add_annotation(
        text=message, showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5
    )
    fig.update_layout(
        xaxis={"visible": False}, yaxis={"visible": False}, height=220, margin=_MARGIN
    )
    return fig


_MARGIN = {"l": 60, "r": 20, "t": 50, "b": 40}


def _add_ideal_line(fig: go.Figure, spec: mc.MetricSpec) -> None:
    """Draw the metric's target, the anchor every panel is read against.

    The line comes with the band that counts as *on target* behind it, so a
    box plot answers "is this run good enough" without the reader having to
    remember what a tolerable RC is for each metric.  Both are skipped for
    metrics with no defined target — there is nothing honest to draw.
    """
    if spec.ideal is None:
        return
    half_width = (1.0 - mc.GOOD_SCORE) * spec.tolerance_or_default
    fig.add_hrect(
        y0=spec.ideal - half_width,
        y1=spec.ideal + half_width,
        fillcolor=colors.with_alpha(colors.STATUS_COLOR["good"], 0.10),
        line_width=0,
        layer="below",
    )
    fig.add_hline(
        y=spec.ideal,
        line=_IDEAL_LINE,
        annotation_text=f"ideal {spec.ideal:g}{spec.unit}",
        annotation_position="top left",
    )


def _axis_title(spec: mc.MetricSpec) -> str:
    arrow = {
        mc.LOWER: " (lower is better)",
        mc.HIGHER: " (higher is better)",
        mc.CLOSE_TO_1: " (1.0 is exact)",
    }.get(spec.direction, "")
    return f"{spec.label}{arrow}"


# ---------------------------------------------------------------------------
# Distribution — the default view for a metric over a cohort
# ---------------------------------------------------------------------------


def distribution_figure(
    df: pd.DataFrame,
    metric: str,
    color_map: dict[str, str] | None = None,
    group_col: str = "organ",
    height: int = 420,
) -> go.Figure:
    """Box + every patient as a point, grouped by region and coloured by run.

    ``boxmean="sd"`` overlays the mean and ±1 SD on the median box, so the
    number quoted in a paper (the mean) and the number that describes the
    cohort (the median) are visible together — they diverge exactly when the
    cohort has an outlier worth knowing about.
    """
    spec = mc.resolve(metric)
    sub = df[df["metric"] == metric]
    if sub.empty:
        return empty_figure(f"No per-patient values for {spec.label}.")

    sub = sub.copy()
    sub["region"] = sub[group_col].map(mc.organ_label)
    order = [
        mc.organ_label(o) for o in mc.sort_organs(sub[group_col].unique().tolist())
    ]

    fig = px.box(
        sub,
        x="region",
        y="value",
        color="series",
        points="all",
        category_orders={"region": order},
        color_discrete_map=color_map or {},
        hover_data=["patient_id"],
    )
    fig.update_traces(boxmean="sd", jitter=0.4, pointpos=0)
    _add_ideal_line(fig, spec)
    fig.update_layout(
        title=spec.label,
        yaxis_title=_axis_title(spec),
        xaxis_title=None,
        height=height,
        margin=_MARGIN,
        boxmode="group",
        legend={"orientation": "h", "y": -0.18, "title": None},
    )
    return fig


def per_patient_bar_figure(
    df: pd.DataFrame,
    metric: str,
    color_map: dict[str, str] | None = None,
    height: int = 420,
) -> go.Figure:
    """The same values as a bar per patient, ordered worst-first.

    The distribution answers "how does the cohort look"; this answers "which
    patient is it".  Sorting by distance from the ideal rather than by patient
    id puts the cases worth investigating on the left instead of scattering
    them through an alphabetical axis.
    """
    spec = mc.resolve(metric)
    sub = df[df["metric"] == metric]
    if sub.empty:
        return empty_figure(f"No per-patient values for {spec.label}.")

    sub = sub.copy()
    sub["region"] = sub["organ"].map(mc.organ_label)
    predicted = sub[sub["source"] == "output"]
    ranked = (
        predicted.assign(offset=predicted["value"].map(spec.distance_to_ideal))
        .groupby("patient_id")["offset"]
        .mean()
        .sort_values(ascending=False)
    )
    order = [str(pid) for pid in ranked.index] if not ranked.empty else None

    fig = px.bar(
        sub,
        x="patient_id",
        y="value",
        color="series",
        barmode="group",
        facet_row="region" if sub["region"].nunique() > 1 else None,
        category_orders={"patient_id": order} if order else None,
        color_discrete_map=color_map or {},
    )
    _add_ideal_line(fig, spec)
    fig.update_layout(
        title=f"{spec.label} — per patient, furthest from target first",
        yaxis_title=_axis_title(spec),
        xaxis_title=None,
        height=height + 120 * max(0, sub["region"].nunique() - 1),
        margin=_MARGIN,
        legend={"orientation": "h", "y": -0.25, "title": None},
    )
    return fig


# ---------------------------------------------------------------------------
# Paired input → prediction
# ---------------------------------------------------------------------------


def paired_slope_figure(
    paired: pd.DataFrame,
    metric: str,
    height: int = 440,
) -> go.Figure:
    """One line per patient from their input value to their predicted value.

    Answers the question a grouped bar chart structurally cannot: did the
    model improve *every* patient, or did a big win on two of them carry a
    cohort mean while the rest got worse?  Lines are coloured by that per
    patient — green improved, red regressed.

    ``paired`` needs columns ``patient_id, input, output, gain`` (see
    :func:`paired_frame`).
    """
    spec = mc.resolve(metric)
    if paired.empty:
        return empty_figure(f"No paired input/prediction values for {spec.label}.")

    fig = go.Figure()
    for row in paired.itertuples():
        improved = row.gain > 0
        fig.add_trace(
            go.Scatter(
                x=["Input", "Prediction"],
                y=[row.input, row.output],
                mode="lines+markers",
                name=str(row.patient_id),
                line={
                    "color": _IMPROVED_COLOR if improved else _REGRESSED_COLOR,
                    "width": 1.5,
                },
                marker={"size": 7},
                opacity=0.75,
                hovertemplate=(
                    f"<b>{row.patient_id}</b><br>%{{x}}: %{{y:.3f}}"
                    f"<br>gain: {row.gain:+.3f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    _add_ideal_line(fig, spec)

    improved_n = int((paired["gain"] > 0).sum())
    fig.update_layout(
        title=f"{spec.label} — {improved_n}/{len(paired)} patients improved",
        yaxis_title=_axis_title(spec),
        height=height,
        margin=_MARGIN,
    )
    return fig


def paired_frame(df: pd.DataFrame, metric: str, organ: str, run: str) -> pd.DataFrame:
    """Per-patient ``input``/``output`` pair plus signed gain for one metric.

    Gain is normalized to "higher is better" by the metric's own spec, so a
    positive number means the model helped whether the metric wants to go up,
    go down, or land on 1.
    """
    spec = mc.resolve(metric)
    sub = df[
        (df["metric"] == metric) & (df["organ"] == organ) & (df["run"] == run)
    ].copy()
    if sub.empty:
        return pd.DataFrame(columns=["patient_id", "input", "output", "gain"])

    wide = (
        sub.pivot_table(
            index="patient_id", columns="source", values="value", aggfunc="mean"
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    for column in ("input", "output"):
        if column not in wide:
            wide[column] = np.nan
    wide = wide.dropna(subset=["input", "output"])
    wide["gain"] = [
        spec.gain(before, after)
        for before, after in zip(wide["input"], wide["output"], strict=True)
    ]
    return wide[["patient_id", "input", "output", "gain"]]


# ---------------------------------------------------------------------------
# Gain — "did the model help?" on one common scale
# ---------------------------------------------------------------------------


def gain_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Signed improvement per (run, patient, organ, metric). Positive = better.

    Every metric is mapped onto the same "higher is better" axis, which is
    what makes a single heatmap across mixed metrics readable at all.  Rows
    where the metric has no defined target (raw contrast, lesion volume) come
    back as NaN rather than a made-up direction.
    """
    needed = {"run", "patient_id", "organ", "metric", "value", "source"}
    if df.empty or not needed <= set(df.columns):
        return pd.DataFrame(
            columns=["run", "patient_id", "organ", "metric", "input", "output", "gain"]
        )

    wide = (
        df.pivot_table(
            index=["run", "patient_id", "organ", "metric"],
            columns="source",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    for column in ("input", "output"):
        if column not in wide:
            wide[column] = np.nan
    wide["gain"] = [
        mc.resolve(metric).gain(before, after)
        for metric, before, after in zip(
            wide["metric"], wide["input"], wide["output"], strict=True
        )
    ]
    return wide


def gain_distribution_figure(
    gains: pd.DataFrame,
    color_map: dict[str, str] | None = None,
    height: int = 420,
) -> go.Figure:
    """Per-patient improvement for several metrics at once, zero-anchored.

    Because gain is sign-normalized, metrics that individually point in
    different directions share one axis: everything above the zero line is
    the model helping.  A box straddling zero is the signal that a cohort
    mean is hiding regressions.
    """
    if gains.empty or gains["gain"].isna().all():
        return empty_figure("No metric in this selection has a defined target value.")

    sub = gains.dropna(subset=["gain"]).copy()
    sub["axis"] = [
        mc.qualified_label(organ, metric)
        for organ, metric in zip(sub["organ"], sub["metric"], strict=True)
    ]
    fig = px.box(
        sub,
        x="axis",
        y="gain",
        color="run",
        points="all",
        color_discrete_map=color_map or {},
        hover_data=["patient_id"],
    )
    fig.update_traces(jitter=0.4, pointpos=0)
    fig.add_hline(
        y=0,
        line=_ZERO_LINE,
        annotation_text="no change vs input",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Improvement over the uncorrected input, per patient",
        yaxis_title="gain toward ideal (positive = better)",
        xaxis_title=None,
        height=height,
        margin=_MARGIN,
        boxmode="group",
        legend={"orientation": "h", "y": -0.25, "title": None},
    )
    return fig


def gain_heatmap_figure(
    gains: pd.DataFrame,
    run: str,
    height: int = 460,
) -> go.Figure:
    """Patients × metrics grid of signed gain — the "who is the outlier" view.

    Scanning a dozen box plots for one bad patient is slow; a row that is red
    all the way across is instant.  Colour is symmetric around zero so the
    midpoint is "unchanged", not "cohort average".
    """
    sub = gains[(gains["run"] == run)].dropna(subset=["gain"])
    if sub.empty:
        return empty_figure(f"No comparable input/prediction pairs for {run}.")

    sub = sub.copy()
    sub["axis"] = [
        mc.qualified_label(organ, metric)
        for organ, metric in zip(sub["organ"], sub["metric"], strict=True)
    ]
    grid = sub.pivot_table(
        index="patient_id", columns="axis", values="gain", aggfunc="mean"
    )
    # Worst patients first — the ones worth opening in the viewer.
    grid = grid.loc[grid.mean(axis=1).sort_values().index]
    limit = float(np.nanmax(np.abs(grid.to_numpy()))) or 1.0

    fig = px.imshow(
        grid,
        color_continuous_scale=GAIN_SCALE,
        zmin=-limit,
        zmax=limit,
        aspect="auto",
        labels={"color": "gain"},
    )
    fig.update_layout(
        title=f"{run} — gain per patient (worst first)",
        height=height,
        margin={"l": 140, "r": 20, "t": 50, "b": 120},
        xaxis_title=None,
        yaxis_title=None,
    )
    return fig


# ---------------------------------------------------------------------------
# Recovery vs lesion volume — the partial-volume curve
# ---------------------------------------------------------------------------

_MIN_LESIONS_FOR_TREND = 6
_MAX_TREND_BINS = 6


def _binned_median(
    volumes: pd.Series, values: pd.Series, color: str | None = None
) -> go.Scatter | None:
    """Median value per log-spaced volume bin, or None if too few lesions.

    A LOWESS smoother would pull in statsmodels for one chart; binned medians
    need nothing, are the form recovery-vs-size curves are normally published
    in, and are far less willing to invent a trend out of eight lesions.
    """
    vol = np.asarray(volumes, dtype=float)
    val = np.asarray(values, dtype=float)
    keep = np.isfinite(vol) & np.isfinite(val) & (vol > 0)
    vol, val = vol[keep], val[keep]
    if vol.size < _MIN_LESIONS_FOR_TREND or vol.min() >= vol.max():
        return None

    n_bins = min(_MAX_TREND_BINS, max(2, vol.size // 3))
    edges = np.geomspace(vol.min(), vol.max() * 1.001, n_bins + 1)
    assigned = np.clip(np.digitize(vol, edges) - 1, 0, n_bins - 1)
    points = [
        (float(np.median(vol[assigned == b])), float(np.median(val[assigned == b])))
        for b in range(n_bins)
        if np.any(assigned == b)
    ]
    if len(points) < 2:
        return None
    return go.Scatter(
        x=[p[0] for p in points],
        y=[p[1] for p in points],
        mode="lines+markers",
        line={"width": 3, "dash": "dot", "color": color},
        marker={"symbol": "diamond", "size": 11, "color": color},
        hovertemplate="≈%{x:.1f} mL: median %{y:.3f}<extra></extra>",
    )


def rc_vs_volume_figure(
    df: pd.DataFrame,
    metric: str = "rc_lesionmap",
    color_map: dict[str, str] | None = None,
    height: int = 460,
) -> go.Figure:
    """Recovery against lesion size, one point per lesion.

    Partial-volume error is a function of size, so a single pooled lesion RC
    averages a well-recovered 20 mL lesion with a hopeless 0.5 mL one and
    reports something true of neither.  This is the curve that says at what
    size the correction stops working — and it is the only chart here where
    the per-lesion ``lesion_N`` blocks are meaningful, since those indices are
    per patient and must never be averaged across the cohort.
    """
    spec = mc.resolve(metric)
    lesions = df[df["organ"].map(mc.is_lesion_instance) & (df["source"] == "output")]
    if lesions.empty:
        return empty_figure(
            "No per-lesion blocks in this run — needs the evaluator's "
            "lesion_1, lesion_2, … metrics."
        )

    wide = (
        lesions.pivot_table(
            index=["run", "patient_id", "organ"],
            columns="metric",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    if metric not in wide or "volume_ml" not in wide:
        return empty_figure(
            f"Per-lesion blocks carry no {metric} / volume_ml pair to plot."
        )
    wide = wide.dropna(subset=[metric, "volume_ml"])
    if wide.empty:
        return empty_figure(f"No lesion has both a volume and a {spec.label}.")

    fig = px.scatter(
        wide,
        x="volume_ml",
        y=metric,
        color="run",
        log_x=True,
        color_discrete_map=color_map or {},
        hover_data=["patient_id", "organ"],
    )
    fig.update_traces(marker={"size": 9, "opacity": 0.75})
    for run_name, group in wide.groupby("run"):
        trend = _binned_median(
            group["volume_ml"], group[metric], (color_map or {}).get(str(run_name))
        )
        if trend is not None:
            fig.add_trace(trend.update(name=f"{run_name} (binned median)"))
    _add_ideal_line(fig, spec)
    fig.update_layout(
        title=f"{spec.label} vs lesion volume ({len(wide)} lesions)",
        xaxis_title="lesion volume (mL, log scale)",
        yaxis_title=_axis_title(spec),
        height=height,
        margin=_MARGIN,
        legend={"orientation": "h", "y": -0.18, "title": None},
    )
    return fig


# ---------------------------------------------------------------------------
# Headline scorecard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Headline:
    """One scorecard tile: where the cohort sits and whether the model helped."""

    organ: str
    metric: str
    spec: mc.MetricSpec
    median: float
    iqr: float
    n: int
    gain: float
    improved: int
    total: int
    #: Per-patient predicted values, patient order, for the tile's sparkline.
    #: A median alone cannot show that one patient sits far outside the rest.
    values: tuple[float, ...] = ()
    #: Cohort median of the uncorrected input, so a tile can say what the
    #: prediction is an improvement *on*.  NaN when the source carries no
    #: input side.
    input_median: float = float("nan")

    @property
    def label(self) -> str:
        """Organ-qualified display name of the metric."""
        return mc.qualified_label(self.organ, self.metric)

    @property
    def value_text(self) -> str:
        """The cohort median, in the metric's own unit."""
        return self.spec.format(self.median)

    @property
    def score(self) -> float:
        """0–1 distance-from-ideal score of the cohort median."""
        return self.spec.score(self.median)

    @property
    def status(self) -> str:
        """``good``/``fair``/``poor``/``unknown`` band, for colouring the tile."""
        return self.spec.status(self.median)

    @property
    def status_color(self) -> str:
        """Streamlit colour name for the tile's status badge."""
        return colors.STATUS_STREAMLIT_COLOR[self.status]

    @property
    def status_text(self) -> str:
        """Human label of the median's status."""
        return colors.STATUS_LABEL[self.status]

    @property
    def input_text(self) -> str:
        """The uncorrected input's median, in the metric's own unit."""
        return self.spec.format(self.input_median)

    @property
    def spread_text(self) -> str:
        """IQR, because a median alone cannot say how consistent the cohort is."""
        if self.iqr != self.iqr:
            return f"n={self.n}"
        return f"IQR {self.spec.format(self.iqr).lstrip()} · n={self.n}"

    @property
    def delta_text(self) -> str | None:
        """Median gain over the input, in the metric's own unit.

        Kept to an ASCII sign: ``st.metric`` colours the delta by parsing the
        leading character, so a typographic minus would paint a regression
        green.
        """
        if self.gain != self.gain:
            return None
        return f"{self.gain:+.{self.spec.decimals}f}{self.spec.unit}"


def headline_rows(per_df: pd.DataFrame, run: str) -> list[Headline]:
    """Scorecard tiles for one run, in the catalog's headline order.

    Median rather than mean: these are mostly ratios over a cohort of a dozen
    patients, where one small-denominator case drags a mean somewhere no
    patient actually is.
    """
    if per_df.empty:
        return []
    sub = per_df[per_df["run"] == run]
    if sub.empty:
        return []

    gains = gain_frame(sub)
    available = {
        (organ, metric)
        for organ, metric in zip(sub["organ"], sub["metric"], strict=True)
    }
    rows: list[Headline] = []
    for organ, metric in mc.headline_defaults(available):
        predicted = sub[
            (sub["organ"] == organ)
            & (sub["metric"] == metric)
            & (sub["source"] == "output")
        ]
        values = predicted.sort_values("patient_id")["value"].dropna()
        if values.empty:
            continue
        uncorrected = sub[
            (sub["organ"] == organ)
            & (sub["metric"] == metric)
            & (sub["source"] == "input")
        ]["value"].dropna()
        paired = gains[(gains["organ"] == organ) & (gains["metric"] == metric)][
            "gain"
        ].dropna()
        rows.append(
            Headline(
                organ=organ,
                metric=metric,
                spec=mc.resolve(metric),
                median=float(values.median()),
                iqr=float(values.quantile(0.75) - values.quantile(0.25)),
                n=int(values.size),
                gain=float(paired.median()) if not paired.empty else float("nan"),
                improved=int((paired > 0).sum()),
                total=int(paired.size),
                values=tuple(float(v) for v in values),
                input_median=float(uncorrected.median())
                if not uncorrected.empty
                else float("nan"),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Scoring — every metric on one absolute 0–1 axis
# ---------------------------------------------------------------------------


def score_frame(
    per_df: pd.DataFrame,
    axes: list[tuple[str, str]],
    sources: tuple[str, ...] = ("output",),
) -> pd.DataFrame:
    """Per-run cohort median and 0–1 score for each ``(organ, metric)`` axis.

    Columns: ``run, organ, metric, axis, source, median, score``.  Axes whose
    metric has no target value (raw contrast, lesion volume) are dropped —
    there is nothing to score them against.

    ``sources`` selects which side of each record to score.  Scoring the
    ``input`` alongside the ``output`` is what lets a chart show the distance
    the model actually closed: a 0.85 means nothing until you can see it
    started at 0.30.
    """
    columns = ["run", "organ", "metric", "axis", "source", "median", "score"]
    if per_df.empty or not axes:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    for organ, metric in axes:
        spec = mc.resolve(metric)
        if spec.ideal is None:
            continue
        for source in sources:
            sub = per_df[
                (per_df["organ"] == organ)
                & (per_df["metric"] == metric)
                & (per_df["source"] == source)
            ]
            if sub.empty:
                continue
            for run, median in sub.groupby("run")["value"].median().items():
                rows.append(
                    {
                        "run": str(run),
                        "organ": organ,
                        "metric": metric,
                        "axis": mc.qualified_label(organ, metric),
                        "source": source,
                        "median": float(median),
                        "score": spec.score(float(median)),
                    }
                )
    return pd.DataFrame(rows, columns=columns)


#: Vertical room one metric row gets for its per-run lanes.
_ROW_SPAN = 0.62


def _run_offsets(runs: list[str]) -> dict[str, float]:
    """Vertical lane per run inside one metric row, centred on the tick."""
    if len(runs) == 1:
        return {runs[0]: 0.0}
    step = _ROW_SPAN / (len(runs) - 1)
    return {run: -_ROW_SPAN / 2 + i * step for i, run in enumerate(runs)}


def axis_coverage(
    per_df: pd.DataFrame, axes: list[tuple[str, str]]
) -> dict[str, list[str]]:
    """``run -> axes it has no predicted value for``.

    A run that never measured a metric simply has no marker on that row, which
    is indistinguishable from a chart that only plots one run.  The page has to
    be able to say which of the two it is.
    """
    scored = score_frame(per_df, axes)
    if scored.empty:
        return {}
    predicted = scored[scored["source"] == "output"]
    wanted = list(dict.fromkeys(predicted["axis"]))
    missing: dict[str, list[str]] = {}
    for run in sorted(per_df["run"].astype(str).unique()):
        have = set(predicted[predicted["run"] == run]["axis"])
        absent = [axis for axis in wanted if axis not in have]
        if absent:
            missing[run] = absent
    return missing


def scorecard_figure(
    per_df: pd.DataFrame,
    axes: list[tuple[str, str]],
    color_map: dict[str, str] | None = None,
    height: int | None = None,
) -> go.Figure:
    """Input → prediction on one absolute 0–1 axis, with the target at 1.0.

    A bare prediction score cannot be read: 0.85 is a triumph on a metric that
    started at 0.30 and a regression on one that started at 0.95.  Each row is
    therefore the segment the model travelled — hollow marker where the
    uncorrected input sat, filled marker where the prediction landed, target
    at the right-hand end — so "how far is it from the target" and "how much
    of that gap did the model close" are the same picture.

    Runs get their own lane inside a metric's row, so several runs stay
    comparable without their markers landing on top of each other.
    """
    scored = score_frame(per_df, axes, sources=("output", "input"))
    if scored.empty:
        return empty_figure(
            "None of the selected metrics has a target value to score against."
        )

    labels = list(dict.fromkeys(scored["axis"]))
    # A horizontal chart stacks its first category at the bottom; the caller's
    # order is a priority order, so it has to read top-down.
    row_of = {label: len(labels) - 1 - i for i, label in enumerate(labels)}
    runs = sorted(scored["run"].unique())
    offset_of = _run_offsets(runs)
    palette = color_map or {}

    fig = go.Figure()
    for run in runs:
        group = scored[scored["run"] == run]
        color = palette.get(run, colors.PALETTE[0])
        pred = group[group["source"] == "output"].set_index("axis")
        start_point = group[group["source"] == "input"].set_index("axis")
        shared = [label for label in labels if label in pred.index]

        _add_gap_connectors(
            fig, shared, pred, start_point, row_of, offset_of[run], color
        )
        _add_source_markers(
            fig, shared, start_point, row_of, offset_of[run], color, run, is_input=True
        )
        _add_source_markers(
            fig, shared, pred, row_of, offset_of[run], color, run, is_input=False
        )

    # The old lone line at GOOD_SCORE read as "the target is here", which it
    # is not: it is the threshold above which a metric counts as on target.
    # Shading it as a band that *ends* at the target, and marking the target
    # itself, is the same language the distribution panels use.
    fig.add_vrect(
        x0=mc.GOOD_SCORE,
        x1=1.0,
        fillcolor=colors.with_alpha(colors.STATUS_COLOR["good"], 0.12),
        line_width=0,
        layer="below",
        annotation_text="on target",
        annotation_position="top left",
    )
    fig.add_vline(
        x=1.0,
        line=_IDEAL_LINE,
        annotation_text="target",
        annotation_position="top",
    )
    fig.update_layout(
        title="Scorecard — how far each run closed the gap to the target",
        xaxis={
            "title": "score (1.0 = on the metric's target)",
            "range": [-0.02, 1.18],
            "tickvals": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        },
        yaxis={
            "tickmode": "array",
            "tickvals": [row_of[label] for label in labels],
            "ticktext": labels,
            "range": [-0.7, len(labels) - 0.3],
        },
        height=height or max(280, 90 + 46 * len(labels)),
        margin={"l": 210, "r": 40, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.15, "title": None},
        hovermode="closest",
    )
    return fig


def _add_gap_connectors(
    fig: go.Figure,
    labels: list[str],
    pred: pd.DataFrame,
    start_point: pd.DataFrame,
    row_of: dict[str, int],
    offset: float,
    color: str,
) -> None:
    """The segment from the input score to the predicted one, per metric row."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for label in labels:
        if label not in start_point.index:
            continue
        xs += [
            float(start_point.loc[label, "score"]),
            float(pred.loc[label, "score"]),
            None,
        ]
        ys += [row_of[label] + offset, row_of[label] + offset, None]
    if not xs:
        return
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={"color": color, "width": 4},
            opacity=0.45,
            hoverinfo="skip",
            showlegend=False,
        )
    )


def _add_source_markers(
    fig: go.Figure,
    labels: list[str],
    frame: pd.DataFrame,
    row_of: dict[str, int],
    offset: float,
    color: str,
    run: str,
    *,
    is_input: bool,
) -> None:
    """Where one side of the comparison sits: hollow for input, filled for pred."""
    rows = [label for label in labels if label in frame.index]
    if not rows:
        return
    fig.add_trace(
        go.Scatter(
            x=[float(frame.loc[label, "score"]) for label in rows],
            y=[row_of[label] + offset for label in rows],
            mode="markers" if is_input else "markers+text",
            marker={
                "size": 12 if is_input else 15,
                "color": colors.lighten(color, 0.55) if is_input else color,
                "symbol": "circle-open" if is_input else "circle",
                "line": {"color": color, "width": 2},
            },
            text=None
            if is_input
            else [
                mc.resolve(str(frame.loc[label, "metric"])).format(
                    float(frame.loc[label, "median"])
                )
                for label in rows
            ],
            textposition="middle right",
            name=f"{run} ({'input' if is_input else 'pred'})",
            customdata=[
                [
                    mc.resolve(str(frame.loc[label, "metric"])).format(
                        float(frame.loc[label, "median"])
                    )
                ]
                for label in rows
            ],
            hovertemplate=(
                f"{run} — {'uncorrected input' if is_input else 'prediction'}"
                "<br>%{customdata[0]}<br>score %{x:.2f}<extra></extra>"
            ),
        )
    )


# ---------------------------------------------------------------------------
# Profile radar
# ---------------------------------------------------------------------------


def profile_radar_figure(
    per_df: pd.DataFrame,
    axes: list[tuple[str, str]],
    color_map: dict[str, str] | None = None,
    height: int = 520,
) -> go.Figure:
    """Run profile where a bigger shape is unambiguously a better run.

    Each axis is ``MetricSpec.score`` — an *absolute* distance-from-ideal
    score, not a ranking against the other runs on screen.  The relative
    version this replaces was degenerate wherever it mattered most: with one
    run selected every axis scored 0 and the polygon collapsed to a dot at the
    centre, and with two runs the worse one was pinned to 0 on every axis
    whether it missed by 0.01 or by 1.0.

    The uncorrected input is drawn as a dashed polygon inside the prediction's,
    so the area between the two shapes is what the model added — a prediction
    shape on its own cannot say whether it is an achievement or the input's.
    """
    if per_df.empty or not axes:
        return empty_figure("Pick at least one axis.")

    scored = score_frame(per_df, axes, sources=("output", "input"))
    if scored.empty:
        return empty_figure(
            "None of the selected axes has a defined target value to score against."
        )

    labels = list(dict.fromkeys(scored[scored["source"] == "output"]["axis"]))
    if len(labels) < 3:
        return empty_figure(
            "A radar needs at least three axes — pick more metrics, or read "
            "the scorecard above."
        )

    fig = go.Figure()
    for run in sorted(scored["run"].unique()):
        group = scored[scored["run"] == run]
        color = (color_map or {}).get(str(run))
        for source in ("input", "output"):
            side = group[group["source"] == source]
            if side.empty:
                continue
            _add_radar_polygon(fig, labels, side, str(run), color, source)

    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
        title="Run profile — 1.0 is on target on that axis",
        height=height,
        margin={"l": 70, "r": 70, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.1, "title": None},
    )
    return fig


def _add_radar_polygon(
    fig: go.Figure,
    labels: list[str],
    side: pd.DataFrame,
    run: str,
    color: str | None,
    source: str,
) -> None:
    """One closed polygon for a run's prediction or its uncorrected input."""
    score_by_axis = dict(zip(side["axis"], side["score"], strict=True))
    # The raw median stays on the hover: a score of 0.6 is only actionable
    # once you can see it came from an RC of 1.12.
    text_by_axis = {
        axis: mc.resolve(metric).format(median)
        for axis, metric, median in zip(
            side["axis"], side["metric"], side["median"], strict=True
        )
    }
    closed = [*labels, labels[0]]
    is_input = source == "input"
    fig.add_trace(
        go.Scatterpolar(
            r=[score_by_axis.get(label, 0.0) for label in closed],
            theta=closed,
            name=f"{run} ({'input' if is_input else 'pred'})",
            fill=None if is_input else "toself",
            fillcolor=colors.with_alpha(color, 0.25)
            if color and not is_input
            else None,
            line={
                "color": colors.lighten(color, 0.35) if color and is_input else color,
                "width": 2,
                "dash": "dot" if is_input else "solid",
            },
            marker={"size": 5 if is_input else 7},
            customdata=[[text_by_axis.get(label, "—")] for label in closed],
            hovertemplate=(
                "%{theta}<br>value %{customdata[0]}"
                "<br>score %{r:.2f}<extra>%{fullData.name}</extra>"
            ),
        )
    )


# ---------------------------------------------------------------------------
# Search objective — the project's own "which model is better"
# ---------------------------------------------------------------------------


def objective_ranking_figure(
    ranked: pd.DataFrame,
    color_map: dict[str, str] | None = None,
    height: int | None = None,
) -> go.Figure:
    """Leaderboard on the search objective, each run beside its own input.

    Same idiom as the scorecard, mirrored: the objective is a *penalty*, so
    perfect is 0 and the good end is the left one.  The hollow marker is what
    the uncorrected input scores, the filled one what the model scores, and
    the segment between them is the penalty the model removed.  Without the
    input end a low score cannot be read — an easy cohort scores low on its
    own, and a model that inherited that is not the model that earned it.

    ``ranked`` is :func:`objective_service.ranking`'s frame.
    """
    if ranked.empty:
        return empty_figure("No run carries the metrics the objective scores.")

    # Best first, which in a horizontal chart means last from the bottom.
    order = list(ranked["run"])[::-1]
    row_of = {run: i for i, run in enumerate(order)}
    palette = color_map or {}

    fig = go.Figure()
    for row in ranked.itertuples():
        color = palette.get(str(row.run), colors.PALETTE[0])
        y = row_of[str(row.run)]
        if row.input_objective == row.input_objective:  # not NaN
            fig.add_trace(
                go.Scatter(
                    x=[row.input_objective, row.objective],
                    y=[y, y],
                    mode="lines",
                    line={"color": color, "width": 4},
                    opacity=0.45,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[row.input_objective],
                    y=[y],
                    mode="markers",
                    marker={
                        "size": 12,
                        "color": colors.lighten(color, 0.55),
                        "symbol": "circle-open",
                        "line": {"color": color, "width": 2},
                    },
                    name=f"{row.run} (input)",
                    showlegend=False,
                    hovertemplate=(
                        f"{row.run} — uncorrected input"
                        "<br>objective %{x:.3f}<extra></extra>"
                    ),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[row.objective],
                y=[y],
                mode="markers+text",
                marker={"size": 15, "color": color},
                text=[f"{row.objective:.3f}"],
                textposition="middle right",
                name=str(row.run),
                showlegend=False,
                hovertemplate=(
                    f"{row.run} — prediction<br>objective %{{x:.3f}}"
                    f"<br>recovery {row.recovery:.3f} · denoise {row.denoise:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    span = float(ranked[["objective", "input_objective"]].max(numeric_only=True).max())
    fig.add_vline(
        x=0.0,
        line=_IDEAL_LINE,
        annotation_text="perfect",
        annotation_position="top",
    )
    fig.update_layout(
        title="Search objective — lower is better, 0 is a perfect model",
        xaxis={
            "title": "objective (weighted penalty)",
            "range": [-0.02 * span, span * 1.18 if span > 0 else 1.0],
        },
        yaxis={
            "tickmode": "array",
            "tickvals": [row_of[run] for run in order],
            "ticktext": order,
            "range": [-0.6, len(order) - 0.4],
        },
        height=height or max(240, 80 + 52 * len(order)),
        margin={"l": 210, "r": 60, "t": 60, "b": 40},
        showlegend=False,
    )
    return fig


def objective_breakdown_figure(
    terms: pd.DataFrame,
    source: str = "output",
    height: int | None = None,
) -> go.Figure:
    """Stacked contributions, so a rank comes with the reason for it.

    A total says which run won; the segments say whether it won on recovery or
    by being quiet, and which single term is carrying the loss. Terms weighted
    to zero are dropped — they contribute nothing and would only crowd the
    legend.
    """
    if terms.empty:
        return empty_figure("Nothing to break down.")
    sub = terms[(terms["source"] == source) & (terms["weight"] > 0)]
    sub = sub[sub["contribution"] > 0]
    if sub.empty:
        return empty_figure(
            "Every weighted term scored zero — either a perfect run, or none "
            "of the objective's metrics are present."
        )

    order = sub.groupby("run")["contribution"].sum().sort_values(ascending=False).index
    fig = px.bar(
        sub,
        x="contribution",
        y="run",
        color="label",
        orientation="h",
        category_orders={
            "run": list(order),
            "label": [term.label for term in _term_order(sub)],
        },
        custom_data=["label", "weight", "penalty"],
        color_discrete_sequence=list(colors.PALETTE),
    )
    fig.update_traces(
        hovertemplate=(
            "%{customdata[0]}<br>weight %{customdata[1]:g}"
            " x penalty %{customdata[2]:.4f}"
            "<br>contributes %{x:.4f}<extra>%{y}</extra>"
        )
    )
    fig.update_layout(
        title=f"What the score is made of — {source}",
        barmode="stack",
        xaxis_title="contribution to the objective",
        yaxis_title=None,
        height=height or max(260, 110 + 46 * sub["run"].nunique()),
        margin={"l": 210, "r": 40, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.2, "title": None},
    )
    return fig


def _term_order(sub: pd.DataFrame) -> list:
    """Objective terms in their declaration order, recovery group first."""
    from spectro_ui.services import objective_service as objective

    present = set(sub["term"])
    return [term for term in objective.TERMS if term.weight_key in present]


# ---------------------------------------------------------------------------
# Thesis score
# ---------------------------------------------------------------------------

#: Where the thesis leaderboard's axis stops; beyond it the label carries S.
_THESIS_AXIS_CAP = 2.5
#: Recovery parts in blues (lesion classes, small to large), kidneys amber,
#: ring purple; the limit penalties hatched in reds so they read as a cost.
_THESIS_PART_STYLE: dict[str, dict[str, object]] = {
    "1to5ml": {"color": "#2f5f9e"},
    "5to10ml": {"color": "#5b8fd0"},
    "ge10ml": {"color": "#9dc0ea"},
    "kidney": {"color": "#e0a23a"},
    "ring": {"color": "#8c6bb1"},
    "body_limit": {"color": "rgba(214,39,40,0.8)", "pattern": {"shape": "/"}},
    "overshoot_limit": {"color": "rgba(230,110,20,0.8)", "pattern": {"shape": "x"}},
}


def _limits_mark(row: object) -> str:
    """Short feasibility mark for a leaderboard label."""
    if not getattr(row, "feasible", False):
        broken = (
            getattr(row, "body_excess", 0) > 0
            or getattr(row, "overshoot_excess", 0) > 0
        )
        return "✗" if broken else "?"
    return "✓"


def thesis_breakdown_figure(
    parts: pd.DataFrame,
    scores: pd.DataFrame,
    height: int | None = None,
) -> go.Figure:
    """One bar per run, stacked from what each part adds to the thesis score.

    Same idiom as the search objective's breakdown: the blue segments are the
    lesion size classes, then the kidneys (and the ring), and together they
    make R, the share of the input's recovery error a run left — the input
    itself would reach the dashed line at 1. Hatched red segments are the
    penalty for leaving a limit, so a run that buys recovery with calibration
    shows it in the same bar. ``parts`` is
    :func:`thesis_score_service.score_parts`, ``scores`` the frame it came
    from; runs that could not be scored are left out.
    """
    from spectro_ui.services import thesis_score_service as thesis

    scored = scores[scores["scored"].astype(bool)] if not scores.empty else scores
    if scored.empty or parts.empty:
        return empty_figure("No run could be scored — see the notes above.")

    order = list(scored["run"])[::-1]  # best on top
    fig = go.Figure()
    for key, label in thesis.PARTS:
        sub = parts[parts["part"] == key]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=sub["value"],
                y=sub["run"],
                orientation="h",
                name=label,
                marker=_THESIS_PART_STYLE.get(key, {}),
                hovertemplate=f"{label}<br>%{{y}}: adds %{{x:.3f}} to S<extra></extra>",
            )
        )
    x_end = _thesis_score_labels(fig, scored)
    fig.add_vline(
        x=1.0,
        line=_IDEAL_LINE,
        annotation_text="input (R = 1)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Thesis score S — what it is made of; lower is better, "
        "✓ inside both limits",
        barmode="stack",
        xaxis={"title": "S = R + limit penalty", "range": [0.0, x_end]},
        yaxis={"categoryorder": "array", "categoryarray": order, "title": None},
        height=height or max(260, 110 + 44 * len(order)),
        margin={"l": 210, "r": 60, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.18, "title": None, "traceorder": "normal"},
    )
    return fig


def _thesis_score_labels(fig: go.Figure, scored: pd.DataFrame) -> float:
    """S and the limit mark at each bar's end; returns the x-axis end.

    One run far outside a limit (S in the tens) would squash every other bar
    to a sliver, so the axis stops at :data:`_THESIS_AXIS_CAP` and a bar
    running past it keeps its full S in a label at the edge, with an arrow.
    """
    cap = max(1.2, min(float(scored["S"].max()), _THESIS_AXIS_CAP))
    x_end = cap * 1.3
    inside = scored[scored["S"] <= cap]
    fig.add_trace(
        go.Scatter(
            x=inside["S"],
            y=inside["run"],
            mode="text",
            text=[f" {row.S:.3f} {_limits_mark(row)}" for row in inside.itertuples()],
            textposition="middle right",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for row in scored[scored["S"] > cap].itertuples():
        fig.add_annotation(
            x=x_end,
            y=row.run,
            text=f"S {row.S:.2f} {_limits_mark(row)} ▸",
            xanchor="right",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.9)",
        )
    return x_end


def thesis_tradeoff_figure(
    scores: pd.DataFrame,
    tau_body: float,
    color_map: dict[str, str] | None = None,
    height: int | None = None,
) -> go.Figure:
    """Recovery against calibration: R over B, the body-RC tolerance shaded.

    The searches' finished trials all lie on one gain axis — more lesion
    recovery bought with a looser body level — so a single score hides which
    end a run sits at. Filled marker: overshoot inside its limit; cross:
    outside; open ring: overshoot not measured.
    """
    scored = scores[scores["scored"].astype(bool)] if not scores.empty else scores
    if scored.empty:
        return empty_figure("No run could be scored — see the notes above.")
    palette = color_map or {}
    fig = go.Figure()
    for row in scored.itertuples():
        color = palette.get(str(row.run), colors.PALETTE[0])
        if not row.overshoot_checked:
            symbol = "circle-open"
        elif row.overshoot_excess > 0:
            symbol = "x"
        else:
            symbol = "circle"
        fig.add_trace(
            go.Scatter(
                x=[row.body_dev],
                y=[row.R],
                mode="markers",
                marker={
                    "size": 14,
                    "color": color,
                    "symbol": symbol,
                    "line": {"width": 2, "color": color},
                },
                name=str(row.run),
                hovertemplate=(
                    f"{row.run}<br>R %{{y:.3f}} · B %{{x:.3f}}"
                    f"<br>S {row.S:.3f} · limits: {row.limits}<extra></extra>"
                ),
            )
        )
    x_max = float(max(scored["body_dev"].max(), tau_body) * 1.25)
    fig.add_vrect(
        x0=0.0,
        x1=tau_body,
        fillcolor="rgba(46,160,67,0.10)",
        line_width=0,
        annotation_text="body RC within tolerance",
        annotation_position="bottom left",
    )
    fig.add_hline(
        y=1.0, line=_IDEAL_LINE, annotation_text="input", annotation_position="right"
    )
    fig.update_layout(
        title="Recovery against calibration — lower left is better",
        xaxis={"title": "B = mean per-case |1 − body RC|", "range": [0.0, x_max]},
        yaxis={"title": "R (input = 1)", "rangemode": "tozero"},
        height=height or 440,
        margin={"l": 70, "r": 40, "t": 60, "b": 50},
        legend={"orientation": "h", "y": -0.25, "title": None},
    )
    return fig


def thesis_components_figure(
    scores: pd.DataFrame,
    with_ring: bool,
    color_map: dict[str, str] | None = None,
    height: int | None = None,
) -> go.Figure:
    """What R is made of: each recovery error as a share of its input's.

    Bars under the dashed line removed error; above it, the model made that
    region worse than the uncorrected input. The lesion classes enter R as one
    mean, the kidneys (and the ring) with their own weights.
    """
    from spectro_ui.services import thesis_score_service as thesis

    scored = scores[scores["scored"].astype(bool)] if not scores.empty else scores
    if scored.empty:
        return empty_figure("No run could be scored — see the notes above.")
    parts = [(f"r_{c.key}", c.label) for c in thesis.LESION_CLASSES]
    parts.append(("r_kidney", "Kidneys"))
    if with_ring:
        parts.append(("r_ring", "Peri-lesion ring"))
    long = scored.melt(
        id_vars=["run"],
        value_vars=[column for column, _ in parts],
        var_name="part",
        value_name="ratio",
    )
    long["part"] = long["part"].map(dict(parts))
    fig = px.bar(
        long,
        x="part",
        y="ratio",
        color="run",
        barmode="group",
        category_orders={
            "part": [label for _, label in parts],
            "run": list(scored["run"]),
        },
        color_discrete_map=color_map or {},
    )
    fig.update_traces(
        hovertemplate=(
            "%{x}<br>error left %{y:.3f} of the input's<extra>%{fullData.name}</extra>"
        )
    )
    fig.add_hline(
        y=1.0, line=_IDEAL_LINE, annotation_text="input", annotation_position="top left"
    )
    fig.update_layout(
        title="What R is made of — error left, as a share of the input's",
        xaxis_title=None,
        yaxis_title="e / e_input",
        height=height or 420,
        legend={"orientation": "h", "y": -0.2, "title": None},
    )
    return fig


# ---------------------------------------------------------------------------
# Cohort summary table
# ---------------------------------------------------------------------------


def cohort_summary(df: pd.DataFrame, source: str = "output") -> pd.DataFrame:
    """Median / IQR / range per (run, organ, metric) over the cohort.

    Median and IQR rather than mean and SD: with a dozen patients and metrics
    that are ratios, one patient with a tiny denominator moves the mean a long
    way and the SD further.  The mean is kept beside them so the paper number
    stays visible.
    """
    if df.empty:
        return pd.DataFrame()
    sub = df[df["source"] == source]
    if sub.empty:
        return pd.DataFrame()

    grouped = sub.groupby(["run", "organ", "metric"])["value"]
    out = grouped.agg(
        n="count",
        mean="mean",
        median="median",
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        worst_value=lambda s: s.iloc[0] if len(s) == 1 else s.min(),
    ).reset_index()
    out["iqr"] = out["q3"] - out["q1"]
    out["metric_label"] = [
        mc.qualified_label(organ, metric)
        for organ, metric in zip(out["organ"], out["metric"], strict=True)
    ]
    out["target"] = [mc.resolve(m).ideal for m in out["metric"]]
    out["off_target"] = (out["median"] - out["target"]).abs()
    return out.drop(columns=["worst_value"])
