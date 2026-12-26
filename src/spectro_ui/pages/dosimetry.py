"""Dosimetry — read the results the Patient dosimetry runs produced.

Inspect one result or compare several. Computing happens on **Run → Patient
dosimetry**; this page never launches anything, so the two sides cannot drift
apart on options the way two half-duplicated compute forms did.

Pick a result at the top (bookmarked or discovered under the staging root),
choose how Ã is integrated, then read it through the tabs: what the numbers
say (Overview), how they were measured (Curves, Radial profile, Fit quality),
where the activity sits (Regions, Viewer) and the tables behind them (Data).

Radial profile is the one tab that does not read the JSON: it goes back to the
timepoint NPZs, because how far out from a lesion the prediction still beats the
input is a question about voxels, not about the per-ROI aggregates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectro_ui.components import dose_method, dose_picker, volume_viewer
from spectro_ui.config import (
    data_inference_dir,
    init_session_defaults,
    local_outputs_dir,
)
from spectro_ui.services import (
    dose_radial,
    dose_store,
    dose_view,
    volume_service,
)
from spectro_ui.services.dose_store import DoseRecord

init_session_defaults()

st.title(":material/radiology: Dosimetry")
st.caption(
    "Mono-exponential time–activity fit per ROI, integrated from injection to "
    "infinity (Ã = A₀·T_eff/ln2). Computed on **Run → Patient dosimetry**."
)

local_root = local_outputs_dir()
_DISCOVERY_ROOTS = [data_inference_dir(), local_root]

AUC_METHODS = {
    "fitted (A₀·T_eff/ln2)": dose_view.FITTED_AUC,
    "hybrid (trapezoid + capped tail)": dose_view.HYBRID_AUC,
}
SOURCE_COLORS = {"input": "blue", "prediction": "red", "true": "green"}


# ---------------------------------------------------------------------------
# Header — provenance, and the gaps that decide what the tabs can show
# ---------------------------------------------------------------------------


def _header(record: DoseRecord, payload: dict) -> None:
    """Key counts, provenance and the "this result lacks X" warnings."""
    timepoints = payload.get("timepoints_hours", [])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROIs", len(payload.get("rois") or {}))
    c2.metric("Timepoints", len(timepoints))
    c3.metric("Lesion-bearing bones", len(payload.get("lesion_bearing_bones") or []))
    c4.metric("Sources", " + ".join(dose_view.active_sources(payload)))

    true_source = payload.get("true_source", "n/a")
    true_key = payload.get("true_key") or (
        None if true_source in ("auto", "n/a") else true_source
    )
    st.caption(
        f"timepoints (h): {timepoints} · true source: {true_source}"
        + (f" → `{true_key}`" if true_key else "")
        + f" · lesion margin: {payload.get('lesion_margin_iters', 3)} voxels"
        + (" · dose: on" if payload.get("dose_enabled") else " · dose: off")
    )
    run_meta = payload.get("run") if isinstance(payload.get("run"), dict) else None
    if run_meta:
        st.caption(
            f"run `{record.run_id}` · patient `{record.patient or '?'}` · "
            f"models {record.model_text}"
        )
        with st.expander("Which model produced which timepoint"):
            st.dataframe(
                pd.DataFrame(run_meta.get("timepoints") or []),
                hide_index=True,
                width="stretch",
            )

    if not payload.get("has_true"):
        st.warning(
            f"No ground-truth series in this result (true source: "
            f"`{true_source}`), so input-vs-true and pred-vs-true comparisons "
            "are hidden.",
            icon=":material/help:",
        )
    if not payload.get("has_prediction"):
        st.warning(
            "No prediction series — the timepoint NPZs carry no "
            "`inference`/`prediction` array, so pred-vs-* comparisons are "
            "hidden.",
            icon=":material/help:",
        )


def _roi_notes(payload: dict) -> None:
    """Which bones the marrow ROIs came from, and what it means when none did."""
    marrow_bones = payload.get("marrow_bones") or []
    bearing = payload.get("lesion_bearing_bones") or []
    if marrow_bones:
        st.caption(
            f"Whole red marrow (`{payload.get('whole_marrow_roi')}`) spans "
            f"{len(marrow_bones)} bones: " + ", ".join(marrow_bones)
        )
    if bearing:
        roi = payload.get("lesion_bearing_marrow_roi")
        st.caption(
            "Lesion-bearing bones: "
            + ", ".join(bearing)
            + (f" → `{roi}`" if roi else "")
        )
    elif marrow_bones:
        st.caption(
            "No bone overlaps a lesion — per-bone marrow ROIs are absent, the "
            "whole-marrow ROI is still reported."
        )
    else:
        st.info(
            "No lesion-bearing bone in this result — either the NPZs carry no "
            "`segmentation` array, or no vertebra/sacrum overlaps a lesion. "
            "Only lesion ROIs are shown.",
            icon=":material/info:",
        )


def _fit_warnings(roi_df: pd.DataFrame) -> None:
    failed, unreliable = dose_view.fit_problems(roi_df)
    if failed:
        st.warning(
            "Mono-exponential fit did not converge for "
            + ", ".join(failed)
            + " — those rows have no cumulated activity.",
            icon=":material/error:",
        )
    if unreliable:
        st.warning(
            "Fit converged but is not physically admissible for "
            + ", ".join(unreliable)
            + " — the fitted parameters are shown for inspection, but the 0→∞ "
            "integral they imply is suppressed. Switch the integration method "
            "to **hybrid** to see those rows: it integrates the measured "
            "points instead of extrapolating a broken decay constant.",
            icon=":material/warning:",
        )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


def _tab_overview(
    payload: dict, roi_df: pd.DataFrame, auc_col: str, method: str
) -> None:
    """Cumulated activity per ROI, then how the prediction moved it."""
    fig = px.bar(
        roi_df,
        x="roi",
        y=auc_col,
        color="source",
        barmode="group",
        title=f"Cumulated activity per ROI (Bq·s, 0 → ∞) — {method}",
        labels={auc_col: "Ã (Bq·s)", "roi": "ROI"},
    )
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="dose_auc_chart")
    st.caption(
        "Ã = A₀·T_eff/ln2 from the fitted mono-exponential."
        if auc_col == dose_view.FITTED_AUC
        else "Ã = A(t₁)·t₁ + trapezoid(t₁→t_N) + A(t_N)·T_tail/ln2, with T_tail "
        "the fitted half-life where admissible and 159.5 h (¹⁷⁷Lu physical) "
        "otherwise — see `hybrid_tail_source` in the Data tab."
    )
    if payload.get("has_prediction"):
        st.divider()
        _performance(payload, auc_col)


def _performance_summary(scored: pd.DataFrame) -> None:
    """Three numbers: how often, and by how much, the model helped."""
    med_input = scored["|input−true|_%"].median()
    med_pred = scored["|pred−true|_%"].median()
    pc1, pc2, pc3 = st.columns(3)
    pc1.metric("ROIs improved", f"{int(scored['improved'].sum())} / {len(scored)}")
    pc2.metric("Median |error| — input", f"{med_input:.1f} %")
    pc3.metric(
        "Median |error| — prediction",
        f"{med_pred:.1f} %",
        f"{med_pred - med_input:+.1f} pp",
        delta_color="inverse",
    )


def _performance(payload: dict, auc_col: str) -> None:
    """Did the model move Ã closer to the truth, or further from it?"""
    st.markdown("#### Prediction vs input")
    perf = dose_view.performance_table(payload, hybrid=auc_col == dose_view.HYBRID_AUC)
    if perf.empty:
        st.info(
            "No ROI has both a reliable input and prediction fit for this "
            "integration method — try **hybrid** above.",
            icon=":material/info:",
        )
        return
    if "improved" not in perf.columns:
        st.caption(
            "No ground truth in this result, so only the raw shift from input "
            "to prediction is shown — not whether it moved closer to the truth."
        )
        fig = px.bar(
            perf,
            x="roi",
            y="pred_vs_input_%",
            color="kind",
            title="Prediction vs input — Ã change (%)",
            labels={"pred_vs_input_%": "pred vs input (%)"},
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch", key="dose_perf_no_true_chart")
        st.dataframe(perf, width="stretch", hide_index=True)
        return

    scored = perf.dropna(subset=["improved"])
    _performance_summary(scored)
    long_df = pd.concat(
        [
            scored[["roi", "kind"]].assign(
                stage="input", abs_err_pct=scored["|input−true|_%"]
            ),
            scored[["roi", "kind"]].assign(
                stage="prediction", abs_err_pct=scored["|pred−true|_%"]
            ),
        ]
    )
    fig = px.bar(
        long_df,
        x="roi",
        y="abs_err_pct",
        color="stage",
        barmode="group",
        title="|% error vs true| — input vs prediction",
        labels={"abs_err_pct": "|error| (%)", "roi": "ROI"},
    )
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="dose_perf_chart")
    st.caption(
        "Shorter prediction bar = the model moved that ROI's Ã closer to true. "
        "Taller = further away — worth checking those ROIs in **Curves** or "
        "**Viewer**."
    )
    with st.expander("Per-ROI table", icon=":material/table:"):
        by_kind = (
            scored.groupby("kind")
            .agg(
                rois=("roi", "count"),
                improved=("improved", "sum"),
                median_input_err=("|input−true|_%", "median"),
                median_pred_err=("|pred−true|_%", "median"),
            )
            .reset_index()
        )
        by_kind["improved_%"] = (by_kind["improved"] / by_kind["rois"] * 100).round(0)
        st.dataframe(by_kind, width="stretch", hide_index=True)
        st.dataframe(perf.sort_values("roi"), width="stretch", hide_index=True)


def _tab_fit(payload: dict, roi_df: pd.DataFrame) -> None:
    """Effective half-life and R² — the two numbers that decide if Ã is usable."""
    fq1, fq2 = st.columns(2)
    fig = px.bar(
        roi_df,
        x="roi",
        y="eff_half_life_hours",
        color="source",
        barmode="group",
        title="Fitted effective half-life (h)",
        labels={"eff_half_life_hours": "T_eff (h)", "roi": "ROI"},
    )
    fig.update_layout(height=420)
    fq1.plotly_chart(fig, width="stretch", key="dose_teff_chart")

    fig = px.bar(
        roi_df,
        x="roi",
        y="r_squared",
        color="source",
        barmode="group",
        title="Fit R²",
        labels={"r_squared": "R²", "roi": "ROI"},
    )
    fig.update_layout(height=420, yaxis_range=[0, 1.05])
    fq2.plotly_chart(fig, width="stretch", key="dose_r2_chart")

    n_timepoints = len(payload.get("timepoints_hours") or [])
    st.caption(
        "¹⁷⁷Lu's physical half-life is 159.5 h; an effective half-life combines "
        "physical decay with biological clearance, so it can never exceed that. "
        f"A fitted T_eff above it means the {n_timepoints} timepoints do not "
        "constrain the decay (uptake still rising, or noise). The fit is left "
        "unbounded so the failure stays visible, but such a fit is flagged and "
        "its cumulated activity withheld — the analytic 0→∞ integral diverges "
        "as the decay constant goes to zero."
    )
    st.dataframe(
        roi_df[
            ["roi", "source", "a0_bq", "eff_half_life_hours", "r_squared"]
        ].sort_values(["roi", "source"]),
        width="stretch",
        hide_index=True,
    )


def _curve_figure(payload: dict, curve_df: pd.DataFrame, roi: str) -> go.Figure:
    """Measured points plus the fitted decay the cumulated activity comes from."""
    rois = payload.get("rois") or {}
    timepoints = payload.get("timepoints_hours") or []
    t_max = max((float(t) for t in timepoints), default=1.0)
    t_grid = np.linspace(0.0, t_max, 200)
    fig = go.Figure()
    for source, grp in curve_df.groupby("source"):
        color = SOURCE_COLORS.get(str(source))
        ordered = grp.sort_values("timepoint_hours")
        fig.add_trace(
            go.Scatter(
                x=ordered["timepoint_hours"],
                y=ordered["activity"],
                mode="markers",
                name=str(source),
                legendgroup=str(source),
                marker={"color": color, "size": 9},
            )
        )
        r = rois.get(roi, {})
        a0 = r.get(f"a0_bq_{source}")
        t_eff = r.get(f"eff_half_life_hours_{source}")
        if a0 is None or not t_eff:
            continue
        fig.add_trace(
            go.Scatter(
                x=t_grid,
                y=a0 * np.exp(-np.log(2) * t_grid / t_eff),
                mode="lines",
                name=f"{source} fit",
                legendgroup=str(source),
                showlegend=False,
                line={"color": color, "width": 2},
                hovertemplate=(
                    f"{roi} · {source} fit<br>T_eff={t_eff:.1f} h<br>"
                    "%{y:.3e} Bq<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        height=480,
        title=f"Time–activity curve — {roi}",
        xaxis_title="time (h)",
        yaxis_title="activity (Bq)",
    )
    return fig


def _roi_selector(curve_df: pd.DataFrame, suffix: str, key: str) -> str:
    """Narrow by ROI kind, then pick one — a long flat ROI list is unusable."""
    kinds = {roi: dose_view.roi_kind(roi, suffix) for roi in curve_df["roi"].unique()}
    kind = st.segmented_control(
        "ROI type",
        ["all", *sorted(set(kinds.values()))],
        default="all",
        key=f"{key}_kind",
    )
    options = sorted(
        roi for roi, k in kinds.items() if kind in (None, "all") or k == kind
    )
    return st.selectbox(
        "ROI",
        options=options,
        key=f"{key}_roi",
        help="One curve at a time keeps the fit readable.",
    )


def _tab_curves(payload: dict, suffix: str) -> None:
    """Per-ROI time–activity curves and the per-timepoint percent differences."""
    curve_df = dose_view.curve_table(payload)
    if curve_df.empty:
        st.caption("No per-timepoint activity values in this result.")
        return
    roi = _roi_selector(curve_df, suffix, "dose_curve")
    sub = curve_df[curve_df["roi"] == roi] if roi else curve_df.iloc[0:0]
    if sub.empty:
        return
    st.plotly_chart(
        _curve_figure(payload, sub, str(roi)), width="stretch", key="dose_curve_chart"
    )
    diffs = dose_view.timepoint_diffs(sub)
    if not diffs.empty:
        st.markdown("**Percentage differences per timepoint**")
        st.dataframe(diffs, width="stretch", hide_index=True)


def _spill_section(payload: dict, auc_col: str) -> None:
    """How much marrow activity sits in the ring right around each lesion."""
    st.markdown("#### Marrow spill-in")
    spill = dose_view.spill_table(payload, hybrid=auc_col == dose_view.HYBRID_AUC)
    margin_iters = payload.get("lesion_margin_iters", 3)
    if spill.empty:
        st.info(
            "No marrow ROI pairs in this result — marrow ROIs need a "
            "`segmentation` array with a lesion-bearing vertebra.",
            icon=":material/info:",
        )
        return
    fig = px.bar(
        spill,
        x="bone",
        y="ring_share_%",
        color="source",
        barmode="group",
        title=f"Share of marrow activity inside the {margin_iters}-voxel ring",
        labels={"ring_share_%": "ring share of Ã (%)", "bone": "bone"},
    )
    fig.update_layout(height=440)
    st.plotly_chart(fig, width="stretch", key="dose_spill_chart")
    st.caption(
        "Marrow ROI = bone minus lesion voxels (spill ring kept); the "
        f"`_margin{margin_iters}` sibling also drops the ring. A lower ring "
        "share for *prediction* than for *input* means the PVC pulled spilled "
        "activity back into the lesion; compare both against *true*."
    )
    st.dataframe(spill, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Radial profile — how far out the correction still holds
# ---------------------------------------------------------------------------


def _radial_controls(payload: dict, rois: list[str]) -> dict:
    """ROI, timepoint and binning choices for the radial profile."""
    suffix = dose_view.margin_suffix(payload)
    kinds = {roi: dose_view.roi_kind(roi, suffix) for roi in rois}
    kind = st.segmented_control(
        "ROI type",
        ["all", *sorted(set(kinds.values()))],
        default="all",
        key="dose_radial_kind",
    )
    options = sorted(
        roi for roi, k in kinds.items() if kind in (None, "all") or k == kind
    )
    if not options:
        return {}
    c1, c2 = st.columns(2)
    roi = c1.selectbox("ROI", options=options, key="dose_radial_roi")
    band = st.slider(
        "Radius range shown (% of equivalent radius)",
        min_value=0,
        max_value=int(dose_radial.DEFAULT_MAX_PCT),
        value=(0, int(dose_radial.DEFAULT_MAX_PCT)),
        step=5,
        key="dose_radial_band",
        help="100 % is the ROI surface. Narrow this to 100–130 % to read the "
        "spill ring alone — the charts zoom to it and the summary below is "
        "computed over exactly the shells shown.",
    )
    with st.expander("Binning", icon=":material/tune:"):
        b1, b2, b3 = st.columns(3)
        bin_width = b1.select_slider(
            "Bin width (%)",
            options=[2.0, 4.0, 5.0, 10.0, 20.0, 25.0],
            value=dose_radial.DEFAULT_BIN_WIDTH_PCT,
            key="dose_radial_bin",
            help="Widths that divide 100 keep the surface on a bin edge, so no "
            "shell mixes lesion voxels with spill ring.",
        )
        min_voxels = b2.number_input(
            "Min voxels per shell",
            min_value=1,
            max_value=200,
            value=dose_radial.DEFAULT_MIN_VOXELS,
            key="dose_radial_minvox",
            help="Thinner shells are left blank instead of reported as a mean "
            "over a handful of noisy voxels.",
        )
        exclude = b3.checkbox(
            "Drop other lesions",
            value=True,
            key="dose_radial_exclude",
            help="Keeps a neighbouring hot lesion out of this one's outer "
            "shells, where it would read as spill-out.",
        )
    return {
        "roi": roi,
        "tp_col": c2,
        "band": band,
        "bin_width": float(bin_width),
        "min_voxels": int(min_voxels),
        "exclude": bool(exclude),
    }


def _radial_measured(frame: pd.DataFrame) -> pd.DataFrame:
    """Only the shells that actually hold voxels.

    The two shells either side of 100 % are always empty — no voxel centre lies
    within half a voxel of the surface (see ``core.dosimetry.radial``). Plotting
    them as a gap reads as missing data rather than as the grid's resolution
    limit, so the lines connect across instead and ``_radial_notes`` says how
    wide the unsampled band is.
    """
    return frame[frame["n_voxels"] > 0]


def _radial_pivot(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Wide frame: one row per shell, one column per source."""
    return frame.pivot_table(
        index="radius_pct", columns="source", values=value_col
    ).reset_index()


def _radial_line_figure(
    frame: pd.DataFrame,
    value_col: str,
    title: str,
    y_title: str,
    band: tuple[int, int],
    crossover: float | None = None,
) -> go.Figure:
    """One source per line over the radial coordinate, surface marked at 100 %."""
    fig = go.Figure()
    for source, grp in _radial_measured(frame).groupby("source"):
        ordered = grp.sort_values("radius_pct")
        fig.add_trace(
            go.Scatter(
                x=ordered["radius_pct"],
                y=ordered[value_col],
                mode="lines+markers",
                name=str(source),
                line={"color": SOURCE_COLORS.get(str(source)), "width": 2},
                marker={"size": 6},
                customdata=ordered[["n_voxels"]].to_numpy(),
                hovertemplate=(
                    f"{source}<br>r = %{{x:.0f}} %<br>%{{y:.4g}}<br>"
                    "%{customdata[0]:.0f} voxels<extra></extra>"
                ),
            )
        )
    lo, hi = band
    if lo <= dose_radial.SURFACE_PCT <= hi:
        fig.add_vline(
            x=dose_radial.SURFACE_PCT,
            line={"color": "grey", "dash": "dash"},
            annotation_text="ROI surface",
            annotation_position="top",
        )
    if crossover is not None and lo <= crossover <= hi:
        fig.add_vline(
            x=crossover,
            line={"color": "orange", "dash": "dot"},
            annotation_text="prediction loses",
            annotation_position="bottom",
        )
    fig.update_layout(
        height=420,
        title=title,
        xaxis_title="radius (% of equivalent-sphere radius)",
        yaxis_title=y_title,
    )
    fig.update_xaxes(range=[lo, hi])
    return fig


def _radial_error_figure(frame: pd.DataFrame, band: tuple[int, int]) -> go.Figure:
    """|source − true| per shell; where the curves cross, the model stops helping."""
    wide = _radial_pivot(_radial_measured(frame), "conc_bq_ml")
    fig = go.Figure()
    for source in ("input", "prediction"):
        if source not in wide.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=wide["radius_pct"],
                y=(wide[source] - wide["true"]).abs(),
                mode="lines+markers",
                name=f"|{source} − true|",
                line={"color": SOURCE_COLORS.get(source), "width": 2},
                marker={"size": 6},
            )
        )
    lo, hi = band
    if lo <= dose_radial.SURFACE_PCT <= hi:
        fig.add_vline(x=dose_radial.SURFACE_PCT, line={"color": "grey", "dash": "dash"})
    fig.update_layout(
        height=380,
        title="Absolute error against true, per shell",
        xaxis_title="radius (% of equivalent-sphere radius)",
        yaxis_title="|error| (Bq/mL)",
    )
    fig.update_xaxes(range=[lo, hi])
    return fig


def _radial_band_summary(frame: pd.DataFrame, band: tuple[int, int]) -> None:
    """What each source puts inside the selected shells."""
    lo, hi = band
    summary = dose_radial.band_summary(frame, float(lo), float(hi))
    if summary.empty:
        st.caption("No shells fall inside the selected range.")
        return
    st.markdown(f"**Activity in {lo}–{hi} % of the radius**")
    cols = st.columns(len(summary))
    for col, row in zip(cols, summary.itertuples(), strict=True):
        delta = (
            f"{row.pct_vs_true:+.1f} % vs true"
            if hasattr(row, "pct_vs_true") and pd.notna(row.pct_vs_true)
            else None
        )
        col.metric(
            row.source,
            f"{row.activity_bq:.3e} Bq",
            delta,
            delta_color="off" if row.source == "true" else "inverse",
        )
    st.dataframe(summary, width="stretch", hide_index=True)


def _radial_notes(meta: dict, bin_width: float, band: tuple[int, int]) -> None:
    """The caveats that decide whether the curve above can be read at all."""
    parts = [
        f"R_eq = {meta['r_eq_mm']:.1f} mm from {meta['roi_n_voxels']:.0f} voxels",
        f"innermost voxel at {meta['min_radius_pct']:.0f} %",
        f"unsampled band ±{meta['dead_zone_pct']:.0f} % at the surface",
    ]
    if meta.get("excluded_n_voxels"):
        parts.append(f"{meta['excluded_n_voxels']:.0f} voxels of other lesions dropped")
    st.caption(" · ".join(parts))
    st.caption(
        f"No voxel centre lies within ±{meta['dead_zone_pct']:.0f} % of the "
        "surface — half a voxel, on either side. That band is the grid's "
        "resolution limit for an ROI this size, not missing data: the lines "
        "connect across it and the cumulated curve is flat through it."
    )
    if meta["min_radius_pct"] > 40.0:
        st.caption(
            f"The profile starts at {meta['min_radius_pct']:.0f} %, not 0 % — no "
            "voxel of this ROI sits deeper than that below its surface. A flat "
            "or elongated ROI has no centre a full equivalent radius from the "
            "edge; the shape metrics in **Regions** say which."
        )
    if not dose_radial.surface_on_bin_edge(bin_width):
        st.warning(
            f"A {bin_width:g} % bin width does not divide 100, so the shell "
            "containing the surface mixes ROI voxels with spill ring. Pick a "
            "width that divides 100.",
            icon=":material/warning:",
        )
    crossover = meta.get("crossover_pct")
    lo, hi = band
    if crossover is None:
        st.caption(
            "The prediction stays closer to the truth than the input across "
            "every shell out to the end of the profiled range."
        )
    elif not lo <= crossover <= hi:
        st.caption(
            f"The prediction stops beating the input at {crossover:.0f} % — "
            "outside the range currently shown."
        )


def _tab_radial(payload: dict, result_path: Path) -> None:
    """Activity against distance from the ROI surface, one timepoint at a time."""
    if not payload.get("has_true"):
        st.caption(
            "Without a ground-truth series the profile still draws input and "
            "prediction, but there is nothing to measure them against."
        )
    rois = dose_radial.profilable_rois(payload, dose_view.margin_suffix(payload))
    if not rois:
        st.info(
            "No lesion or kidney ROI in this result — a radial profile needs a "
            "compact ROI with a surface to measure from.",
            icon=":material/info:",
        )
        return
    folder = dose_view.npz_folder(payload, result_path)
    pairs = dose_view.timepoint_npzs(payload, folder) if folder else []
    if not pairs:
        st.info(
            "Cannot locate the timepoint NPZs this result was computed from — "
            "the profile is read from the voxels, not from the JSON.",
            icon=":material/folder_off:",
        )
        return

    picks = _radial_controls(payload, rois)
    if not picks:
        return
    idx = picks["tp_col"].selectbox(
        "Timepoint",
        options=range(len(pairs)),
        format_func=lambda i: f"{pairs[i][0]:g} h",
        key="dose_radial_tp",
    )
    npz_path = pairs[int(idx)][1]

    with st.spinner("Building radial profile…"):
        frame, meta, error = dose_radial.profile_frame(
            npz_path,
            str(picks["roi"]),
            true_source=payload.get("true_source", "auto"),
            voxel_size_mm=float(payload.get("voxel_size_mm", 4.0)),
            bin_width_pct=picks["bin_width"],
            min_voxels=picks["min_voxels"],
            exclude_other_lesions=picks["exclude"],
        )
    if error is not None:
        st.error(error, icon=":material/error:")
        return
    if frame.empty:
        st.caption("No shells to plot.")
        return

    band = picks["band"]
    st.plotly_chart(
        _radial_line_figure(
            frame,
            "conc_bq_ml",
            f"Radial activity profile — {picks['roi']} @ {pairs[int(idx)][0]:g} h",
            "mean concentration (Bq/mL)",
            band,
            meta.get("crossover_pct"),
        ),
        width="stretch",
        key="dose_radial_conc_chart",
    )
    st.caption(
        "Mean activity concentration per shell — the shape the scanner "
        "measures, unconfounded by shells growing with r². Where the "
        "prediction tracks *true* past 100 %, the model has pulled spilled "
        "activity back; where it tracks *input*, it has not."
    )

    _radial_band_summary(frame, band)
    _radial_notes(meta, picks["bin_width"], band)

    st.divider()
    st.plotly_chart(
        _radial_line_figure(
            frame,
            "cumulative_bq",
            "Cumulated activity enclosed within the radius",
            "enclosed activity (Bq)",
            band,
        ),
        width="stretch",
        key="dose_radial_cum_chart",
    )
    st.caption(
        "At 100 % this is exactly the ROI activity the time–activity fit uses "
        "for this timepoint; beyond it, the extra is what sits in the ring."
    )

    if "true" in (meta.get("sources") or []):
        st.plotly_chart(
            _radial_error_figure(frame, band),
            width="stretch",
            key="dose_radial_err_chart",
        )
        st.caption(
            "The radius where the two lines cross is where the prediction "
            "stops being closer to the truth than the input — the reach of the "
            "partial-volume correction."
        )

    with st.expander("Per-shell table", icon=":material/table:"):
        st.dataframe(frame, width="stretch", hide_index=True)
        st.download_button(
            "Download per-shell CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name=f"{result_path.stem}_{picks['roi']}_radial.csv",
            mime="text/csv",
            icon=":material/download:",
        )


def _tab_regions(payload: dict, roi_df: pd.DataFrame, auc_col: str) -> None:
    """Where the activity sits: the spill ring, and the lesions themselves."""
    _roi_notes(payload)
    _spill_section(payload, auc_col)

    st.divider()
    st.markdown("#### Lesion volume")
    lesions = dose_view.lesion_table(roi_df)
    if lesions.empty:
        st.caption("No lesion ROIs (no lesion_map in this NPZ) — nothing to show.")
        return
    vc1, vc2 = st.columns(2)
    vc1.metric("Lesions", len(lesions))
    vc2.metric("Total lesion volume (mL)", round(lesions["volume_ml"].sum(), 2))
    fig = px.bar(
        lesions,
        x="roi",
        y="volume_ml",
        title="Lesion volume (mL)",
        labels={"volume_ml": "volume (mL)", "roi": "lesion"},
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, width="stretch", key="dose_lesion_volume_chart")
    st.dataframe(lesions, width="stretch", hide_index=True)


def _tab_dose(payload: dict, roi_df: pd.DataFrame) -> None:
    """Absorbed dose — Ã scaled by a per-ROI S-value."""
    fig = px.bar(
        roi_df,
        x="roi",
        y="dose_gy",
        color="source",
        barmode="group",
        title="Absorbed dose per ROI (Gy)",
        labels={"dose_gy": "dose (Gy)", "roi": "ROI"},
    )
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="dose_dose_chart")
    st.caption(
        f"S = 1e-9 · {payload.get('s_value_ref_mgy_mbq_s')} mGy/MBq/s · "
        f"({payload.get('ref_mass_g')} g / m_ROI), with m_ROI = V_ROI · "
        f"{payload.get('tissue_density_g_ml')} g/mL; D = S · Ã. The reference "
        "S-value is for the *whole* reference red marrow, so a single "
        "vertebra's absolute Gy reads high. Ratios between input, prediction "
        "and true are unaffected."
    )
    mass_df = pd.DataFrame(
        [
            {
                "roi": roi,
                "mass_g": r.get("mass_g"),
                "s_value_gy_per_bq_s": r.get("s_value_gy_per_bq_s"),
            }
            for roi, r in (payload.get("rois") or {}).items()
        ]
    )
    st.dataframe(
        roi_df[["roi", "source", "volume_ml", "dose_gy"]].merge(
            mass_df, on="roi", how="left"
        ),
        width="stretch",
        hide_index=True,
    )


def _viewer_keys(vol_keys: list[str], true_key: str | None) -> dict:
    """Which arrays to show by default, and which pairs are worth diffing."""
    gt = next(
        (
            k
            for k in ([true_key] if true_key else [])
            + ["true_act_conc", "smi_map", "true"]
            if k in vol_keys
        ),
        None,
    )
    pred = next((k for k in ("inference", "prediction") if k in vol_keys), None)
    inp = next(
        (
            k
            for k in ("recon_noiseless_act_conc", "recon_act_conc", "input")
            if k in vol_keys
        ),
        None,
    )
    priority = [
        "lesion_maps",
        "lesion_map",
        "inference",
        "prediction",
        "input",
        "recon_act_conc",
        "true_act_conc",
        "smi_map",
        "segmentation",
        "segmentation_body",
    ]
    default = [k for k in priority if k in vol_keys] or vol_keys[:3]
    # Ground truth must be preselected or its diffs never appear.
    default += [k for k in (gt, pred, inp) if k and k not in default]
    return {"gt": gt, "pred": pred, "input": inp, "default": default}


def _tab_viewer(payload: dict, result_path: Path) -> None:
    """NiiVue view of the timepoint NPZs this result was computed from."""
    folder = dose_view.npz_folder(payload, result_path)
    if folder is None:
        st.info(
            "Cannot locate the timepoint NPZ folder. Re-run dosimetry so the "
            "source folder is stored in the JSON, or keep the NPZ files next "
            "to it.",
            icon=":material/folder_off:",
        )
        return
    pairs = dose_view.timepoint_npzs(payload, folder)
    if not pairs:
        st.warning(f"No timepoint NPZs found in `{folder}`.", icon=":material/warning:")
        return

    labels = [f"{hours}h — {path.name}" for hours, path in pairs]
    idx = st.selectbox(
        "Timepoint",
        options=range(len(labels)),
        format_func=lambda i: labels[i],
        key="dose_viewer_tp",
    )
    tp_path = pairs[int(idx)][1]
    with st.spinner("Loading NPZ…"):
        npz_data = volume_service.load_npz(tp_path)

    vol_keys = [k for k in npz_data if volume_service.to_3d(npz_data[k]) is not None]
    if not vol_keys:
        st.warning("No 3-D arrays in this NPZ — nothing to render.")
        return

    picks = _viewer_keys(vol_keys, payload.get("true_key"))
    selected = st.multiselect(
        "Arrays to display",
        options=vol_keys,
        default=picks["default"],
        key="dose_viewer_keys",
        help="Every 3-D array in the NPZ; the defaults are the ones the "
        "comparisons need.",
    )
    if not selected:
        st.caption("Select at least one array to display.")
        return

    volumes = {
        k: v for k in selected if (v := volume_service.to_3d(npz_data[k])) is not None
    }
    diff_pairs = {
        f"{a} − {b}": (volumes[a], volumes[b])
        for a, b in (
            (picks["pred"], picks["input"]),
            (picks["pred"], picks["gt"]),
            (picks["input"], picks["gt"]),
        )
        if a and b and a != b and {a, b} <= set(selected)
    }
    body_mask = (
        volume_service.to_3d(npz_data["segmentation_body"])
        if "segmentation_body" in npz_data
        else None
    )
    volume_viewer.render(
        volumes, diff_pairs or None, key=f"dose_vol_{tp_path.stem}", body_mask=body_mask
    )


def _tab_data(payload: dict, roi_df: pd.DataFrame, result_path: Path) -> None:
    """The tables behind every chart, plus a CSV of them."""
    st.markdown(
        "**Per-ROI fit, cumulated activity"
        + (" & dose**" if payload.get("dose_enabled") else "**")
    )
    st.dataframe(roi_df, width="stretch", hide_index=True)
    if payload.get("has_prediction") or payload.get("has_true"):
        st.markdown("**Percent differences on cumulated activity**")
        st.dataframe(
            dose_view.performance_table(payload), width="stretch", hide_index=True
        )
    st.download_button(
        "Download per-ROI CSV",
        data=roi_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{result_path.stem}_per_roi.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ---------------------------------------------------------------------------
# Inspect / Compare
# ---------------------------------------------------------------------------


def _inspect(record: DoseRecord, payload: dict) -> None:
    """The single-result view: header, integration choice, tabs."""
    _header(record, payload)
    if not (payload.get("rois") or {}):
        st.info("No ROIs in this result.", icon=":material/inbox:")
        return

    method = st.segmented_control(
        "Integration method",
        list(AUC_METHODS),
        default=next(iter(AUC_METHODS)),
        required=True,
        key="dose_auc_method",
        help="Fitted: the mono-exponential integrated 0→∞, suppressed when the "
        "fit is not physically admissible. Hybrid: measured points integrated "
        "with a capped tail — always finite. See the Method tab.",
    )
    auc_col = AUC_METHODS[method]
    roi_df = dose_view.roi_table(payload)
    _fit_warnings(roi_df)

    names = ["Overview", "Curves", "Radial profile", "Fit quality", "Regions"]
    if payload.get("dose_enabled"):
        names.append("Absorbed dose")
    names += ["Viewer", "Data", "Method"]
    tabs = dict(zip(names, st.tabs(names), strict=True))

    with tabs["Overview"]:
        _tab_overview(payload, roi_df, auc_col, method)
    with tabs["Curves"]:
        _tab_curves(payload, dose_view.margin_suffix(payload))
    with tabs["Radial profile"]:
        _tab_radial(payload, record.path)
    with tabs["Fit quality"]:
        _tab_fit(payload, roi_df)
    with tabs["Regions"]:
        _tab_regions(payload, roi_df, auc_col)
    if "Absorbed dose" in tabs:
        with tabs["Absorbed dose"]:
            _tab_dose(payload, roi_df)
    with tabs["Viewer"]:
        _tab_viewer(payload, record.path)
    with tabs["Data"]:
        _tab_data(payload, roi_df, record.path)
    with tabs["Method"]:
        dose_method.render(payload, dose_view.margin_suffix(payload))


def _compare_curves(loaded: list[tuple[DoseRecord, dict]]) -> None:
    """One ROI's curves, one colour per result."""
    frames = [dose_view.curve_table(p, r.label) for r, p in loaded]
    curve_df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if curve_df.empty:
        st.caption("No per-timepoint activity values in these results.")
        return
    shared = set.intersection(*[set(p.get("rois") or {}) for _, p in loaded])
    if not shared:
        st.caption("These results share no ROI names — showing every ROI instead.")
    pool = curve_df[curve_df["roi"].isin(shared)] if shared else curve_df
    roi = _roi_selector(pool, dose_view.margin_suffix(loaded[0][1]), "dose_cmp")
    sub = pool[pool["roi"] == roi]
    if sub.empty:
        return
    fig = px.line(
        sub.sort_values("timepoint_hours"),
        x="timepoint_hours",
        y="activity",
        color="run",
        line_dash="source",
        markers=True,
        title=f"Time–activity curve — {roi}",
        labels={"timepoint_hours": "time (h)", "activity": "activity (Bq)"},
    )
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch", key="dose_cmp_curve_chart")


def _compare_auc(loaded: list[tuple[DoseRecord, dict]]) -> None:
    """Cumulated activity per ROI, grouped by result."""
    hybrid = str(st.session_state.get("dose_auc_method", "")).startswith("hybrid")
    frames = [dose_view.auc_table(p, r.label, hybrid=hybrid) for r, p in loaded]
    auc_df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if auc_df.empty:
        st.caption("No cumulated activity in these results.")
        return
    fig = px.bar(
        auc_df,
        x="roi",
        y="cumulated_activity_bq_s",
        color="run",
        pattern_shape="source",
        barmode="group",
        title="Cumulated activity per ROI (Bq·s)",
        labels={"cumulated_activity_bq_s": "Ã (Bq·s)", "roi": "ROI"},
    )
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="dose_cmp_auc_chart")
    st.dataframe(auc_df, width="stretch", hide_index=True)


def _compare() -> None:
    """Several results side by side — two models on a patient, or two patients."""
    usable = [r for r in dose_store.index(local_root, _DISCOVERY_ROOTS) if r.exists]
    if len(usable) < 2:
        st.info(
            "At least two results are needed to compare — run another patient "
            "or another model on **Run → Patient dosimetry**.",
            icon=":material/compare_arrows:",
        )
        return

    picked = st.multiselect(
        "Results to compare",
        options=range(len(usable)),
        default=list(range(min(2, len(usable)))),
        format_func=lambda i: usable[i].option_label(),
        key="dose_cmp_pick",
    )
    if len(picked) < 2:
        st.caption("Pick at least two.")
        return

    loaded: list[tuple[DoseRecord, dict]] = []
    for record in (usable[int(i)] for i in picked):
        payload, error = dose_store.read_payload(record.path)
        if payload is None:
            st.error(f"{record.label}: {error}")
        else:
            loaded.append((record, payload))
    if len(loaded) < 2:
        return

    curve_tab, auc_tab = st.tabs(["Time–activity curves", "Cumulated activity"])
    with curve_tab:
        _compare_curves(loaded)
    with auc_tab:
        _compare_auc(loaded)


mode = st.segmented_control(
    "View",
    options=["Inspect", "Compare"],
    default="Inspect",
    key="dose_mode",
    label_visibility="collapsed",
)

if mode == "Compare":
    _compare()
else:
    selected_record = dose_picker.pick_result(local_root, _DISCOVERY_ROOTS)
    if selected_record is not None:
        selected_payload, load_error = dose_store.read_payload(selected_record.path)
        if selected_payload is None:
            st.error(load_error, icon=":material/error:")
        else:
            _inspect(selected_record, selected_payload)
