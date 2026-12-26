"""Object analyzer — per-ROI deep-dive into dosimetry results.

Select a single ROI (kidney or lesion), inspect its shape complexity
metrics, and compare input / prediction / true across absorbed dose,
cumulated activity, and per-timepoint activity values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from spectro_ui.components import dose_picker
from spectro_ui.config import init_session_defaults

init_session_defaults()

st.title(":material/search: Object analyzer")
st.caption(
    "Deep-dive into a single ROI from a dosimetry result. "
    "Compare input / prediction / true and inspect shape complexity metrics."
)

# ---------------------------------------------------------------------------
# Load dosimetry JSON
# ---------------------------------------------------------------------------

result_path_str = st.text_input(
    "Dosimetry JSON",
    # The same session key the Dosimetry page's picker writes, so whatever is
    # open there is already filled in here.
    value=st.session_state.get(dose_picker.SELECTED_KEY, ""),
    key="oa_json_path",
    help="Path to a dosimetry JSON produced by ``spectro dosimetry``. Pick one "
    "on the **Dosimetry results** page to preselect it here.",
)
if not result_path_str:
    st.info("Point to a dosimetry JSON to begin.")
    st.stop()

result_path = Path(result_path_str).expanduser()
if not result_path.is_file():
    st.warning(f"No file at `{result_path}`.")
    st.stop()

try:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
except (json.JSONDecodeError, OSError) as exc:
    st.error(f"Could not parse JSON: {exc}")
    st.stop()

rois: dict = payload.get("rois") or {}
if not rois:
    st.info("No ROIs in this result.")
    st.stop()

timepoints: list[float] = payload.get("timepoints_hours", [])
has_pred: bool = payload.get("has_prediction", False)
has_true: bool = payload.get("has_true", False)

# ---------------------------------------------------------------------------
# ROI selector
# ---------------------------------------------------------------------------

roi_names = list(rois.keys())


def _roi_icon(name: str) -> str:
    if "kidney" in name:
        return ":material/nephrology:"
    if "lesion" in name:
        return ":material/radiology:"
    return ":material/cardiology:"


roi_choice = st.selectbox(
    "Select ROI",
    options=roi_names,
    format_func=lambda r: f"{r}",
    key="oa_roi",
)
if roi_choice is None:
    st.stop()

roi_data: dict = rois[roi_choice]
shape: dict = roi_data.get("shape", {})

# ---------------------------------------------------------------------------
# Shape complexity KPI cards
# ---------------------------------------------------------------------------

st.subheader(f"{_roi_icon(roi_choice)} {roi_choice}")

with st.container(horizontal=True):
    st.metric(
        "Volume",
        f"{roi_data.get('volume_ml', 0):.1f} mL",
        help="Number of mask voxels × voxel volume",
        border=True,
    )
    st.metric(
        "Voxels",
        f"{int(roi_data.get('n_voxels', 0)):,}",
        border=True,
    )
    _spher = shape.get("sphericity")
    st.metric(
        "Sphericity",
        f"{_spher:.3f}" if _spher is not None else "—",
        help="1.0 = perfect sphere. Lower = more irregular surface.",
        border=True,
    )
    _sv = shape.get("surface_to_volume_ratio")
    st.metric(
        "Surface / volume",
        f"{_sv:.3f}" if _sv is not None else "—",
        help="Exposed voxel faces per voxel. Higher = more surface relative to bulk.",
        border=True,
    )

with st.container(horizontal=True):
    _sol = shape.get("solidity")
    st.metric(
        "Solidity",
        f"{_sol:.3f}" if _sol is not None else "—",
        help="Volume / convex-hull volume. 1.0 = perfectly convex.",
        border=True,
    )
    _elong = shape.get("elongation")
    st.metric(
        "Elongation",
        f"{_elong:.3f}" if _elong is not None else "—",
        help="0.0 = isotropic, →1.0 = highly elongated (PCA-based).",
        border=True,
    )

# ---------------------------------------------------------------------------
# Metric comparison: dose, AUC, per-timepoint activity
# ---------------------------------------------------------------------------


metric_options = ["Absorbed dose (Gy)", "Cumulated activity (Bq·h)"]
if timepoints:
    metric_options.append("Activity per timepoint")

metric_choice = st.segmented_control(
    "Metric",
    options=metric_options,
    default="Absorbed dose (Gy)",
    key="oa_metric",
)

sources = ["input"]
if has_pred:
    sources.append("prediction")
if has_true:
    sources.append("true")

SOURCE_COLORS = {"input": "#5B8DEF", "prediction": "#EF6B6B", "true": "#6BCB77"}

if metric_choice == "Absorbed dose (Gy)":
    values = {}
    for s in sources:
        v = roi_data.get(f"dose_gy_{s}")
        if v is not None:
            values[s] = v

    if not values:
        st.caption("No dose values available for this ROI.")
    else:
        with st.container(horizontal=True):
            for s, v in values.items():
                delta = None
                if s != "input" and "input" in values:
                    pct = (
                        (v - values["input"]) / values["input"] * 100
                        if values["input"] != 0
                        else None
                    )
                    if pct is not None:
                        delta = f"{pct:+.1f}% vs input"
                st.metric(
                    f"Dose ({s})",
                    f"{v:.4f} Gy",
                    delta=delta,
                    border=True,
                )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=list(values.keys()),
                y=list(values.values()),
                marker_color=[SOURCE_COLORS.get(s, "#888") for s in values],
                text=[f"{v:.4f}" for v in values.values()],
                textposition="auto",
            )
        )
        fig.update_layout(
            title=f"Absorbed dose — {roi_choice}",
            yaxis_title="Dose (Gy)",
            xaxis_title="Source",
            height=400,
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", key="oa_dose_chart")

elif metric_choice == "Cumulated activity (Bq·h)":
    values = {}
    for s in sources:
        v = roi_data.get(f"cumulated_activity_{s}")
        if v is not None:
            values[s] = v

    if not values:
        st.caption("No cumulated activity values available for this ROI.")
    else:
        with st.container(horizontal=True):
            for s, v in values.items():
                delta = None
                if s != "input" and "input" in values:
                    pct = (
                        (v - values["input"]) / values["input"] * 100
                        if values["input"] != 0
                        else None
                    )
                    if pct is not None:
                        delta = f"{pct:+.1f}% vs input"
                st.metric(
                    f"AUC ({s})",
                    f"{v:.4e} Bq·h",
                    delta=delta,
                    border=True,
                )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=list(values.keys()),
                y=list(values.values()),
                marker_color=[SOURCE_COLORS.get(s, "#888") for s in values],
                text=[f"{v:.3e}" for v in values.values()],
                textposition="auto",
            )
        )
        fig.update_layout(
            title=f"Cumulated activity — {roi_choice}",
            yaxis_title="AUC (Bq·h)",
            xaxis_title="Source",
            height=400,
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", key="oa_auc_chart")

elif metric_choice == "Activity per timepoint":
    tp_data: list[dict] = roi_data.get("timepoints", [])
    if not tp_data:
        st.caption("No per-timepoint data available.")
    else:
        # Build tidy dataframe
        rows: list[dict] = []
        for tp in tp_data:
            t_h = tp.get("timepoint_hours")
            for s in sources:
                val = tp.get(s)
                if val is not None:
                    rows.append({"timepoint_hours": t_h, "source": s, "activity": val})

        if not rows:
            st.caption("No activity values found in timepoint data.")
        else:
            curve_df = pd.DataFrame(rows)

            # Line chart
            fig = go.Figure()
            for s in sources:
                sub = curve_df[curve_df["source"] == s].sort_values("timepoint_hours")
                if sub.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=sub["timepoint_hours"],
                        y=sub["activity"],
                        mode="lines+markers",
                        name=s,
                        line={"color": SOURCE_COLORS.get(s, "#888")},
                        marker={"size": 8},
                    )
                )
            fig.update_layout(
                title=f"Time–activity curve — {roi_choice}",
                xaxis_title="Time post-injection (h)",
                yaxis_title="Activity (Bq, summed over ROI)",
                height=440,
                legend={"orientation": "h", "y": -0.15},
            )
            st.plotly_chart(fig, width="stretch", key="oa_tac_chart")

            # Per-timepoint comparison table
            pivot = curve_df.pivot(
                index="timepoint_hours", columns="source", values="activity"
            ).reset_index()

            # Add percent-difference columns
            if has_pred and "input" in pivot.columns and "prediction" in pivot.columns:
                pivot["pred vs input (%)"] = (
                    (pivot["prediction"] - pivot["input"])
                    / pivot["input"].replace(0, pd.NA)
                    * 100
                ).round(1)
            if has_true and "input" in pivot.columns and "true" in pivot.columns:
                pivot["input vs true (%)"] = (
                    (pivot["input"] - pivot["true"])
                    / pivot["true"].replace(0, pd.NA)
                    * 100
                ).round(1)
            if (
                has_pred
                and has_true
                and "prediction" in pivot.columns
                and "true" in pivot.columns
            ):
                pivot["pred vs true (%)"] = (
                    (pivot["prediction"] - pivot["true"])
                    / pivot["true"].replace(0, pd.NA)
                    * 100
                ).round(1)

            st.dataframe(pivot, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Percent differences summary
# ---------------------------------------------------------------------------

pct_keys = [
    ("pct_diff_prediction_vs_input", "Prediction vs input"),
    ("pct_diff_input_vs_true", "Input vs true"),
    ("pct_diff_prediction_vs_true", "Prediction vs true"),
]
pct_vals = [
    (label, roi_data.get(key))
    for key, label in pct_keys
    if roi_data.get(key) is not None
]

if pct_vals:
    st.subheader("Cumulated activity differences")
    with st.container(horizontal=True):
        for label, val in pct_vals:
            st.metric(label, f"{val:+.1f} %", border=True)

# ---------------------------------------------------------------------------
# Raw JSON expander
# ---------------------------------------------------------------------------

with st.expander("Raw ROI data"):
    st.json(roi_data)
