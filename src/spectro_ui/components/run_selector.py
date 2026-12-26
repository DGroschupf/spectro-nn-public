"""Shared sidebar run-selector with filters and favorites support."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_ui.services import prefs_service

# Inference / evaluation runs (no training history of their own) — recognised
# by run_type tag or a trailing test/val/eval token in the name. Hidden from
# the pickers by default; still selectable on Compare.
_EVAL_TYPES = {
    "eval",
    "evaluation",
    "test",
    "val",
    "validation",
    "inference",
    "infer",
    "predict",
    "prediction",
}
_EVAL_NAME_RE = re.compile(
    r"(^|[-_/])(test|val|valid|eval|inference|infer)$", re.IGNORECASE
)


def is_eval_run(row: pd.Series) -> bool:
    """True if the run is an inference/eval run rather than a training run."""
    run_type = str(row.get("run_type") or "").strip().lower()
    if run_type in _EVAL_TYPES:
        return True
    return bool(_EVAL_NAME_RE.search(str(row.get("name") or "")))


def make_label(row: pd.Series) -> str:
    """Human-readable run label used everywhere in the UI."""
    rid = str(row["run_id"])
    return f"{row['name']} ({rid[:6]})"


def enrich_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Attach standard 'label' column."""
    if runs.empty:
        return runs
    runs = runs.copy()
    runs["label"] = runs.apply(make_label, axis=1)
    return runs


def apply_filters(
    runs: pd.DataFrame,
    local_root: Path,
    key_prefix: str = "rsel",
    *,
    default_include_eval: bool = False,
) -> pd.DataFrame:
    """Render sidebar filter chips and return filtered runs frame.

    Eval/inference runs (``-test`` / ``val`` …) are dropped unless the
    "Show eval / inference runs" toggle is on — defaulting to
    ``default_include_eval`` (True on Compare, False elsewhere).
    """
    if runs.empty:
        return runs

    favs = set(prefs_service.load_prefs(local_root).get("favorite_runs", []))
    with st.sidebar:
        st.markdown("### Filter runs")

        statuses = sorted(runs["status"].dropna().unique().tolist())
        default_statuses = ["FINISHED"] if "FINISHED" in statuses else statuses
        sel_status = st.multiselect(
            "Status",
            options=statuses,
            default=default_statuses,
            key=f"{key_prefix}_status",
        )

        run_types: list[str] = []
        if "run_type" in runs.columns:
            run_types = sorted(runs["run_type"].dropna().unique().tolist())
        sel_run_type: list[str] = []
        if run_types:
            sel_run_type = st.multiselect(
                "Run type",
                options=run_types,
                default=run_types,
                key=f"{key_prefix}_run_type",
            )

        experiments = sorted(runs["experiment"].dropna().unique().tolist())
        sel_exp = st.multiselect(
            "Experiment",
            options=experiments,
            default=experiments,
            key=f"{key_prefix}_exp",
        )

        favs_only = st.checkbox(
            f":material/star: Favorites only ({len(favs)})",
            value=False,
            key=f"{key_prefix}_favs",
            disabled=not favs,
        )

        n_eval = int(runs.apply(is_eval_run, axis=1).sum())
        include_eval = st.checkbox(
            f"Show eval / inference runs ({n_eval})",
            value=default_include_eval,
            key=f"{key_prefix}_incl_eval",
            help="'-test' / 'val' inference runs. Off keeps the picker to "
            "training runs.",
            disabled=n_eval == 0,
        )

    mask = pd.Series(True, index=runs.index)
    if sel_status:
        mask &= runs["status"].isin(sel_status)
    if sel_run_type and "run_type" in runs.columns:
        mask &= runs["run_type"].isin(sel_run_type)
    if sel_exp:
        mask &= runs["experiment"].isin(sel_exp)
    if favs_only:
        mask &= runs["run_id"].isin(favs)
    if not include_eval:
        mask &= ~runs.apply(is_eval_run, axis=1)

    return runs[mask].reset_index(drop=True)


def sidebar_run_multiselect(
    runs: pd.DataFrame,
    local_root: Path,
    *,
    key: str,
    default_count: int = 2,
    label: str = "Runs to compare",
) -> list[str]:
    """Sidebar multiselect of run labels with persistence."""
    if runs.empty:
        return []

    saved = prefs_service.get_last_used(local_root, f"sel_{key}", default=[])
    # Rows sent over from the Catalog page take precedence over saved prefs,
    # so Browse → Compare/Inspect lands with the browsed models pre-selected.
    sent = st.session_state.get("browse_selected_model_ids") or []
    preferred = sent if sent else saved
    saved_labels = [
        label_str
        for label_str, rid in zip(runs["label"], runs["run_id"], strict=False)
        if rid in preferred
    ]
    if not saved_labels:
        saved_labels = runs["label"].head(default_count).tolist()

    with st.sidebar:
        st.markdown("### Select runs")
        sel = st.multiselect(
            label,
            options=runs["label"].tolist(),
            default=saved_labels,
            key=f"{key}_sel",
        )

    sel_ids = runs[runs["label"].isin(sel)]["run_id"].tolist()
    prefs_service.set_last_used(local_root, f"sel_{key}", sel_ids)
    return sel
