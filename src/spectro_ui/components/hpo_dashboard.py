"""Shared Optuna search dashboard: trial metrics, history, importance, trajectory.

Renders purely from already-fetched text (``study.journal`` contents, plus an
optional training-log excerpt) so the same view works for a cluster job
(jobs.py, journal pulled over ssh), a local job (run.py, journal read off
disk) and a bare path a user points at (the Analyze → Search page) without
this module knowing where the text came from.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from spectro_ui.components import hpo_charts, hpo_space
from spectro_ui.config import local_outputs_dir
from spectro_ui.services import study_journal_service

# Enough dimensions to show structure, few enough that the first render is
# still readable without the user touching a single tick box.
_VECTOR_SPACE_DEFAULT_AXES = 3
_MIN_PLANE_PARAMS = 2


def _render_journal_download(journal_text: str, preset: str, jid: str) -> None:
    """Keep the fetched ``study.journal`` for this search in the outputs folder.

    The journal is the search's full record — the page only ever holds a
    fetched copy in memory, so a run whose scratch space is cleaned on the
    cluster (or a run inspected by path only) is otherwise unrecoverable.
    """
    if not journal_text.strip():
        st.caption("No `study.journal` reachable for this job yet.")
        return

    filename = study_journal_service.journal_filename(preset, jid)
    dest_dir = local_outputs_dir() / "hpo_journals"

    j_c1, j_c2 = st.columns(2)
    with j_c1:
        if st.button(
            "Save to outputs folder",
            icon=":material/save:",
            key=f"journal_save_{jid}",
            width="stretch",
            help=f"Writes {filename} into the local outputs folder",
        ):
            try:
                saved = study_journal_service.save_study_journal(
                    journal_text, dest_dir, filename
                )
            except OSError as exc:
                st.error(f"Could not write the journal: {exc}")
            else:
                st.success(f"Saved `{saved}`")
    with j_c2:
        st.download_button(
            "Download study.journal",
            data=journal_text,
            file_name=filename,
            mime="application/x-ndjson",
            icon=":material/download:",
            key=f"journal_dl_{jid}",
            width="stretch",
        )
    st.caption(f"Outputs folder: `{dest_dir}`")


def _default_axis_params(
    candidates: list[str], importance_df: pd.DataFrame
) -> list[str]:
    """Dimensions to span the space with before the user picks any.

    Ranked by association with the objective, so the opening view already
    shows the axes the search's outcome actually came from.
    """
    ranked = [
        p for p in importance_df.get("parameter", []) if p in candidates
    ] or candidates
    return list(ranked[:_VECTOR_SPACE_DEFAULT_AXES])


def _axis_tickboxes(candidates: list[str], defaults: list[str], jid: str) -> list[str]:
    """One tick box per searched parameter; returns the ones switched on.

    Keys are indexed rather than named — parameter names like
    ``model.num_filters`` are fine as widget keys, but the index keeps them
    stable if a later trial introduces a parameter mid-search.
    """
    picked: list[str] = []
    cols = st.columns(min(4, len(candidates)) or 1)
    for i, param in enumerate(candidates):
        with cols[i % len(cols)]:
            if st.checkbox(param, value=param in defaults, key=f"vs_axis_{jid}_{i}"):
                picked.append(param)
    return picked


def _vector_space_filters(trials_df: pd.DataFrame, jid: str) -> pd.DataFrame:
    """Trim which trials the space draws, without rescaling it.

    The axes stay calibrated on the whole search, so dragging these reads as
    trials disappearing from a fixed picture rather than the picture
    redrawing itself around what is left.
    """
    bounds = hpo_space.objective_bounds(trials_df)
    f_c1, f_c2, f_c3 = st.columns([2, 1.4, 1], vertical_alignment="bottom")

    span: tuple[float, float] | None = None
    with f_c1:
        if bounds is not None and bounds[0] < bounds[1]:
            span = st.slider(
                "Objective range",
                min_value=bounds[0],
                max_value=bounds[1],
                value=bounds,
                format="%.5g",
                key=f"vs_obj_{jid}",
                help="Keep only trials scoring inside this band (lower is better).",
            )

    with f_c2:
        stride = st.slider(
            "Keep every Nth trial",
            min_value=1,
            max_value=max(2, min(20, len(trials_df) // 2)),
            value=1,
            key=f"vs_stride_{jid}",
            help="Thins a long, self-crossing path down to its coarse shape.",
        )

    with f_c3:
        completed_only = st.toggle(
            "Completed only",
            value=False,
            key=f"vs_done_{jid}",
            help="Drop pruned, failed and still-running trials.",
        )

    filtered = hpo_space.filter_trials(
        trials_df,
        objective_range=span,
        stride=stride,
        completed_only=completed_only,
    )
    st.caption(f"Drawing **{len(filtered)}** of {len(trials_df)} recorded trials.")
    return filtered


def _render_vector_space(
    trials_df: pd.DataFrame,
    param_names: list[str],
    importance_df: pd.DataFrame,
    jid: str,
) -> None:
    """The ticked parameters as one 3-D vector space, with the search's path."""
    candidates = hpo_space.axis_candidates(trials_df, param_names)
    if not candidates:
        st.caption("No parameter has varied across trials yet.")
        return

    st.caption(
        "Tick the dimensions that span the space. Each becomes one "
        "unit-length vector — same length for every parameter, with ticks "
        "placed at the values this search actually reached."
    )
    selected = _axis_tickboxes(
        candidates, _default_axis_params(candidates, importance_df), jid
    )
    if not selected:
        st.caption("Tick at least one parameter to build the vector space.")
        return

    opt_c1, opt_c2 = st.columns(2)
    with opt_c1:
        show_ticks = st.toggle("Axis ticks", value=True, key=f"vs_ticks_{jid}")
    with opt_c2:
        show_labels = st.toggle("Trial numbers", value=True, key=f"vs_labels_{jid}")

    filtered = _vector_space_filters(trials_df, jid)
    if filtered.empty:
        st.caption("No trial matches the current filters.")
        return

    fig = hpo_space.build_vector_space_figure(
        filtered,
        param_names,
        selected,
        height=620,
        show_ticks=show_ticks,
        show_trial_labels=show_labels,
        calibration_df=trials_df,
    )
    if fig is None:
        st.caption("No trial yet carries both a score and every ticked parameter.")
        return

    st.plotly_chart(fig, width="stretch", key=f"vs_fig_{jid}")
    st.caption(
        "Drag to rotate. A trial sits at the sum of its per-parameter "
        "positions along the ticked vectors, so the space is calibrated "
        "rather than distance-preserving — read each axis on its own ticks."
    )

    axes = hpo_space.build_axes(trials_df.dropna(subset=selected), selected)
    with st.expander("What each vector spans", icon=":material/straighten:"):
        st.dataframe(
            hpo_space.axis_legend_rows(axes),
            width="stretch",
            hide_index=True,
        )


def _render_param_plane(
    trials_df: pd.DataFrame,
    param_names: list[str],
    importance_df: pd.DataFrame,
    jid: str,
) -> None:
    """The path plotted against two real parameters, at their own units."""
    numeric_params = hpo_charts.numeric_param_names(trials_df, param_names)
    if len(numeric_params) < _MIN_PLANE_PARAMS:
        st.caption("Need 2+ numeric parameters for this view.")
        return

    # Default to the two most influential params so the first render is
    # already the informative pair.
    ranked = [
        p for p in importance_df["parameter"] if p in numeric_params
    ] or numeric_params
    ax_c1, ax_c2 = st.columns(2)
    with ax_c1:
        px = st.selectbox(
            "X axis",
            options=numeric_params,
            index=numeric_params.index(ranked[0]),
            key=f"traj_x_{jid}",
        )
    with ax_c2:
        y_default = next((p for p in ranked if p != px), numeric_params[0])
        py = st.selectbox(
            "Y axis",
            options=numeric_params,
            index=numeric_params.index(y_default),
            key=f"traj_y_{jid}",
        )

    plane = hpo_charts.build_param_plane_chart(
        trials_df, px, py, param_names, height=460
    )
    if plane is None:
        st.caption("Not enough trials with both parameters recorded yet.")
        return
    st.altair_chart(plane, width="stretch")


def _render_metrics_and_best(hpo_summary: dict) -> tuple[str, str]:
    """Trial-count metrics + best-trial callout. Returns (target_col, label)."""
    k1, k2, k3, k4 = st.columns(4, vertical_alignment="center")
    with k1:
        st.metric("Total trials", hpo_summary["total"], border=False)
    with k2:
        st.metric("Succeeded", hpo_summary["completed"], border=False)
    with k3:
        st.metric("Pruned", hpo_summary["pruned"], border=False)
    with k4:
        st.metric("Failed", hpo_summary["failed"], border=False)

    # What the study actually minimises — the Optuna objective when
    # available, only falling back to a log-scraped train_loss.
    target_col = hpo_summary.get("target_col", "objective")
    target_label = hpo_summary.get("target_label", "Objective")

    if hpo_summary.get("best_trial"):
        bt = hpo_summary["best_trial"]
        best_score = bt.objective if bt.objective is not None else bt.train_loss
        best_score_str = f"{best_score:.6f}" if best_score is not None else "—"
        st.info(
            f":material/trophy: **Best Trial #{bt.trial}** "
            f"· {target_label}: `{best_score_str}` (lower is better)",
            icon=":material/star:",
        )
    return target_col, target_label


def _render_history_and_trials(
    trials_df: pd.DataFrame,
    target_col: str,
    target_label: str,
    hpo_scale: str,
) -> None:
    """Optimization history: metric per trial + running best-so-far, plus raw table."""
    valid_trials = trials_df.dropna(subset=[target_col])
    if not valid_trials.empty:
        hist_chart = hpo_charts.build_optimization_history_chart(
            valid_trials,
            x_col="trial",
            scale_type=hpo_scale or "Log",
            height=200,
        )
        if hist_chart is not None:
            st.caption(f"{target_label} per trial (grey) and running best (red)")
            st.altair_chart(hist_chart, width="stretch")

    with st.expander(
        f"Trials breakdown ({len(trials_df)} recorded)",
        expanded=False,
        icon=":material/list:",
    ):
        st.dataframe(trials_df, width="stretch", hide_index=True)


def _render_importance_and_contour(
    trials_df: pd.DataFrame, importance_df: pd.DataFrame
) -> None:
    ins_c1, ins_c2 = st.columns([1, 1.3], gap="medium")
    with ins_c1:
        st.caption("What matters — association with loss")
        imp_chart = hpo_charts.build_param_importance_chart(importance_df, height=220)
        if imp_chart is not None:
            st.altair_chart(imp_chart, width="stretch")
        else:
            st.caption("Not enough data yet.")

    with ins_c2:
        numeric_top = (
            importance_df.loc[importance_df["is_numeric"], "parameter"].tolist()
            if not importance_df.empty
            else []
        )
        if len(numeric_top) >= 2:
            cx, cy = numeric_top[0], numeric_top[1]
            st.caption(f"Where it's good — mean loss over {cx} × {cy}")
            contour = hpo_charts.build_param_contour_chart(
                trials_df, cx, cy, height=220
            )
            if contour is not None:
                st.altair_chart(contour, width="stretch")
            else:
                st.caption("Not enough spread yet for a contour view.")
        else:
            st.caption("Need 2+ numeric params for a contour view.")


def _render_param_summary_table(param_summary_df: pd.DataFrame) -> None:
    if param_summary_df is None or param_summary_df.empty:
        return
    with st.expander(
        "Per-parameter range & tendency",
        expanded=False,
        icon=":material/table_chart:",
    ):
        cfg_text = st.column_config.TextColumn
        cfg_num = st.column_config.NumberColumn
        st.dataframe(
            param_summary_df,
            width="stretch",
            hide_index=True,
            column_config={
                "parameter": cfg_text("Parameter", width="medium"),
                "explored_range": cfg_text("Range Covered", width="medium"),
                "best_value": cfg_text("Best Value", width="small"),
                "tendency": cfg_text("Tendency / Direction", width="large"),
                "samples": cfg_num("Trials", width="small"),
            },
        )


def _render_trajectory(
    trials_df: pd.DataFrame,
    param_names: list[str],
    importance_df: pd.DataFrame,
    target_label: str,
    jid: str,
) -> None:
    # Whole-parameter-space overview: every ticked dimension becomes a unit
    # vector in one 3-D space, with the sampler's path drawn trial-to-trial
    # so each move and its parameter delta is readable.
    st.markdown("##### :material/timeline: Search Trajectory Through Parameter Space")
    st.caption(
        "Each point is one trial; lines follow the sampler trial to trial — "
        "hover one to see exactly which parameters changed and what it "
        "bought. Red → yellow → green is worst → best "
        f"{target_label.lower()} across the whole search."
    )

    traj_space = st.segmented_control(
        "Trajectory axes",
        options=["3D vector space", "Parameter axes"],
        default="3D vector space",
        key=f"traj_space_{jid}",
        label_visibility="collapsed",
    )

    if traj_space == "Parameter axes":
        _render_param_plane(trials_df, param_names, importance_df, jid)
    else:
        _render_vector_space(trials_df, param_names, importance_df, jid)


def _render_scatter_grid(
    trials_df: pd.DataFrame, param_names: list[str], hpo_scale: str
) -> None:
    with st.expander(
        "Per-parameter scatter detail",
        expanded=False,
        icon=":material/scatter_plot:",
    ):
        build_param_chart = hpo_charts.build_parameter_scatter_chart
        for i in range(0, len(param_names), 2):
            p_chunk = param_names[i : i + 2]
            p_cols = st.columns(len(p_chunk))
            for p_col, p_name in zip(p_cols, p_chunk, strict=False):
                with p_col:
                    p_chart = build_param_chart(
                        trials_df,
                        p_name,
                        scale_type=(hpo_scale or "Log"),
                        height=190,
                    )
                    if p_chart is not None:
                        st.caption(f"**{p_name}** vs Loss")
                        st.altair_chart(p_chart, width="stretch")


def _render_param_insights(
    trials_df: pd.DataFrame,
    param_names: list[str],
    param_summary_df: pd.DataFrame,
    target_label: str,
    hpo_scale: str,
    jid: str,
) -> None:
    st.markdown("##### :material/tune: Parameter Importance & Optimization Insights")
    importance_df = hpo_charts.compute_param_importance(trials_df, param_names)
    _render_importance_and_contour(trials_df, importance_df)
    _render_param_summary_table(param_summary_df)
    _render_trajectory(trials_df, param_names, importance_df, target_label, jid)
    _render_scatter_grid(trials_df, param_names, hpo_scale)


def render(
    jid: str,
    journal_text: str,
    log_text: str = "",
    *,
    preset: str = "",
) -> None:
    """Full Optuna search dashboard for one study, from already-fetched text.

    ``jid`` seeds every widget key, so two dashboards on the same page (e.g.
    the Jobs monitor's per-job cards) never collide. ``log_text`` is optional
    — a training-log excerpt only enriches trial parsing when the journal
    alone is incomplete; a bare ``study.journal`` (path-based analysis) works
    with it left empty.
    """
    hpo_summary = study_journal_service.extract_hpo_summary(log_text, journal_text)
    with st.container(border=True):
        s_h1, s_h2 = st.columns([2, 1], vertical_alignment="center")
        with s_h1:
            st.markdown("#### :material/travel_explore: Optuna Search Trials")
        with s_h2:
            hpo_scale = st.segmented_control(
                "Scale",
                options=["Log", "Linear"],
                default="Log",
                key=f"hpo_scale_{jid}",
                label_visibility="collapsed",
            )

        _render_journal_download(journal_text, preset, jid)

        if not hpo_summary:
            # Separate the two ways this can be empty: no journal reached the
            # page at all, or one did and held no trial records yet. Reporting
            # "waiting to be written" for a journal already on disk sends the
            # reader looking for the wrong problem.
            if journal_text.strip():
                st.info(
                    f"Read {len(journal_text.splitlines())} journal line(s) for this "
                    "study, but no trial has been recorded in them yet — Optuna "
                    "writes a trial once it starts.",
                    icon=":material/hourglass_top:",
                )
            else:
                st.info(
                    "No `study.journal` reached this page yet. It is written to "
                    "the run's `output_dir/optuna/`; the search must have logged "
                    "its output dir (or the preset must name a matching folder) "
                    "for the page to find it.",
                    icon=":material/hourglass_top:",
                )
            return

        target_col, target_label = _render_metrics_and_best(hpo_summary)

        trials_df = hpo_summary.get("trials_df")
        if trials_df is not None and not trials_df.empty:
            _render_history_and_trials(
                trials_df, target_col, target_label, hpo_scale or "Log"
            )

        param_names = hpo_summary.get("param_names", [])
        param_summary_df = hpo_summary.get("param_summary_df")
        if param_names and trials_df is not None and not trials_df.empty:
            _render_param_insights(
                trials_df,
                param_names,
                param_summary_df,
                target_label,
                hpo_scale or "Log",
                jid,
            )
