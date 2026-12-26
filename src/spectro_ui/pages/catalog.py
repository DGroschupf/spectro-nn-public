"""Catalog — browse everything the catalog knows, read-only.

Models, inferences, evaluations, salience maps, datasets and HP searches as
selectable tables. Selecting model rows hands them to Compare / Inspect /
Evaluate (they pre-fill from the selection). Create/single edit-delete live
on the Import page, bulk delete on the Manage page; cross-machine merges on
the Sync page.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from spectro_ui.services import catalog_service as cat

st.title(":material/library_books: Catalog")
st.caption(
    "Browse models, inferences, evaluations, datasets and HP searches. "
    "Add or edit records on the **Import** page."
)

workstation = cat.active_workstation()
st.caption(f"Workstation **{workstation}** — DB `{cat.db_path_for(workstation)}`")

# --- Status ----------------------------------------------------------------
c = cat.counts(workstation)
cols = st.columns(6)
for col, (label, key) in zip(
    cols,
    [
        ("Models", "models"),
        ("Inferences", "inferences"),
        ("Evaluations", "evaluations"),
        ("Salience", "salience"),
        ("Datasets", "datasets"),
        ("HP searches", "hp_searches"),
    ],
    strict=True,
):
    col.metric(label, c[key], border=True)

tabs = st.tabs(
    ["Models", "Inferences", "Evaluations", "Salience", "Datasets", "HP searches"]
)

# ===========================================================================
# Models — selectable; selection flows to the Analyze pages
# ===========================================================================
with tabs[0]:
    models = cat.models_df(workstation)
    event = st.dataframe(
        models,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key="catalog_models_table",
    )
    picked_rows = event.selection.rows if event and event.selection else []
    picked_ids = models.iloc[picked_rows]["id"].tolist() if len(picked_rows) > 0 else []

    if picked_ids:
        st.session_state["browse_selected_model_ids"] = picked_ids
        st.caption(
            f"**{len(picked_ids)}** model(s) selected — Compare, Inspect and "
            "Evaluate will pre-fill with them."
        )
        with st.expander("Model details", expanded=True):
            detail_id = (
                picked_ids[0]
                if len(picked_ids) == 1
                else st.selectbox("Model", options=picked_ids, key="catalog_detail")
            )
            # The table frame is slim (no JSON blobs) — pull the full row for
            # the one model being inspected.
            row = cat.model_detail(workstation, detail_id)
            left, right = st.columns(2)
            with left:
                st.markdown(f"**{detail_id}**  \nalias: `{row.get('alias') or '—'}`")
                st.caption(
                    f"trained on {row.get('training_machine')} · "
                    f"{str(row.get('training_start_datetime'))[:19]}"
                )
                ckpt = cat.resolve_abs(
                    workstation,
                    row["checkpoint_workstation"],
                    row["checkpoint_path_relative"],
                )
                st.caption(f"checkpoint `{ckpt}`")
            with right:
                raw_metrics = row.get("metrics")
                if isinstance(raw_metrics, str):
                    try:
                        raw_metrics = json.loads(raw_metrics)
                    except (ValueError, TypeError):
                        raw_metrics = None
                if isinstance(raw_metrics, dict) and raw_metrics:
                    st.dataframe(
                        pd.DataFrame(
                            sorted(raw_metrics.items()), columns=["metric", "value"]
                        ),
                        hide_index=True,
                        height=220,
                    )
                else:
                    st.caption("No metrics stored on the model row.")

# ===========================================================================
# Inferences
# ===========================================================================
with tabs[1]:
    inferences = cat.inferences_df(workstation)
    inf_event = st.dataframe(
        inferences,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key="catalog_inferences_table",
    )
    inf_rows = inf_event.selection.rows if inf_event and inf_event.selection else []
    if len(inf_rows) > 0:
        st.session_state["browse_selected_inference_ids"] = inferences.iloc[inf_rows][
            "id"
        ].tolist()
        st.caption(f"{len(inf_rows)} inference(s) selected.")

# ===========================================================================
# Evaluations
# ===========================================================================
with tabs[2]:
    st.dataframe(cat.evaluations_df(workstation), width="stretch", hide_index=True)
    st.caption("Visualize a single evaluation on the **Evaluate** page.")

# ===========================================================================
# Salience maps
# ===========================================================================
with tabs[3]:
    st.dataframe(cat.salience_df(workstation), width="stretch", hide_index=True)
    st.caption("View a map (overlay + 3D) on the **Salience** page.")

# ===========================================================================
# Datasets (NPZ aliases)
# ===========================================================================
with tabs[4]:
    st.dataframe(cat.npz_df(workstation), width="stretch", hide_index=True)
    st.caption("Register new NPZ datasets on the **Import** page.")

# ===========================================================================
# Hyperparameter searches
# ===========================================================================
with tabs[5]:
    hp = cat.hp_df(workstation)
    st.dataframe(hp, width="stretch", hide_index=True)
    if hp.empty:
        st.info(
            "No searches recorded yet. New `spectro optimize` runs log here "
            "automatically; import old ones on the **Import** page "
            "(run dir with `search_results.json`)."
        )
    else:
        names = hp["search_name"].tolist()
        pick = st.selectbox("Search", options=names, key="catalog_hp_pick")
        detail = cat.hp_search_detail(workstation, pick)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Best value",
            f"{detail['best_value']:.4f}"
            if detail.get("best_value") is not None
            else "—",
        )
        m2.metric("Trials", detail.get("n_trials") or "—")
        m3.metric("Objective", detail.get("objective_metric") or "weighted RC/NMAE")
        dur = detail.get("search_duration_seconds")
        m4.metric("Duration", f"{dur / 3600:.1f} h" if dur else "—")

        best = detail.get("best_params") or {}
        trials = detail.get("trials_metadata") or []
        left, right = st.columns([1, 2])
        with left:
            st.markdown("**Best parameters**")
            if best:
                # Params mix floats with categoricals ("silu"); a mixed object
                # column is not Arrow-serialisable, so show them as text.
                st.dataframe(
                    pd.DataFrame(
                        [(k, str(v)) for k, v in sorted(best.items())],
                        columns=["param", "value"],
                    ),
                    hide_index=True,
                )
            else:
                st.caption("No best_params stored.")
        with right:
            if trials:
                tdf = pd.DataFrame(trials)
                if {"number", "value"}.issubset(tdf.columns):
                    tdf = tdf.sort_values("number")
                    # Running best makes the search's convergence visible.
                    tdf["best_so_far"] = tdf["value"].cummin()
                    fig = px.scatter(
                        tdf, x="number", y="value", title="Optimization history"
                    )
                    fig.add_scatter(
                        x=tdf["number"],
                        y=tdf["best_so_far"],
                        mode="lines",
                        name="best so far",
                    )
                    fig.update_layout(height=320, margin={"t": 40, "b": 0})
                    st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No per-trial metadata stored for this search.")
        if trials:
            with st.expander("All completed trials (best first)"):
                tdf = pd.DataFrame(trials)
                params_df = (
                    pd.json_normalize(tdf["params"]) if "params" in tdf else None
                )
                shown = tdf.drop(columns=["params"], errors="ignore")
                if params_df is not None:
                    shown = pd.concat([shown, params_df], axis=1)
                if "value" in shown.columns:
                    shown = shown.sort_values("value")
                st.dataframe(shown, width="stretch", hide_index=True)
