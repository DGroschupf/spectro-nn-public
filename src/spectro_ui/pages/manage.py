"""Manage — bulk delete across the catalog.

Multi-select rows and delete them, or wipe an entire table. Single-record
edit/delete (alias, tags) stays on the **Import** page; this page is the bulk
counterpart for cleanup (e.g. clearing out a stale batch of datasets).

Deletes are soft (tombstoned) like everywhere else in the catalog, so they
propagate on the next **Sync** — there is no undo in the UI.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from spectro_ui.services import catalog_service as cat

st.title(":material/delete: Manage")
st.caption(
    "Bulk-delete models, inferences, evaluations, salience maps, datasets, "
    "HP searches and jobs."
)

workstation = cat.active_workstation()
st.caption(f"Workstation **{workstation}** — DB `{cat.db_path_for(workstation)}`")


def _delete_ids(
    ids: list[str],
    *,
    label: str,
    delete_fn: Callable[[str, str], str],
) -> None:
    """Delete every id, reporting per-row failures instead of stopping."""
    errors: list[str] = []
    for ref in ids:
        try:
            delete_fn(workstation, ref)
        except Exception as exc:  # noqa: BLE001 - surface inline
            errors.append(f"`{ref}`: {exc}")
    if errors:
        for err in errors:
            st.error(err)
    else:
        st.success(f"Deleted {len(ids)} {label}.")
    st.rerun()


def _selected_ids(df: pd.DataFrame, id_col: str, key: str) -> list[str]:
    """Render the selectable table and return the ids the user ticked."""
    event = st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=f"{key}_table",
    )
    rows = event.selection.rows if event and event.selection else []
    return df.iloc[rows][id_col].tolist() if rows else []


def _delete_selected_panel(
    selected_ids: list[str],
    *,
    label: str,
    total: int,
    warn: str,
    key: str,
    delete_fn: Callable[[str, str], str],
) -> None:
    """Delete-selected button plus its two-step confirmation."""
    st.caption(f"{len(selected_ids)} of {total} selected.")
    confirm_key = f"{key}_confirm_selected"
    if st.button(
        f"Delete selected ({len(selected_ids)})",
        key=f"{key}_del_selected_btn",
        disabled=not selected_ids,
    ):
        st.session_state[confirm_key] = True
    if not st.session_state.get(confirm_key):
        return

    st.warning(f"Delete {len(selected_ids)} {label}? {warn}")
    yes, no = st.columns(2)
    if yes.button("Yes, delete", type="primary", key=f"{key}_confirm_yes"):
        st.session_state[confirm_key] = False
        _delete_ids(selected_ids, label=label, delete_fn=delete_fn)
    if no.button("Cancel", key=f"{key}_confirm_no"):
        st.session_state[confirm_key] = False
        st.rerun()


def _delete_all_panel(
    df: pd.DataFrame,
    *,
    id_col: str,
    label: str,
    warn: str,
    key: str,
    delete_fn: Callable[[str, str], str],
) -> None:
    """Delete-everything expander, gated on typing the confirmation phrase."""
    with st.expander(f"Delete ALL {label} ({len(df)})", icon=":material/warning:"):
        singular = label[:-1] if label.endswith("s") else label
        st.caption(f"{warn} This clears every {singular} row for **{workstation}**.")
        typed = st.text_input("Type DELETE ALL to confirm", key=f"{key}_typed_confirm")
        if st.button(
            f"Delete all {len(df)} {label}",
            type="primary",
            disabled=typed.strip() != "DELETE ALL",
            key=f"{key}_del_all_btn",
        ):
            _delete_ids(df[id_col].tolist(), label=label, delete_fn=delete_fn)


def _manage_section(
    *,
    label: str,
    df: pd.DataFrame,
    id_col: str,
    delete_fn: Callable[[str, str], str],
    key: str,
    warn: str = "Also removes linked records.",
) -> None:
    """One tab's worth of select-and-delete + delete-all UI for a table."""
    if df.empty:
        st.caption(f"No {label} in the catalog.")
        return

    selected_ids = _selected_ids(df, id_col, key)
    col_sel, col_all = st.columns(2)
    with col_sel:
        _delete_selected_panel(
            selected_ids,
            label=label,
            total=len(df),
            warn=warn,
            key=key,
            delete_fn=delete_fn,
        )
    with col_all:
        _delete_all_panel(
            df, id_col=id_col, label=label, warn=warn, key=key, delete_fn=delete_fn
        )


tabs = st.tabs(
    [
        "Models",
        "Inferences",
        "Evaluations",
        "Salience",
        "Datasets",
        "HP searches",
        "Jobs",
    ]
)

with tabs[0]:
    _manage_section(
        label="models",
        df=cat.models_df(workstation),
        id_col="id",
        delete_fn=cat.delete_model,
        key="mgmodels",
        warn="Cascades to that model's inferences and evaluations.",
    )

with tabs[1]:
    _manage_section(
        label="inferences",
        df=cat.inferences_df(workstation),
        id_col="id",
        delete_fn=cat.delete_inference,
        key="mginf",
        warn="Cascades to evaluations linked to these inferences.",
    )

with tabs[2]:
    _manage_section(
        label="evaluations",
        df=cat.evaluations_df(workstation),
        id_col="id",
        delete_fn=cat.delete_evaluation,
        key="mgeval",
        warn="Leaf records — no cascade.",
    )

with tabs[3]:
    _manage_section(
        label="salience maps",
        df=cat.salience_df(workstation),
        id_col="id",
        delete_fn=cat.delete_salience,
        key="mgsal",
        warn="Only drops the catalog record — the npz/png on disk are untouched.",
    )

with tabs[4]:
    _manage_section(
        label="datasets",
        df=cat.npz_df(workstation),
        id_col="id",
        delete_fn=cat.delete_npz,
        key="mgnpz",
        warn="Only unregisters the alias — the .npz file on disk is untouched.",
    )

with tabs[5]:
    _manage_section(
        label="HP searches",
        df=cat.hp_df(workstation),
        id_col="id",
        delete_fn=cat.delete_hp_search,
        key="mghp",
        warn="Leaf records — no cascade.",
    )

with tabs[6]:
    _manage_section(
        label="jobs",
        df=cat.jobs_df(workstation),
        id_col="id",
        delete_fn=cat.delete_job,
        key="mgjobs",
        warn="Only removes the submission record — does not cancel a running job.",
    )
