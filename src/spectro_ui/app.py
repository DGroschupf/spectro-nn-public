"""Streamlit entrypoint.

Grouped navigation (``st.navigation``) plus the shared sidebar. The sidebar is
the single config surface: pick the active (local) workstation and a remote
peer; every host/path the pages need is derived from the workstation registry
(``spectro_db.io.paths``) and written into the session keys the pages read.
``set_page_config`` is called once here — the individual page scripts must not
call it again.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from spectro_ui.config import derived_local_outputs, seed_session_defaults
from spectro_ui.services import catalog_service as cat

st.set_page_config(
    page_title="spectro-nn", layout="wide", page_icon=":material/neurology:"
)

# A reset (button below) clears the derivation token and the derived keys;
# must run before the widgets bound to those keys are created.
if st.session_state.pop("_reset_paths", False):
    for _key in (
        "_ws_token",
        "local_outputs_dir",
        "remote_db_host",
        "remote_db_path",
        "remote_outputs_base",
        "remote_inference_host",
    ):
        st.session_state.pop(_key, None)

# Seed missing OR blank values from config.yaml so a cleared field can't
# leave the app with an empty host/path for the rest of the session.
seed_session_defaults()

with st.sidebar:
    st.subheader("spectro-nn")
    st.caption("Training & inference hub")

    ws_options = cat.workstations()
    # Preselect the machine this app runs on. cat.auto_pick() only returns a
    # workstation that is usable here, so the picker never opens on a foreign
    # one that the guard below would immediately reject.
    auto_ws, auto_why = cat.auto_pick()
    if st.session_state.get("active_workstation") not in ws_options:
        st.session_state["active_workstation"] = auto_ws
    active_ws = st.selectbox(
        "This workstation",
        options=ws_options,
        key="active_workstation",
        format_func=lambda w: (
            w if cat.is_local_workstation(w) else f"{w} (not on this machine)"
        ),
        help="The machine this app runs on. Catalog reads/writes and local "
        "paths resolve against its registry entry.",
    )
    # A workstation whose base dir is absent here cannot be the active one —
    # its catalog lives on another machine and only arrives via Sync. Without
    # this guard every page would crash trying to mkdir a foreign path.
    if not cat.is_local_workstation(active_ws):
        local = cat.local_workstations()
        hint = (
            f"Pick the workstation you are on (**{'**, **'.join(local)}**)."
            if local
            else "No known workstation's base dir exists here — check "
            "`~/.spectro/workstations.yaml`."
        )
        st.error(
            f"**{active_ws}**'s base dir "
            f"(`{cat.resolved_paths(active_ws)['base_dir']}`) does not exist "
            f"on this machine. {hint} To see {active_ws}'s models here, "
            "pull them on the **Sync** page — catalogs are merged over "
            "rsync/ssh, never read remotely."
        )
        st.stop()
    # Say which signal picked the machine — the weaker ones are worth pinning.
    _WHY = {
        "env": "Auto-detected **{ws}** (SPECTRO_WORKSTATION).",
        "filesystem": "Detected **{ws}** from its dataset paths — set "
        "SPECTRO_WORKSTATION to pin it.",
        "hostname": "Guessed **{ws}** from hostname — set SPECTRO_WORKSTATION "
        "to pin it.",
        "base-dir": ":material/warning: Fell back to **{ws}** (deepest local "
        "base dir) — set SPECTRO_WORKSTATION to pin it.",
        "fallback": ":material/warning: No workstation detected here — set "
        "SPECTRO_WORKSTATION (mac|cluster|nuk).",
    }
    if active_ws == auto_ws:
        st.caption(_WHY[auto_why].format(ws=auto_ws))
    else:
        st.caption(f"Picked by hand — auto-detect says **{auto_ws}**.")

    peers = [w for w in ws_options if w != active_ws]
    if st.session_state.get("remote_workstation") not in peers:
        st.session_state["remote_workstation"] = next(
            (w for w in peers if cat.ssh_host_for(w)),
            peers[0] if peers else active_ws,
        )
    remote_ws = st.selectbox(
        "Remote peer",
        options=peers or ws_options,
        key="remote_workstation",
        help="Peer workstation used for Sync pulls, remote inference and "
        "artifact downloads. Host + paths derive from the registry.",
    )

    # Re-derive the session keys the pages consume whenever a pick changes.
    # Manual edits in the Advanced expander persist until the next change.
    _token = (active_ws, remote_ws)
    if st.session_state.get("_ws_token") != _token:
        st.session_state["_ws_token"] = _token
        _local = cat.resolved_paths(active_ws)
        _remote = cat.resolved_paths(remote_ws)
        st.session_state["remote_db_host"] = _remote["ssh_host"]
        st.session_state["remote_db_path"] = _remote["db_path"]
        st.session_state["remote_outputs_base"] = _remote["outputs_base"]
        st.session_state["remote_inference_host"] = _remote["inference_host"]
        st.session_state["local_outputs_dir"] = derived_local_outputs(
            Path(_local["outputs_base"])
        )

    st.caption(
        f"DB `{cat.db_path_for(active_ws)}`\n\n"
        f"Peer `{st.session_state['remote_db_host'] or '—'}:"
        f"{st.session_state['remote_outputs_base']}`"
    )

    with st.expander("Advanced overrides", expanded=False):
        st.caption(
            "Derived from the workstation registry — edit only for temporary use."
        )
        st.text_input("Local outputs dir", key="local_outputs_dir")
        st.text_input("Remote db host (ssh)", key="remote_db_host")
        st.text_input("Remote catalog DB path", key="remote_db_path")
        st.text_input("Remote outputs base", key="remote_outputs_base")
        st.text_input("Remote inference host (ssh)", key="remote_inference_host")
        if st.button("Reset to derived values", key="reset_paths_btn"):
            st.session_state["_reset_paths"] = True
            st.rerun()

navigation = st.navigation(
    {
        "Browse": [
            st.Page(
                "pages/catalog.py",
                title="Catalog",
                icon=":material/library_books:",
                default=True,
            ),
        ],
        # Run = "make something new", one page per thing you can start. These
        # were tabs on a single page; a six-tab page hid the one you wanted and
        # rebuilt the other five on every rerun.
        "Run": [
            st.Page("pages/train.py", title="Train", icon=":material/model_training:"),
            st.Page("pages/inference.py", title="Inference", icon=":material/bolt:"),
            st.Page(
                "pages/dose_run.py",
                title="Patient dosimetry",
                icon=":material/personal_injury:",
            ),
            st.Page(
                "pages/evaluate.py", title="Evaluate", icon=":material/fact_check:"
            ),
            st.Page(
                "pages/jobs.py",
                title="Jobs (cluster)",
                icon=":material/rocket_launch:",
            ),
        ],
        # Analyze = "read something that exists". Nothing here starts a job.
        "Analyze": [
            st.Page("pages/compare.py", title="Compare", icon=":material/compare:"),
            # Reads the per-epoch trace sidecar, not the catalog, so it works
            # on a run that is still training — the catalog only gets its
            # per-epoch metrics at end_run.
            st.Page(
                "pages/grokking.py",
                title="Grokking",
                icon=":material/monitoring:",
            ),
            st.Page(
                "pages/dosimetry.py",
                title="Dosimetry results",
                icon=":material/radiology:",
            ),
            st.Page(
                "pages/object_analyzer.py",
                title="Object analyzer",
                icon=":material/search:",
            ),
            st.Page(
                "pages/salience.py",
                title="Salience",
                icon=":material/flashlight_on:",
            ),
            st.Page("pages/inspect.py", title="Inspect", icon=":material/view_in_ar:"),
            st.Page(
                "pages/search_analysis.py",
                title="Search",
                icon=":material/travel_explore:",
            ),
        ],
        "Manage": [
            st.Page("pages/import_.py", title="Import", icon=":material/upload:"),
            st.Page("pages/manage.py", title="Manage", icon=":material/delete:"),
            st.Page("pages/sync.py", title="Sync", icon=":material/sync:"),
            st.Page(
                "pages/downloads.py", title="Downloads", icon=":material/download:"
            ),
        ],
        "Help": [
            st.Page(
                "pages/config_builder.py",
                title="Config builder",
                icon=":material/build:",
            ),
            st.Page("pages/manual.py", title="Manual", icon=":material/menu_book:"),
        ],
    }
)
navigation.run()
