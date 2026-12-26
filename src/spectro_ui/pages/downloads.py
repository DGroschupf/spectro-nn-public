"""Download Center — selectively pull run artifacts from the cluster.

Pick runs, see what is already local vs available remotely, then download
exactly what you need: individual patient inferences, all inferences,
metadata only, or the full folder. **Upload** goes the other way: it pushes a
local run folder to the remote (additive, never overwriting newer files there),
e.g. evaluations computed on this machine.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_ui.components import log_view, run_selector
from spectro_ui.config import init_session_defaults, local_outputs_dir
from spectro_ui.services import (
    download_service as dl,
)
from spectro_ui.services import (
    remote_service,
    runs_service,
)

init_session_defaults()

st.title(":material/download: Downloads")

local_root = local_outputs_dir()
remote_host = st.session_state["remote_db_host"]
remote_base = st.session_state.get("remote_outputs_base", "")


# Remote reachability badge ---------------------------------------------------
conn_cols = st.columns([1, 4])
with conn_cols[0]:
    check = st.button("Check connection", key="dl_check_conn")
conn_ok = remote_service.check_connection(remote_host) if check else None
with conn_cols[1]:
    if conn_ok is True:
        st.success(f"`{remote_host}` reachable")
    elif conn_ok is False:
        st.error(f"`{remote_host}` unreachable — remote actions will fail")
    else:
        st.caption(f"Remote host: `{remote_host}` · outputs base: `{remote_base}`")

# Run selection ---------------------------------------------------------------
all_runs = runs_service.runs_overview()
if all_runs.empty:
    st.info("No runs in the database.")
    st.stop()

all_runs = run_selector.enrich_runs(all_runs)
runs = run_selector.apply_filters(all_runs, local_root, key_prefix="downloads")
if runs.empty:
    st.info("No runs match the sidebar filters.")
    st.stop()

picked = st.multiselect(
    "Runs to manage",
    options=runs["label"].tolist(),
    default=[],
    help="Pick one or more runs to inspect their local / remote artifacts.",
)
if not picked:
    st.info("Pick at least one run above to see download options.")
    st.stop()

selected = runs[runs["label"].isin(picked)]


Action = Callable[[Callable[[str], None]], tuple[bool, str]]
"""One transfer: takes a line sink, returns ``(ok, summary)``."""


def _run(run_id: str, label: str, action: Action) -> None:
    """Run *action* in a full-width log box, then rerun to refresh the index.

    The log and the outcome are parked in session state so they survive the
    rerun; :func:`_last_outcome` shows them inside the run's panel.
    """
    outcome: list[tuple[bool, str]] = []

    def runner(on_line: Callable[[str], None]) -> int:
        ok, msg = action(on_line)
        outcome.append((ok, msg))
        return 0 if ok else 1

    log_view.stream(runner, label=label, key=f"dl_{run_id}")
    ok, msg = outcome[0] if outcome else (False, "aborted")
    st.session_state[f"_dl_outcome_{run_id}"] = (ok, f"{label}: {msg}")
    dl.resolve_remote.clear()
    dl.remote_inferences.clear()
    st.rerun()


def _last_outcome(run_id: str) -> None:
    """Show the previous action's result and its log (collapsed)."""
    outcome = st.session_state.get(f"_dl_outcome_{run_id}")
    if outcome:
        ok, msg = outcome
        (st.success if ok else st.error)(msg)
    log_view.replay(f"dl_{run_id}", label="Last transfer log")


def _fetch(remote_dir: str, target: Path, files: list[str]) -> Action:
    """Action downloading *files* (npz names) plus the normalization stats."""

    def action(on_line: Callable[[str], None]) -> tuple[bool, str]:
        okc, errs = 0, []
        for i, fn in enumerate(files, start=1):
            on_line(f"[{i}/{len(files)}] {fn}")
            o, _t, e = dl.download_inferences(
                remote_host, remote_dir, target, [fn], on_line
            )
            okc += o
            errs += e
        for err in errs:
            on_line(f"FAILED {err}")
        dl.download_norm_stats(remote_host, remote_dir, target)
        msg = f"downloaded {okc}/{len(files)}"
        return not errs, msg + (f"; {len(errs)} failed (see log)" if errs else "")

    return action


def _upload(local_dir: Path, remote_dir: str) -> Action:
    """Action pushing the local run folder up (additive, ``--update``)."""
    return lambda on_line: dl.upload_full(
        remote_host, local_dir, remote_dir, excludes=["__pycache__"], on_line=on_line
    )


def _upload_button(run_id: str, local_dir: Path | None, remote_dir: str | None) -> bool:
    """Upload button; True when pressed with both ends known."""
    pressed = st.button(
        "Upload",
        key=f"upload_{run_id}",
        icon=":material/upload:",
        disabled=not (local_dir and remote_dir),
        help=(
            f"Push the local folder to `{remote_host}:{remote_dir}` — adds missing "
            "files and replaces older ones; never deletes or overwrites files "
            "that are newer on the remote."
            if local_dir and remote_dir
            else "Needs a local copy of the run and a remote outputs base."
        ),
    )
    return bool(pressed and local_dir and remote_dir)


# Per-run panels --------------------------------------------------------------
for _, row in selected.iterrows():
    run_id = str(row["run_id"])
    cands = dl.remote_candidates(row, remote_base)
    local_dir = dl.resolve_local(local_root, row, remote_base)
    remote_dir = dl.resolve_remote(remote_host, cands) if cands else None

    entries = dl.patient_index(remote_host, local_dir, remote_dir)
    n_local = sum(1 for e in entries if e.is_local)
    n_remote = sum(1 for e in entries if e.is_remote)
    n_total = len(entries)
    if local_dir:
        mark = ":material/check_circle:"
    elif remote_dir:
        mark = ":material/cloud:"
    else:
        mark = ":material/help:"

    with st.expander(
        f"{row['label']} — {n_total} inferences: {n_local} local · "
        f"{n_remote} on {remote_host}",
        icon=mark,
        expanded=len(selected) == 1,
    ):
        st.caption(
            f"local: `{local_dir or '— not downloaded —'}`  ·  "
            f"remote: `{remote_dir or '— not found —'}`"
        )
        _last_outcome(run_id)

        if remote_dir is None:
            st.warning("Run not found on the remote. Tried:")
            for c in cands:
                st.markdown(f"- `{c}`")
            if local_dir:
                upload_to = dl.remote_for(local_dir, local_root, remote_base)
                shown = upload_to or "— no remote outputs base —"
                st.caption(f"Upload target: `{shown}`")
                if _upload_button(run_id, local_dir, upload_to):
                    _run(run_id, "Upload", _upload(local_dir, upload_to))  # type: ignore[arg-type]
            continue

        target = local_dir or dl.local_for(remote_dir, local_root, remote_base)

        # Bulk actions: buttons only pick the action; it runs full-width below.
        missing = [e.filename for e in entries if not e.is_local]
        todo: tuple[str, Action] | None = None
        b = st.columns(5)
        if b[0].button(
            "Metadata",
            key=f"meta_{run_id}",
            icon=":material/download:",
            help="metrics.json + per_sample_metrics.json (for Compare)",
        ):
            todo = (
                "Metadata",
                lambda on_line, rd=remote_dir, t=target: dl.download_metadata(
                    remote_host, rd, t, on_line
                ),
            )
        if b[1].button(
            f"All not-local ({len(missing)})",
            key=f"allmiss_{run_id}",
            icon=":material/download:",
            disabled=not missing,
        ):
            todo = ("All not-local inferences", _fetch(remote_dir, target, missing))
        if b[2].button(
            "Full (no weights)",
            key=f"fullnw_{run_id}",
            icon=":material/download:",
            help="Everything except *.pt/*.ckpt/*.log",
        ):
            todo = (
                "Full (no weights)",
                lambda on_line, rd=remote_dir, t=target: dl.download_full(
                    remote_host,
                    rd,
                    t,
                    excludes=["*.pt", "*.pth", "*.ckpt", "*.log", "__pycache__"],
                    on_line=on_line,
                ),
            )
        if b[3].button(
            "Full incl. weights",
            key=f"fullw_{run_id}",
            icon=":material/download:",
            help="Whole folder including model checkpoints",
        ):
            todo = (
                "Full incl. weights",
                lambda on_line, rd=remote_dir, t=target: dl.download_full(
                    remote_host, rd, t, excludes=["__pycache__"], on_line=on_line
                ),
            )
        with b[4]:
            if _upload_button(run_id, local_dir, remote_dir):
                todo = ("Upload", _upload(local_dir, remote_dir))  # type: ignore[arg-type]
        if todo is not None:
            _run(run_id, *todo)

        # Per-patient picker ------------------------------------------------
        if not entries:
            st.caption("No inferences found for this run (no evaluation output?).")
            continue

        df = pd.DataFrame(
            {
                "patient": [e.patient_id for e in entries],
                "timepoint": [e.timepoint or "" for e in entries],
                "file": [e.filename for e in entries],
                "local": [e.is_local for e in entries],
                "remote": [e.is_remote for e in entries],
                "get": [False] * len(entries),
            }
        )
        edited = st.data_editor(
            df,
            column_config={
                "patient": st.column_config.TextColumn("Patient", disabled=True),
                "timepoint": st.column_config.TextColumn("Timepoint", disabled=True),
                "file": st.column_config.TextColumn("File", disabled=True),
                "local": st.column_config.CheckboxColumn("Local", disabled=True),
                "remote": st.column_config.CheckboxColumn(
                    "Remote", disabled=True, help=f"Present on `{remote_host}`"
                ),
                "get": st.column_config.CheckboxColumn("Get"),
            },
            hide_index=True,
            width="stretch",
            key=f"ed_{run_id}",
        )
        wanted = edited["get"] & ~edited["local"] & edited["remote"]
        to_get = edited[wanted]["file"].tolist()

        if st.button(
            f"Download {len(to_get)} selected",
            key=f"getsel_{run_id}",
            icon=":material/download:",
            type="primary",
            disabled=not to_get,
        ):
            _run(run_id, "Selected inferences", _fetch(remote_dir, target, to_get))
