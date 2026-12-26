"""Sync — merge catalogs between this workstation and a peer, one or both ways.

Pick the peer and a direction. **Pull** merges the peer's catalog into this
one: directly when the peer's DB file is readable locally (mounted share),
otherwise after rsyncing it over ssh. **Both ways** then pushes a snapshot of
this (now merged) catalog to the peer and merges it there with the peer's own
``spectro db sync`` (the registry's ``spectro_cmd``), so both ends converge.
Merges are diff-based, last-write-wins, atomic and idempotent; deletes
propagate as soft tombstones. Importers (run dirs, NPZ) live on the Import page.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import streamlit as st

from spectro_ui.components import log_view
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import remote_service

st.title(":material/sync: Sync")

workstation = cat.active_workstation()
st.caption(
    f"Merge target: **{workstation}** — `{cat.db_path_for(workstation)}` "
    "(change the workstation in the sidebar)."
)

ws_options = cat.workstations()
peers = [w for w in ws_options if w != workstation]
default_peer = st.session_state.get("remote_workstation")
peer = st.selectbox(
    "Peer workstation to pull from",
    options=peers or ws_options,
    index=(peers.index(default_peer) if default_peer in peers else 0),
)

peer_db_local = cat.db_path_for(peer)
peer_host = cat.ssh_host_for(peer)
peer_cmd = cat.spectro_cmd_for(peer)

direction = st.radio(
    "Direction",
    options=["both", "pull"],
    format_func={
        "both": f"Both ways ({peer} ⇄ {workstation})",
        "pull": f"Pull only ({peer} → {workstation})",
    }.get,
    horizontal=True,
)

# --- Advanced: dry-run toggle + explicit overrides ---------------------------
with st.expander("Advanced", expanded=False):
    dry_run = st.checkbox("Dry-run (preview the merge without applying)", value=False)
    host_override = st.text_input(
        "SSH host override", value="", help=f"Registry says `{peer_host or '—'}`."
    )
    db_override = st.text_input(
        "Explicit peer DB path override",
        value="",
        help="Absolute path of the peer catalog (local file or path on the ssh host).",
    )
    cmd_override = st.text_input(
        "Peer spectro command override",
        value="",
        help=(
            "Shell prefix that runs the spectro CLI on the peer over ssh (used by "
            f"the push half). Registry says `{peer_cmd or '—'}`."
        ),
    )

host = host_override.strip() or (peer_host or "")
peer_db = Path(db_override.strip()) if db_override.strip() else peer_db_local
spectro_cmd = cmd_override.strip() or (peer_cmd or "")
push = direction == "both"

# --- Plan: local merge vs rsync-then-merge -----------------------------------
local_file = peer_db.is_file()
if local_file:
    st.caption(f"Peer DB found locally at `{peer_db}` — will merge directly.")
elif host:
    st.caption(f"Will rsync `{host}:{peer_db}` (incl. -wal/-shm), then merge.")
else:
    st.warning(
        f"Peer DB `{peer_db}` is not a local file and no ssh host is known for "
        f"**{peer}** — add `ssh_host` to its workstations.yaml entry or use the "
        "Advanced overrides."
    )
push_blocker = ""
if push and not host:
    push_blocker = f"no ssh host for **{peer}**"
elif push and not spectro_cmd:
    push_blocker = f"no `spectro_cmd` for **{peer}**"
if push_blocker:
    st.warning(
        f"Cannot push: {push_blocker}. Add it to the peer's workstations.yaml "
        "entry, use the Advanced overrides, or switch to *Pull only*."
    )
elif push:
    st.caption(
        f"Then push a snapshot to `{host}` and merge it there via `{spectro_cmd}`."
    )


def _report_changes(label: str, report) -> None:  # noqa: ANN001 - SyncReport
    verb = "Applied" if report.applied else "Would apply"
    st.success(f"{label}: {verb.lower()} {report.total} change(s).")
    summary = report.summary()
    if summary:
        st.json(summary)


def _push(status) -> None:  # noqa: ANN001 - StatusContainer
    """Snapshot the local catalog and merge it into the peer's, on the peer."""
    st.write(f"Pushing to `{host}` and merging there…")
    lines: list[str] = []
    snapshot = cat.snapshot_db(
        workstation, Path(tempfile.mkdtemp(prefix="spectro_push_")) / "db.sqlite3"
    )
    try:
        ok, msg = remote_service.merge_db_on_remote(
            host, spectro_cmd, peer, snapshot, dry_run=dry_run, on_line=lines.append
        )
    finally:
        shutil.rmtree(snapshot.parent, ignore_errors=True)
    if lines:
        log_view.box("\n".join(lines), height=200)
    if not ok:
        status.update(label="push failed", state="error")
        st.error(msg)
        st.stop()
    st.success(f"{peer}: {msg.splitlines()[0] if msg else 'merged'}")


label = "Sync both ways" if push else "Pull & merge"
if st.button(
    label + (" (dry-run)" if dry_run else ""),
    type="primary",
    disabled=not (local_file or host) or bool(push_blocker),
):
    with st.status("Syncing…", expanded=True) as status:
        source_db = peer_db
        if not local_file:
            lines: list[str] = []
            st.write(f"Pulling `{host}:{peer_db}` over rsync…")
            pulled = Path(tempfile.mkdtemp(prefix="spectro_sync_")) / "db.sqlite3"
            ok, msg = remote_service.rsync_sqlite_db(
                host, str(peer_db), pulled, on_line=lines.append
            )
            if lines:
                log_view.box("\n".join(lines), height=200)
            if not ok:
                status.update(label="rsync failed", state="error")
                st.error(msg)
                st.stop()
            source_db = pulled
        st.write("Merging…")
        try:
            report = cat.sync(workstation, source_db, dry_run=dry_run)
        except Exception as exc:  # noqa: BLE001 - surface inline
            status.update(label="merge failed", state="error")
            st.error(str(exc))
            st.stop()
        _report_changes(workstation, report)
        if push:
            _push(status)
        status.update(label="Done", state="complete")
