"""The dosimetry result picker — one control, used wherever results are chosen.

Results reach the UI three ways: a batch just wrote one, a bookmark points at
one, or a path is pasted in. The picker collapses all three into a single
select box over :mod:`spectro_ui.services.dose_store` records, with the label,
provenance and rename/forget controls attached to it — instead of the previous
list of button rows, where the same result could appear twice under two labels
and a dead path stayed listed forever.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from spectro_ui.services import dose_store
from spectro_ui.services.dose_store import DoseRecord

SELECTED_KEY = "dose_selected_result"
"""Session key holding the picked result's path — other pages preselect with it."""


def _records(
    local_root: Path | None, roots: list[Path], selected: str
) -> list[DoseRecord]:
    """Indexed results, with a pasted-in path folded in as a first-class entry."""
    records = dose_store.index(local_root, roots)
    if selected and not any(r.key == str(Path(selected).expanduser()) for r in records):
        records.insert(0, dose_store.describe(selected))
    return records


def _bookmark_controls(local_root: Path | None, record: DoseRecord) -> None:
    """Rename / save / forget for the selected result, tucked into a popover."""
    with st.popover("Label", icon=":material/bookmark:"):
        st.caption(f"`{record.path}`")
        label = st.text_input(
            "Label",
            value=record.label,
            key="dose_label_input",
            help="How this result is listed here and on the Patient dosimetry page.",
        )
        c1, c2 = st.columns(2)
        if c1.button("Save", icon=":material/bookmark_add:", width="stretch"):
            error = dose_store.save(local_root, record.path, label)
            if error:
                st.error(error)
            else:
                st.toast(f"Saved as '{label.strip() or record.label}'")
                st.rerun()
        if record.saved and c2.button(
            "Forget", icon=":material/bookmark_remove:", width="stretch"
        ):
            error = dose_store.remove(local_root, record.path)
            if error:
                st.error(error)
            else:
                st.rerun()


def _path_loader() -> None:
    """Paste a path to any dosimetry JSON, bookmarked or not."""
    with st.popover("Open path", icon=":material/folder_open:"):
        path = st.text_input(
            "Dosimetry JSON",
            value=st.session_state.get(SELECTED_KEY, ""),
            key="dose_path_input",
            placeholder="/…/patient/runs/<run id>/dosimetry.json",
        )
        if st.button("Open", icon=":material/open_in_new:", width="stretch"):
            st.session_state[SELECTED_KEY] = path.strip()
            st.rerun()


def _housekeeping(local_root: Path | None, records: list[DoseRecord]) -> None:
    """Offer to drop bookmarks whose file is gone — visible only when some are."""
    dead = [r for r in records if r.saved and not r.exists]
    if not dead:
        return
    st.warning(
        f"{len(dead)} saved result(s) point at a file that is not there: "
        + ", ".join(r.label for r in dead[:5])
        + (" …" if len(dead) > 5 else "")
        + " — an unmounted share, or a deleted run.",
        icon=":material/link_off:",
    )
    if st.button("Forget missing", icon=":material/delete_sweep:"):
        removed, error = dose_store.prune_missing(local_root)
        if error:
            st.error(error)
        else:
            st.toast(f"Forgot {removed} missing result(s)")
            st.rerun()


def pick_result(
    local_root: Path | None, discovery_roots: list[Path]
) -> DoseRecord | None:
    """Render the picker and return the selected record (None when empty)."""
    selected = str(st.session_state.get(SELECTED_KEY, ""))
    records = _records(local_root, discovery_roots, selected)
    if not records:
        st.info(
            "No dosimetry results yet — compute one on **Run → Patient "
            "dosimetry**, or open a result file by path.",
            icon=":material/radiology:",
        )
        _path_loader()
        return None

    keys = [r.key for r in records]
    index = keys.index(selected) if selected in keys else 0
    left, right = st.columns([4, 2], vertical_alignment="bottom")
    with left:
        choice = st.selectbox(
            "Result",
            options=range(len(records)),
            index=index,
            format_func=lambda i: records[i].option_label(),
            key="dose_result_select",
        )
    record = records[int(choice)]
    st.session_state[SELECTED_KEY] = record.key
    with right, st.container(horizontal=True, vertical_alignment="center"):
        _bookmark_controls(local_root, record)
        _path_loader()

    _housekeeping(local_root, records)
    if not record.exists:
        st.error(record.error or f"No file at {record.path}", icon=":material/error:")
        return None
    st.caption(f"{record.summary()} · `{record.path}`")
    return record
