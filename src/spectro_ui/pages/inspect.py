"""Inspect: 3D slice viewer with single / A-vs-B / patient sweep modes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import streamlit as st

from spectro_ui.components import (
    run_selector,
    volume_viewer,
)
from spectro_ui.config import init_session_defaults, local_outputs_dir
from spectro_ui.services import (
    download_service as dl,
)
from spectro_ui.services import (
    runs_service,
    volume_service,
)

init_session_defaults()

st.title(":material/view_in_ar: Inspect")

local_root = local_outputs_dir()
remote_base = st.session_state.get("remote_outputs_base", "")
remote_host = st.session_state["remote_db_host"]

mode = st.segmented_control(
    "Mode",
    options=["Single run", "A vs B", "Custom folder"],
    default="Single run",
    required=True,
)


def _resolve_run(row: object) -> tuple[Path | None, str | None]:
    """(local_dir, remote_dir) for a run row; remote probed via ssh (cached)."""
    cands = dl.remote_candidates(row, remote_base)
    local_dir = dl.resolve_local(local_root, row, remote_base)
    remote_dir = dl.resolve_remote(remote_host, cands) if cands else None
    return local_dir, remote_dir


def _ensure_patient_npz(
    entry: dl.PatientEntry,
    remote_dir: str | None,
    target_dir: Path,
    *,
    key: str,
) -> Path | None:
    """Local npz path for a patient, offering an inline download if remote-only.

    Returns None (after rendering a download button) when the file still
    needs fetching — the caller should ``st.stop`` until the user clicks and
    the page reruns with the file now local.
    """
    if entry.is_local:
        return entry.local_path
    st.caption(f"**{entry.key}** (`{entry.filename}`) is not downloaded yet.")
    if remote_dir is None:
        st.caption("Run not found on the remote — cannot fetch.")
        return None
    if st.button(
        f"Download {entry.key} & show",
        key=key,
        icon=":material/download:",
        type="primary",
    ):
        with st.spinner(f"Downloading {entry.filename}…"):
            _ok, _total, errs = dl.download_inferences(
                remote_host, remote_dir, target_dir, [entry.filename]
            )
            dl.download_norm_stats(remote_host, remote_dir, target_dir)
        if errs:
            st.error(f"Download failed: {errs[0]}")
        else:
            st.rerun()
    return None


def _vols_from_npz(
    npz_path: Path,
) -> tuple[dict[str, np.ndarray], list[str], str, str, str]:
    payload = volume_service.load_npz(npz_path)
    keys = list(payload.keys())
    input_default = next(
        (k for k in keys if "input" in k.lower() or "recon" in k.lower()), keys[0]
    )
    target_default = next(
        (k for k in keys if k == "smi_map"),
        next(
            (k for k in keys if "target" in k.lower() or "true" in k.lower()),
            keys[0],
        ),
    )
    pred_default = (
        "inference"
        if "inference" in keys
        else next((k for k in keys if "prediction" in k.lower()), keys[0])
    )
    return payload, keys, input_default, target_default, pred_default


def _local_mark(group: list[dl.PatientEntry]) -> str:
    """✓ all files local, ◐ some, ☁ none."""
    n_local = sum(e.is_local for e in group)
    return "✓" if n_local == len(group) else ("◐" if n_local else "☁")


def _pick_timepoint(group: list[dl.PatientEntry]) -> dl.PatientEntry:
    """The patient's file to show; a picker appears when there are several.

    The picked timepoint carries over to the next patient when that patient
    has it too, so stepping through patients stays at e.g. 24 h.
    """
    if len(group) == 1:
        return group[0]
    by_key = {e.key: e for e in group}
    tps = [e.timepoint for e in group]
    # Duplicate or missing timepoints (custom folder) → fall back to the key.
    by_tp = None not in tps and len(set(tps)) == len(tps)

    def _fmt(k: str) -> str:
        e = by_key[k]
        name = f"{dl.timepoint_hours(e.timepoint)} h" if by_tp else k
        return f"{'✓' if e.is_local else '☁'} {name}"

    if st.session_state.get("insp_timepoint") not in by_key:
        last = st.session_state.get("insp_timepoint_label")
        st.session_state["insp_timepoint"] = next(
            (e.key for e in group if last and e.timepoint == last), group[0].key
        )
    picked = st.segmented_control(
        "Timepoint",
        options=list(by_key),
        format_func=_fmt,
        required=True,
        key="insp_timepoint",
    )
    entry = by_key[picked or group[0].key]
    st.session_state["insp_timepoint_label"] = entry.timepoint
    return entry


# ---------------------------------------------------------------------------
# Run + patient selection (local + remote, with on-demand download)
# ---------------------------------------------------------------------------
npz_b: Path | None = None
remote_dir_b: str | None = None
target_b: Path | None = None
entries_b: list[dl.PatientEntry] = []

if mode == "Custom folder":
    folder = st.text_input("Folder", value=str(local_root))
    folder_path = Path(folder).expanduser()
    if not folder_path.exists():
        st.warning("Folder does not exist.")
        st.stop()
    with st.spinner("Scanning NPZ files…"):
        _npzs = sorted(p for p in folder_path.rglob("*.npz") if p.is_file())
        # Keyed by relative path: a custom folder may hold several runs, so
        # patient + timepoint alone need not be unique.
        entries_a = sorted(
            (
                replace(
                    dl.PatientEntry.for_file(p, local_path=p),
                    key=p.relative_to(folder_path).with_suffix("").as_posix(),
                )
                for p in _npzs
            ),
            key=dl.entry_order,
        )
    remote_dir_a: str | None = None
    target_a = folder_path
else:
    all_runs = runs_service.runs_overview()
    if all_runs.empty:
        st.info("No runs.")
        st.stop()
    all_runs = run_selector.enrich_runs(all_runs)
    runs = run_selector.apply_filters(all_runs, local_root, key_prefix="inspect")

    # Models selected on the Catalog page pre-fill Run A (and Run B).
    sent = st.session_state.get("browse_selected_model_ids") or []
    sent_labels = runs[runs["run_id"].isin(sent)]["label"].tolist()
    labels = runs["label"].tolist()
    if sent_labels and "insp_a" not in st.session_state:
        st.session_state["insp_a"] = sent_labels[0]
        if len(sent_labels) > 1:
            st.session_state["insp_b"] = sent_labels[1]

    cols = st.columns(2 if mode == "A vs B" else 1)
    label_a = cols[0].selectbox("Run A", options=labels, key="insp_a")
    row_a = runs[runs["label"] == label_a].iloc[0]
    with st.spinner("Locating run A…"):
        local_dir_a, remote_dir_a = _resolve_run(row_a)
    if local_dir_a is None and remote_dir_a is None:
        st.error("Run A not found locally or on the remote.")
        st.stop()
    target_a = local_dir_a or dl.local_for(remote_dir_a, local_root, remote_base)
    entries_a = dl.patient_index(remote_host, local_dir_a, remote_dir_a)

    if mode == "A vs B":
        label_b = cols[1].selectbox(
            "Run B", options=runs["label"].tolist(), key="insp_b"
        )
        row_b = runs[runs["label"] == label_b].iloc[0]
        with st.spinner("Locating run B…"):
            local_dir_b, remote_dir_b = _resolve_run(row_b)
        if local_dir_b is None and remote_dir_b is None:
            st.error("Run B not found locally or on the remote.")
            st.stop()
        target_b = local_dir_b or dl.local_for(remote_dir_b, local_root, remote_base)
        entries_b = dl.patient_index(remote_host, local_dir_b, remote_dir_b)

if not entries_a:
    st.info("No inferences found for run A (local or remote).")
    st.stop()


groups_a: dict[str, list[dl.PatientEntry]] = {}
for _e in entries_a:
    groups_a.setdefault(_e.patient_id, []).append(_e)
patient_choice = st.selectbox(
    "Patient",
    options=list(groups_a),
    format_func=lambda p: (
        f"{_local_mark(groups_a[p])} {p}"
        + (f"  ({len(groups_a[p])} timepoints)" if len(groups_a[p]) > 1 else "")
    ),
    key="insp_patient",
)
entry_a = _pick_timepoint(groups_a[patient_choice])

if mode == "A vs B":
    entry_b = {e.key: e for e in entries_b}.get(entry_a.key)
    if entry_b is None:
        st.warning(f"{entry_a.key} not available in run B.")
        st.stop()
    # One prompt that fetches whichever side(s) are missing, so A and B
    # arrive together instead of via two sequential clicks.
    need = [
        ("A", entry_a, remote_dir_a, target_a),
        ("B", entry_b, remote_dir_b, target_b),
    ]
    need = [(tag, e, rd, tgt) for tag, e, rd, tgt in need if not e.is_local]
    if need:
        st.info(
            "Not downloaded yet: "
            + ", ".join(f"{tag} (`{e.filename}`)" for tag, e, _r, _t in need)
        )
        if any(rd is None for _t, _e, rd, _tg in need):
            st.caption("A run is not on the remote — cannot fetch.")
            st.stop()
        if st.button(
            f"Download {len(need)} & show",
            key=f"dl_ab_{entry_a.key}",
            icon=":material/download:",
            type="primary",
        ):
            errs_all: list[str] = []
            with st.spinner("Downloading…"):
                for _, e, rd, tgt in need:
                    _ok, _total, errs = dl.download_inferences(
                        remote_host, rd, tgt, [e.filename]
                    )
                    dl.download_norm_stats(remote_host, rd, tgt)
                    errs_all += errs
            if errs_all:
                st.error(f"Download failed: {errs_all[0]}")
            else:
                st.rerun()
        st.stop()
    npz_a = entry_a.local_path
    npz_b = entry_b.local_path
else:
    npz_a = _ensure_patient_npz(
        entry_a, remote_dir_a, target_a, key=f"dl_a_{entry_a.key}"
    )
    if npz_a is None:
        st.stop()

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
with st.spinner("Loading volumes…"):
    payload_a, keys_a, in_def, tgt_def, pred_def = _vols_from_npz(npz_a)
st.caption(f"A keys: {', '.join(keys_a)}")

c1, c2, c3 = st.columns(3)
input_key = c1.selectbox("Input key", options=keys_a, index=keys_a.index(in_def))
target_key = c2.selectbox("Target key", options=keys_a, index=keys_a.index(tgt_def))
pred_key = c3.selectbox("Prediction key", options=keys_a, index=keys_a.index(pred_def))

input_arr = volume_service.to_3d(payload_a[input_key])
target_arr = volume_service.to_3d(payload_a[target_key])
pred_a = volume_service.to_3d(payload_a[pred_key])

if any(v is None for v in (input_arr, target_arr, pred_a)):
    st.error("Selected keys are not 3D after squeeze.")
    st.stop()

denorm = bool(payload_a.get("inference_denormalized", np.array(False)))
scale_arr = payload_a.get("inference_target_scale")
scale = float(scale_arr) if scale_arr is not None else None
st.caption(
    f"A: denormalized={denorm}"
    + (f"  (target scale = {scale:.4g})" if scale is not None else "")
)

if npz_b is not None:
    payload_b = volume_service.load_npz(npz_b)
    if pred_key not in payload_b:
        st.error(f"Prediction key '{pred_key}' missing in run B NPZ.")
        st.stop()
    pred_b = volume_service.to_3d(payload_b[pred_key])
    if pred_b is None:
        st.error("Run B prediction not 3D after squeeze.")
        st.stop()

    main_vols = {
        "Input": input_arr,
        "Target": target_arr,
        "Pred A": pred_a,
        "Pred B": pred_b,
    }
    diff_pairs = {
        "A − B": (pred_a, pred_b),
        "Target − A": (target_arr, pred_a),
        "Target − B": (target_arr, pred_b),
    }
    viz_key = f"viz_AvB_{npz_a.name}"
else:
    main_vols = {"Input": input_arr, "Target": target_arr, "Prediction": pred_a}
    diff_pairs = {
        "Target − Prediction": (target_arr, pred_a),
        "Input − Prediction": (input_arr, pred_a),
        "Input − Target": (input_arr, target_arr),
    }
    viz_key = f"viz_{npz_a.name}"

body_mask = (
    volume_service.to_3d(payload_a["segmentation_body"])
    if "segmentation_body" in payload_a
    else None
)
volume_viewer.render(main_vols, diff_pairs, key=viz_key, body_mask=body_mask)
