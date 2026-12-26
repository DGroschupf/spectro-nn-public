"""Patient dosimetry — stage timepoints, predict them, fit the curves.

Three steps, top to bottom, each one gated on the previous:

1. **Stage** the timepoint NPZs of the chosen patients into
   ``<root>/<patient>/input`` (symlinks by default).
2. **Run** inference + the dosimetry CLI over every staged patient, in one
   background batch that stays cancellable.
3. **Watch** it, and open the finished results on the Dosimetry page.

Computing a dosimetry happens *here only*; the Dosimetry page reads results.
Both sides speak through :mod:`spectro_ui.services.dose_store`, so a finished
patient is listed there under the same label without a manual save.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_ui.components import log_view, run_controls
from spectro_ui.config import data_inference_dir, local_outputs_dir
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import dose_batch, dose_store
from spectro_ui.services import patient_export_service as export

workstation = run_controls.page_header(
    "Patient dosimetry",
    ":material/personal_injury:",
    "Timepoints come from the catalog's patient/timepoint provenance.",
)

models = cat.models_df(workstation)
# No hard stop when the catalog is empty: staging (step 1) is useful on its
# own, and the guard belongs on the step that actually needs a model.
model_ids = models["id"].tolist() if not models.empty else []
npz = cat.npz_df(workstation)

dose_root = Path(
    st.text_input(
        "Staging root",
        value=str(data_inference_dir()),
        key="dose_root",
        icon=":material/folder:",
        help="One <root>/<patient>/input folder is created per patient; results "
        "land in <root>/<patient>/runs/<run id>/.",
    )
    or data_inference_dir()
)
if not export.writable(dose_root):
    st.warning(
        f"`{dose_root}` is not writable from this machine — mount it, or point "
        "the field at a local directory.",
        icon=":material/lock:",
    )


# ---------------------------------------------------------------------------
# 1 · Stage
# ---------------------------------------------------------------------------


def _plan_table(plans: list[export.PatientPlan]) -> None:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "patient": p.patient,
                    "timepoints": len(p.items),
                    "files": ", ".join(i.hours_tag for i in p.items),
                    "ready": p.usable,
                    "notes": "; ".join(p.warnings),
                }
                for p in plans
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "ready": st.column_config.CheckboxColumn("ready", width="small"),
            "timepoints": st.column_config.NumberColumn(width="small"),
        },
    )


def _catalog_rows(filter_text: str) -> pd.DataFrame:
    """Catalog NPZ rows narrowed by a free-text filter over every column."""
    if not filter_text:
        return npz
    needle = filter_text.lower()
    if npz.empty:
        return npz
    mask = npz.apply(
        lambda row: needle in " ".join(str(v) for v in row.to_numpy()).lower(), axis=1
    )
    return npz[mask]


def _manual_timepoints(records: list[dict]) -> tuple[dict[str, float], list[str]]:
    """Editable alias → hours table. Returns (resolved hours, unresolved aliases).

    Timepoints are the one thing staging cannot guess: the dosimetry CLI reads
    the delay off the filename, so every selected row needs one — prefilled
    from provenance (or the alias suffix) where derivable, typed in otherwise.
    """
    aliases = tuple(str(r["alias"]) for r in records)
    edited = st.data_editor(
        pd.DataFrame(
            [
                {"alias": str(r["alias"]), "timepoint": export.suggest_timepoint(r)}
                for r in records
            ]
        ),
        hide_index=True,
        width="stretch",
        disabled=["alias"],
        column_config={
            "timepoint": st.column_config.TextColumn(
                "timepoint",
                help="Hours post injection — 24, t24 and 48.5h all work. Ends "
                "up in the staged filename.",
            )
        },
        # Editor state is keyed by row position, so a changed selection needs a
        # fresh widget — otherwise edits from the previous selection land on
        # the new rows.
        key=f"dose_manual_tp_{hash(aliases)}",
    )
    hours: dict[str, float] = {}
    unresolved: list[str] = []
    for row in edited.to_dict("records"):
        parsed = export.parse_hours(row["timepoint"])
        if parsed is None:
            unresolved.append(str(row["alias"]))
        else:
            hours[str(row["alias"])] = parsed
    return hours, unresolved


def _stage(plan: export.PatientPlan, link: bool) -> None:
    try:
        staged = export.stage(plan, dose_root, link=link)
    except export.ExportError as exc:
        st.error(f"{plan.patient}: {exc}")
        return
    st.success(
        f"{plan.patient}: staged {len(staged)} timepoint(s) → "
        f"`{export.input_dir(dose_root, plan.patient)}`",
        icon=":material/drive_file_move:",
    )


def _manual_staging(use_links: bool) -> None:
    """Stage hand-picked catalog rows as one patient's timepoint series."""
    st.caption(
        "For datasets without patient/timepoint provenance, or to override the "
        "automatic match above."
    )
    patient = st.text_input(
        "Patient key",
        key="dose_manual_patient",
        help="Staging folder name — an existing patient key or a new one.",
    )
    rows = _catalog_rows(
        st.text_input(
            "Filter",
            key="dose_manual_filter",
            icon=":material/filter_alt:",
            placeholder="Search alias, patient, timepoint, workstation…",
        )
    )
    if rows.empty:
        st.caption(
            "No NPZ datasets in the catalog yet."
            if npz.empty
            else "No datasets match that filter."
        )
        return

    event = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="multi-row",
        key="dose_manual_select",
    )
    selected = list(event.selection.rows) if event is not None else []
    records = rows.iloc[selected].to_dict("records") if selected else []
    if not records:
        st.caption("Select the rows that make up this patient's timepoint series.")
        return

    hours, unresolved = _manual_timepoints(records)
    if unresolved:
        st.warning(
            "Fill in a timepoint for: " + ", ".join(unresolved), icon=":material/edit:"
        )
    if len(set(hours.values())) < len(hours):
        st.warning(
            "Two rows share a timepoint — they stage to the same filename, so "
            "only one survives.",
            icon=":material/content_copy:",
        )
    if st.button(
        "Stage selected as timepoints",
        icon=":material/drive_file_move:",
        key="dose_manual_add",
        disabled=not (patient and not unresolved),
    ):
        plan = export.manual_plan(workstation, patient, records, hours_by_alias=hours)
        if not plan.items:
            st.error(
                "None of the selected datasets have a resolvable timepoint "
                "(needs hours_post_injection or a tNN label)."
            )
        else:
            _stage(plan, use_links)
            if plan.warnings:
                st.caption("; ".join(plan.warnings))


def _provenance_picker() -> tuple[list[str], list[export.PatientPlan]]:
    """Patient + timepoint pickers driven by catalog provenance."""
    all_patients = export.patients(workstation)
    if not all_patients:
        st.caption(
            "No patient/timepoint provenance in the catalog yet — register with "
            "`spectro db register-npz`, or stage datasets by hand below."
        )
        return [], []

    sc1, sc2 = st.columns(2)
    selected = sc1.multiselect("Patients", options=all_patients, key="dose_patients")
    options = export.available_timepoints(workstation, selected or []) or list(
        export.DEFAULT_TIMEPOINTS
    )
    timepoints = sc2.multiselect(
        "Timepoints",
        options=options,
        default=[t for t in export.DEFAULT_TIMEPOINTS if t in options],
        key="dose_timepoints",
    )
    plans = (
        export.plan(workstation, selected, timepoints)
        if selected and timepoints
        else []
    )
    if plans:
        _plan_table(plans)
    return selected, plans


def _stage_section() -> list[str]:
    """Step 1. Returns the patient keys picked from provenance."""
    with st.container(border=True):
        st.markdown("### 1 · Stage timepoints")
        selected, plans = _provenance_picker()

        with st.container(horizontal=True, vertical_alignment="center"):
            export_clicked = st.button(
                "Export timepoints",
                disabled=not plans,
                key="dose_export",
                type="primary" if plans else "secondary",
                icon=":material/drive_file_move:",
            )
            use_links = st.checkbox(
                "Stage as symlinks",
                value=True,
                help="Off copies the archives instead — slower and duplicates GBs.",
                key="dose_symlink",
            )
        if export_clicked:
            for plan in plans:
                _stage(plan, use_links)

        with st.expander(
            "Stage individual datasets from the catalog",
            icon=":material/search:",
            expanded=not selected,
        ):
            _manual_staging(use_links)
    return selected


# ---------------------------------------------------------------------------
# 2 · Run
# ---------------------------------------------------------------------------


def _staged_patients() -> list[str]:
    """Patients under the root with enough staged timepoints for a curve fit."""
    if not dose_root.is_dir():
        return []
    return [
        p.name
        for p in sorted(dose_root.iterdir())
        if p.is_dir()
        and len(export.staged_inputs(dose_root, p.name)) >= export.MIN_TIMEPOINTS
    ]


def _model_overrides(patients: list[str], default_model: str) -> dict:
    """Per-timepoint model assignment, defaulting to *default_model*."""
    rows = [
        {"patient": patient, "file": f.name, "model": default_model}
        for patient in patients
        for f in export.staged_inputs(dose_root, patient)
    ]
    if not rows:
        return {}
    with st.expander("Per-timepoint model overrides", icon=":material/tune:"):
        st.caption(
            "Edit a row to run that timepoint through a different model — e.g. "
            "comparing checkpoints per acquisition."
        )
        edited = st.data_editor(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            disabled=["patient", "file"],
            column_config={
                "model": st.column_config.SelectboxColumn(
                    "model", options=model_ids, required=True
                )
            },
            key="dose_model_overrides",
        )
    return {(r["patient"], r["file"]): r["model"] for r in edited.to_dict("records")}


def _run_options() -> dict:
    """Device / rescale / dose / ground-truth knobs for the batch."""
    with st.container(horizontal=True):
        rescale = st.checkbox(
            "Rescale to input counts",
            value=False,
            key="dose_rescale",
            help="Same knob as the Inference page.",
        )
        with_dose = st.checkbox(
            "Also compute absorbed dose (Gy)", value=False, key="dose_gy"
        )
        real_data = st.checkbox(
            "Real patient data (no lesion map)",
            value=False,
            key="dose_real_data",
            help="NPZ has no 'lesion_map'/'lesion_maps' — falls back to kidneys "
            "from TotalSegmentator labels 2/3 in 'segmentation'. Lesion and "
            "lesion-bearing marrow ROIs are skipped; whole-body "
            "red_bone_marrow still runs if segmentation has marrow bones.",
        )
    dc1, dc2 = st.columns(2)
    device = dc1.selectbox("Device", options=run_controls.DEVICES, key="dose_device")
    # Real patient data has no ground-truth array at all — pinning
    # 'smi_map'/'true_act_conc' there hard-fails with "no such key".
    options = ["auto"] if real_data else ["auto", "smi_map", "true_act_conc"]
    true_source = dc2.selectbox(
        "Ground truth source",
        options=options,
        # Keyed on real_data: the option list shrinks, and a fixed key would
        # crash Streamlit when the stored value is not in the new list.
        key=f"dose_true_source_{real_data}",
        help="Real patient data has no ground truth — 'auto' reports input vs "
        "prediction only."
        if real_data
        else "'auto' prefers true_act_conc over smi_map when both are present.",
    )
    return {
        "rescale": bool(rescale),
        "with_dose": bool(with_dose),
        "real_data": bool(real_data),
        "device": device,
        "true_source": true_source,
    }


def _run_section(picked: list[str]) -> None:
    """Step 2 — pick staged patients, set the knobs, launch the batch."""
    staged = _staged_patients()
    running = bool(
        (state := st.session_state.get("dose_batch")) and state.get("running")
    )
    with st.container(border=True):
        st.markdown("### 2 · Run inference + dosimetry")
        if not model_ids:
            st.info(
                "No models in the catalog yet — train one, or register an "
                "existing run directory on the **Import** page.",
                icon=":material/inventory_2:",
            )
            return
        if not staged:
            st.caption(
                "Export or stage timepoints first — each patient needs at least "
                f"{export.MIN_TIMEPOINTS} staged timepoints for the curve fit."
            )
            return
        # The staging root keeps every patient ever exported, so default the run
        # to the ones picked in step 1 and let the widget widen it back.
        default = [p for p in staged if p in picked] if picked else staged
        # No key: the widget id follows `default`, so a changed selection (or a
        # fresh export) reseeds it while manual edits survive the reruns.
        ready = st.multiselect(
            "Patients to run",
            options=staged,
            default=default,
            help="Patients with a staged timepoint series under the root above.",
        )
        missing = [p for p in picked if p not in staged]
        if missing:
            st.caption(
                f"Not staged yet (or below {export.MIN_TIMEPOINTS} timepoints): "
                + ", ".join(missing)
            )
        default_model = st.selectbox(
            "Default model",
            options=model_ids,
            key="dose_model",
            help="Used for every staged timepoint unless overridden below.",
        )
        overrides = _model_overrides(ready, default_model) if ready else {}
        options = _run_options()

        if st.button(
            "Run dosimetry",
            type="primary",
            icon=":material/personal_injury:",
            disabled=not ready or running,
            key="dose_go",
        ):
            # One run id for the whole batch: every patient touched by this
            # click lands in a folder of its own, so a re-run with another model
            # sits beside the earlier result instead of overwriting it.
            settings = dose_batch.BatchSettings(
                workstation=workstation,
                dose_root=dose_root,
                run_id=export.new_run_id(),
                default_model=default_model,
                model_overrides=overrides,
                prefs_root=local_outputs_dir(),
                **options,
            )
            st.session_state["dose_batch"] = dose_batch.start(ready, settings)
            st.rerun()


# ---------------------------------------------------------------------------
# 3 · Progress
# ---------------------------------------------------------------------------

_STATUS_ICON = {
    "done": ":material/check_circle:",
    "inference failed": ":material/error:",
    "dosimetry failed": ":material/error:",
    "cancelled": ":material/cancel:",
}


def _results_table(state: dict) -> None:
    """Per-patient outcome, with a rename + open control for each result."""
    st.dataframe(
        pd.DataFrame(state["results"]),
        hide_index=True,
        width="stretch",
        column_config={"result": st.column_config.TextColumn("result", width="medium")},
    )
    done = [r for r in state["results"] if r["status"] == "done"]
    if not done:
        return
    st.caption(
        "Finished results are already listed on the **Dosimetry** page — rename "
        "one here if the proposed label is not what you want."
    )
    for r in done:
        patient = r["patient"]
        current = state["labels"].get(patient, patient)
        cols = st.columns([4, 1])
        new_label = (
            cols[0]
            .text_input(
                f"Label — {patient}",
                value=current,
                key=f"dose_label_{state['run_id']}_{patient}",
            )
            .strip()
        )
        if new_label and new_label != current:
            error = dose_store.save(local_outputs_dir(), r["result"], new_label)
            if error:
                st.error(f"Could not rename: {error}")
            else:
                state["labels"][patient] = new_label
        if cols[1].button(
            "Open",
            key=f"dose_open_{state['run_id']}_{patient}",
            icon=":material/open_in_new:",
            width="stretch",
        ):
            st.session_state["dose_selected_result"] = r["result"]
            st.switch_page("pages/dosimetry.py")


def _status_badges(state: dict) -> None:
    """One badge per outcome so a 12-patient batch reads at a glance."""
    statuses = sorted({r["status"] for r in state["results"]})
    for status in statuses:
        count = sum(1 for r in state["results"] if r["status"] == status)
        st.badge(
            f"{count} {status}",
            icon=_STATUS_ICON.get(status, ":material/info:"),
            color="green" if status == "done" else "red",
        )


def _batch_controls(state: dict, running: bool) -> None:
    """Stop while it runs, Clear once it does not, plus the outcome badges."""
    with st.container(horizontal=True, vertical_alignment="center"):
        if running:
            if st.button("Stop", icon=":material/stop:", key="dose_stop"):
                dose_batch.cancel(state)
                st.toast("Stopping after the current step…", icon=":material/stop:")
        elif st.button("Clear", icon=":material/close:", key="dose_clear"):
            st.session_state.pop("dose_batch", None)
            st.rerun()
        if state["results"]:
            _status_badges(state)


def _progress_body(state: dict) -> None:
    """One repaint of the batch panel: progress, controls, log, results."""
    running = bool(state.get("running"))
    with st.container(border=True):
        st.markdown(f"### 3 · Batch `{state['run_id']}`")
        total = max(int(state["total"]), 1)
        st.progress(
            min(1.0, int(state["done"]) / total),
            text=f"{state['done']} / {state['total']} patients · {state['current']}",
        )
        _batch_controls(state, running)
        log_view.panel(
            dose_batch.log_text(state),
            key=f"dose_batch_log_{state['run_id']}",
            live=running,
        )
        if state["results"]:
            _results_table(state)


def _progress_section() -> None:
    """Step 3 — the batch panel, repainting itself while the batch runs.

    One fragment for the whole block (progress bar, log and results together):
    the log panel must not carry its own timer here, or the counters above it
    would freeze while the log ticked on.
    """
    state = st.session_state.get("dose_batch")
    if state is None:
        return
    log_key = f"dose_batch_log_{state['run_id']}"
    if state.get("running") and log_view.follows(log_key):
        st.fragment(run_every=1.0)(lambda: _progress_body(state))()
    else:
        _progress_body(state)


picked_patients = _stage_section()
_run_section(picked_patients)
_progress_section()
