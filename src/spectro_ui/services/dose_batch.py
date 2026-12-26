"""Run inference + dosimetry over several staged patients, off the UI thread.

The batch is a background thread with all of its state in one plain dict, so
the Streamlit page can poll it (progress, log, per-patient results) and still
answer clicks — a Stop button that only becomes clickable once the batch ends
is not a Stop button. Cancelling terminates the live subprocess through the
shared ``proc_holder``, which unblocks the loop's current read instead of
waiting for the whole batch to drain.

No Streamlit import here on purpose: the page owns rendering, this module owns
the work, and the worker can be exercised in a test without a script run.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spectro_ui.services import compute_service, dose_store
from spectro_ui.services import patient_export_service as export

_LOG_LINES = 3000
"""Ring-buffer size for the merged batch log."""


@dataclass(frozen=True)
class BatchSettings:
    """Everything a batch needs that is not the patient list."""

    workstation: str
    dose_root: Path
    run_id: str
    default_model: str
    device: str = "auto"
    true_source: str = "auto"
    rescale: bool = False
    with_dose: bool = False
    real_data: bool = False
    prefs_root: Path | None = None
    # (patient, staged filename) -> model, for timepoints that differ from
    # ``default_model``.
    model_overrides: dict[tuple[str, str], str] = field(default_factory=dict)


def new_state(run_id: str, patients: list[str]) -> dict[str, Any]:
    """Fresh, JSON-ish batch state — the single object the page reads."""
    return {
        "run_id": run_id,
        "patients": list(patients),
        "total": len(patients),
        "done": 0,
        "running": True,
        "current": "starting",
        "cancel": threading.Event(),
        "proc_holder": {"proc": None},
        "log": deque(maxlen=_LOG_LINES),
        "results": [],
        "labels": {},
        "last_result_path": "",
    }


def log_text(state: dict[str, Any]) -> str:
    """The batch log as one string (cheap enough to call on every repaint)."""
    return "\n".join(state["log"])


def start(patients: list[str], settings: BatchSettings) -> dict[str, Any]:
    """Kick off the batch thread and return its state dict."""
    state = new_state(settings.run_id, patients)
    threading.Thread(
        target=run_batch, args=(state, patients, settings), daemon=True
    ).start()
    return state


def cancel(state: dict[str, Any]) -> None:
    """Ask the batch to stop after the current step and kill its subprocess."""
    state["cancel"].set()
    compute_service.terminate_proc_holder(state["proc_holder"])


def _record(
    state: dict[str, Any], patient: str, manifest: dict, status: str, result: str = ""
) -> None:
    state["results"].append(
        {
            "patient": patient,
            "run": state["run_id"],
            "models": ", ".join(manifest["models"]),
            "status": status,
            "result": result,
        }
    )
    state["done"] = len(state["results"])


def _manifest_for(
    patient: str, settings: BatchSettings
) -> tuple[dict, list[tuple[Path, str]]]:
    """Model assignment per staged timepoint, plus the manifest describing it."""
    staged = export.staged_inputs(settings.dose_root, patient)
    assignments = [
        (f, settings.model_overrides.get((patient, f.name), settings.default_model))
        for f in staged
    ]
    manifest = export.model_manifest(
        run_id=settings.run_id,
        patient=patient,
        workstation=settings.workstation,
        assignments=assignments,
        default_model=settings.default_model,
        device=settings.device,
        rescale_to_input=settings.rescale,
        true_source=settings.true_source,
        with_dose=settings.with_dose,
        real_data=settings.real_data,
    )
    return manifest, assignments


def _bookmark(
    state: dict[str, Any],
    settings: BatchSettings,
    patient: str,
    manifest: dict,
    json_path: Path,
) -> None:
    """Save the finished result so it shows up on the Dosimetry page by name."""
    models = manifest["models"]
    label = f"{patient} · {'+'.join(models)}" if models else patient
    error = dose_store.save(settings.prefs_root, json_path, label)
    if error:
        state["log"].append(f"[{patient}] warning: could not bookmark result: {error}")
        return
    state["labels"][patient] = label
    state["last_result_path"] = str(json_path)


def run_batch(
    state: dict[str, Any], patients: list[str], settings: BatchSettings
) -> None:
    """Worker body: stage → infer → dosimetry → bookmark, per patient."""
    cancelled = state["cancel"]
    for patient in patients:
        if cancelled.is_set():
            break
        state["current"] = f"{patient} · preparing"
        manifest, assignments = _manifest_for(patient, settings)
        export.write_model_manifest(settings.dose_root, manifest)
        out_dir = export.pred_dir(settings.dose_root, patient, settings.run_id)
        json_path = export.dosimetry_json(settings.dose_root, patient, settings.run_id)

        def on_line(line: str, p: str = patient) -> None:
            state["log"].append(f"[{p}] {line}")

        state["current"] = f"{patient} · inference"
        infer_rc = compute_service.run_inference_batch(
            settings.workstation,
            [(model, str(f)) for f, model in assignments],
            out_dir,
            settings.device,
            settings.rescale,
            on_line,
            proc_holder=state["proc_holder"],
            cancel_event=cancelled,
        )
        if infer_rc != 0:
            _record(
                state,
                patient,
                manifest,
                "cancelled" if cancelled.is_set() else "inference failed",
            )
            continue

        state["current"] = f"{patient} · dosimetry"
        dose_rc = compute_service.run_dosimetry(
            settings.workstation,
            out_dir,
            json_path,
            on_line,
            true_source=settings.true_source,
            with_dose=settings.with_dose,
            real_data=settings.real_data,
            proc_holder=state["proc_holder"],
        )
        if dose_rc != 0:
            _record(
                state,
                patient,
                manifest,
                "cancelled" if cancelled.is_set() else "dosimetry failed",
            )
            continue

        if not export.annotate_dosimetry_json(json_path, manifest):
            state["log"].append(
                f"[{patient}] warning: could not fold the model manifest into "
                f"{json_path} — it stays in models.json beside the predictions."
            )
        _bookmark(state, settings, patient, manifest, json_path)
        _record(state, patient, manifest, "done", str(json_path))

    state["running"] = False
    state["current"] = "cancelled" if cancelled.is_set() else "done"
