r"""Stage per-patient timepoint NPZs for batch inference + dosimetry.

The dosimetry CLI wants one folder per patient holding one ``.npz`` per
timepoint, with the hours post injection encoded **in the filename** (regex
``(\d+(?:\.\d+)?)h``) — it never reads them from an array. The catalog, since
the provenance columns landed, knows which registered dataset belongs to which
patient and timepoint, so this module turns a patient selection into that
folder layout:

.. code-block:: text

    <root>/patient007/input/patient007_24h.npz
    <root>/patient007/input/patient007_48h.npz
    <root>/patient007/runs/2026-08-18T14-32-07/pred/            # `spectro infer`
    <root>/patient007/runs/2026-08-18T14-32-07/pred/models.json # model per file
    <root>/patient007/runs/2026-08-18T14-32-07/dosimetry.json

Inputs are staged once per patient; every "run dosimetry" click gets its own
timestamped run folder, so re-running with another model never overwrites an
earlier result and the model used for each timepoint stays recorded next to it.

Staging is by symlink where the filesystem allows it and by copy otherwise, so
the multi-GB archives are not duplicated on the shared mount.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from spectro_ui.services import catalog_service as cat

# Post-injection delays a Lu-177 dosimetry series is acquired at. Offered as
# the default selection; the catalog may hold others.
DEFAULT_TIMEPOINTS: tuple[str, ...] = ("t24", "t48", "t72", "t168")

# The time–activity curve is a two-parameter mono-exponential fit, so the CLI
# rejects a series with fewer than three points (two fit it exactly).
MIN_TIMEPOINTS = 3

_LABEL_HOURS_RE = re.compile(r"^t(\d+(?:\.\d+)?)$")
# Free-text timepoint entry: "24", "t24", "48.5h" all mean the same delay.
_TEXT_HOURS_RE = re.compile(r"^t?(\d+(?:\.\d+)?)\s*h?$", re.IGNORECASE)
# Trailing "…-t168" / "…_t24" in an alias — anchored at the end so the digits
# inside a pseudonym ("patient007") are never read as a delay.
_ALIAS_HOURS_RE = re.compile(r"[_\-.]t(\d+(?:\.\d+)?)$", re.IGNORECASE)

# The dosimetry CLI parses the delay out of the prediction filename with this
# shape, so a staged name always carries it (``patient007_24h.npz``).
_NAME_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)h", re.IGNORECASE)

INPUT_SUBDIR = "input"
RUNS_SUBDIR = "runs"
PRED_SUBDIR = "pred"
DOSIMETRY_JSON = "dosimetry.json"
MODELS_JSON = "models.json"
# Second precision, no colons — the same string has to work as a folder name on
# every filesystem the staging root might live on.
RUN_ID_FORMAT = "%Y-%m-%dT%H-%M-%S"


class ExportError(RuntimeError):
    """Raised when a patient's timepoint series cannot be staged."""


@dataclass(frozen=True)
class ExportItem:
    """One timepoint of one patient, resolved to a source file and a target."""

    timepoint_label: str
    hours: float
    alias: str
    source: Path
    target_name: str

    @property
    def hours_tag(self) -> str:
        """Filename tag the dosimetry CLI parses (``"24h"``, ``"48.5h"``)."""
        return _format_hours(self.hours)


@dataclass
class PatientPlan:
    """What staging *would* do for one patient — inspect before writing."""

    patient: str
    items: list[ExportItem] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """Whether the series holds enough timepoints for a curve fit."""
        return len(self.items) >= MIN_TIMEPOINTS

    @property
    def warnings(self) -> list[str]:
        """Human-readable problems that do not block staging."""
        out: list[str] = []
        if self.missing:
            out.append(f"no dataset for {', '.join(sorted(self.missing))}")
        for label, aliases in sorted(self.ambiguous.items()):
            out.append(
                f"{label} has {len(aliases)} candidates "
                f"({', '.join(aliases)}) — newest registration used"
            )
        if self.skipped:
            out.append(
                f"skipped {len(self.skipped)} dataset(s) with no resolvable "
                f"timepoint ({', '.join(self.skipped)})"
            )
        if not self.usable:
            out.append(
                f"only {len(self.items)} timepoint(s); dosimetry needs {MIN_TIMEPOINTS}"
            )
        return out


def _format_hours(hours: float) -> str:
    """Render *hours* the way the dosimetry filename regex expects."""
    return f"{int(hours)}h" if float(hours).is_integer() else f"{hours}h"


def _recency_key(record: dict) -> tuple[str, str]:
    """Sort key picking the newest registration, ties broken by alias.

    Catalog timestamps are ISO-8601 at *second* precision, so two datasets
    registered in the same second compare equal; without the alias tiebreak the
    winner would depend on SQLite's row order and the same selection could
    stage a different archive on the next run.
    """
    return (str(record.get("registered_datetime") or ""), str(record["alias"]))


def _hours_for(record: dict) -> float | None:
    """Post-injection delay of a catalog row, from the column or the label.

    ``record`` may come straight from ``spectro_db`` (SQL NULL -> ``None``) or
    from a pandas-derived dict (missing numeric -> ``NaN``), so both null forms
    are treated as "no column value" before falling back to the label.
    """
    hours = record.get("hours_post_injection")
    if hours is not None and not (isinstance(hours, float) and math.isnan(hours)):
        return float(hours)
    match = _LABEL_HOURS_RE.match(str(record.get("timepoint_label") or ""))
    return float(match.group(1)) if match else None


def parse_hours(text: str) -> float | None:
    """Parse a hand-typed timepoint into hours, or ``None`` if it is not one.

    Accepts the shapes a user actually types for a delay — ``"24"``, ``"t24"``,
    ``"48.5h"`` — so the manual picker does not force one spelling.
    """
    match = _TEXT_HOURS_RE.match(str(text or "").strip())
    return float(match.group(1)) if match else None


def suggest_timepoint(record: dict) -> str:
    """Best guess at a catalog row's timepoint, as text to prefill an editor.

    Falls back to a trailing ``t<hours>`` in the alias when the provenance
    columns are empty — that suffix is how the export aliases encode the
    acquisition — and returns ``""`` when nothing is derivable, leaving the
    field for the user to fill in.
    """
    hours = _hours_for(record)
    if hours is None:
        match = _ALIAS_HOURS_RE.search(str(record.get("alias") or ""))
        hours = float(match.group(1)) if match else None
    return "" if hours is None else f"t{_format_hours(hours)[:-1]}"


def patients(workstation: str) -> list[str]:
    """Patient keys that have at least one registered dataset."""
    return cat.open_catalog(workstation).list_npz_patients()


def available_timepoints(workstation: str, patient_keys: list[str]) -> list[str]:
    """Timepoint labels present for *patient_keys*, ordered by hours."""
    catalog = cat.open_catalog(workstation)
    labels: dict[str, float] = {}
    for patient in patient_keys:
        for record in catalog.list_npz(patient_key=patient):
            label = record.get("timepoint_label")
            hours = _hours_for(record)
            if label and hours is not None:
                labels[str(label)] = hours
    return [label for label, _ in sorted(labels.items(), key=lambda kv: kv[1])]


def plan(
    workstation: str,
    patient_keys: list[str],
    timepoint_labels: list[str],
) -> list[PatientPlan]:
    """Resolve the selection into a per-patient staging plan.

    Nothing is written. Every patient asked for is returned — including ones
    with an incomplete series, whose gaps are reported in
    :attr:`PatientPlan.warnings` — so the UI can show the whole picture instead
    of silently dropping a patient.

    Args:
        workstation: Catalog / path-resolution workstation.
        patient_keys: Patient pseudonym bases to stage.
        timepoint_labels: Labels to include, e.g. ``["t24", "t72"]``.

    Returns:
        One plan per requested patient, in the order given.
    """
    catalog = cat.open_catalog(workstation)
    plans: list[PatientPlan] = []
    for patient in patient_keys:
        records = catalog.list_npz(
            patient_key=patient, timepoint_labels=timepoint_labels
        )
        by_label: dict[str, list[dict]] = {}
        for record in records:
            by_label.setdefault(str(record["timepoint_label"]), []).append(record)

        patient_plan = PatientPlan(patient=patient)
        for label in timepoint_labels:
            candidates = by_label.get(label, [])
            if not candidates:
                patient_plan.missing.append(label)
                continue
            candidates.sort(key=_recency_key, reverse=True)
            if len(candidates) > 1:
                patient_plan.ambiguous[label] = [str(c["alias"]) for c in candidates]
            chosen = candidates[0]
            hours = _hours_for(chosen)
            if hours is None:
                patient_plan.missing.append(label)
                continue
            source = cat.resolve_abs(
                workstation, chosen["workstation"], chosen["path_relative"]
            )
            patient_plan.items.append(
                ExportItem(
                    timepoint_label=label,
                    hours=hours,
                    alias=str(chosen["alias"]),
                    source=source,
                    target_name=f"{patient}_{_format_hours(hours)}.npz",
                )
            )
        patient_plan.items.sort(key=lambda i: i.hours)
        plans.append(patient_plan)
    return plans


def item_from_record(
    workstation: str,
    patient: str,
    record: dict,
    hours: float | None = None,
) -> ExportItem | None:
    """Build an :class:`ExportItem` from a raw catalog NPZ row, or ``None``.

    Used by the manual dataset picker, where the caller chooses catalog rows
    directly instead of going through :func:`plan`'s patient/timepoint match —
    so this only needs the hours-post-injection resolution that ``plan``
    otherwise does per label.

    Args:
        workstation: Catalog / path-resolution workstation.
        patient: Staging folder name the target filename is built from.
        record: A catalog NPZ row.
        hours: Delay to use instead of the row's own provenance — how the UI
            supplies a hand-typed timepoint for rows that carry none.
    """
    hours = _hours_for(record) if hours is None else float(hours)
    if hours is None:
        return None
    source = cat.resolve_abs(
        workstation, str(record["workstation"]), str(record["path_relative"])
    )
    label = str(record.get("timepoint_label") or _format_hours(hours))
    return ExportItem(
        timepoint_label=label,
        hours=hours,
        alias=str(record["alias"]),
        source=source,
        target_name=f"{patient}_{_format_hours(hours)}.npz",
    )


def manual_plan(
    workstation: str,
    patient: str,
    records: list[dict],
    hours_by_alias: dict[str, float] | None = None,
) -> PatientPlan:
    """Build a staging plan from explicitly chosen catalog rows.

    Counterpart to :func:`plan` for the manual dataset picker: no patient/label
    matching, just whatever rows the user selected in the catalog table.

    Args:
        workstation: Catalog / path-resolution workstation.
        patient: Staging folder name for the whole selection.
        records: The chosen catalog NPZ rows.
        hours_by_alias: Hand-typed delays per alias, overriding the row's own
            provenance — this is what lets rows without a ``timepoint_label``
            (or without ``hours_post_injection``) be staged at all.
    """
    overrides = hours_by_alias or {}
    items: list[ExportItem] = []
    skipped: list[str] = []
    for record in records:
        item = item_from_record(
            workstation,
            patient,
            record,
            hours=overrides.get(str(record.get("alias") or "")),
        )
        if item is None:
            skipped.append(str(record.get("alias") or record.get("id")))
            continue
        items.append(item)
    items.sort(key=lambda i: i.hours)
    return PatientPlan(patient=patient, items=items, skipped=skipped)


def patient_dir(root: Path, patient: str) -> Path:
    """Return the per-patient working directory under *root*."""
    return Path(root) / patient


def input_dir(root: Path, patient: str) -> Path:
    """Return the folder the timepoint NPZs are staged into."""
    return patient_dir(root, patient) / INPUT_SUBDIR


def new_run_id(now: datetime | None = None) -> str:
    """Return the identifier for one dosimetry run — a local timestamp."""
    return (now or datetime.now().astimezone()).strftime(RUN_ID_FORMAT)


def run_dir(root: Path, patient: str, run_id: str) -> Path:
    """Return the folder holding one run's predictions, manifest and result."""
    return patient_dir(root, patient) / RUNS_SUBDIR / run_id


def pred_dir(root: Path, patient: str, run_id: str) -> Path:
    """Return the folder ``spectro infer`` writes this run's predictions into."""
    return run_dir(root, patient, run_id) / PRED_SUBDIR


def dosimetry_json(root: Path, patient: str, run_id: str) -> Path:
    """Return this run's dosimetry result path."""
    return run_dir(root, patient, run_id) / DOSIMETRY_JSON


def models_json(root: Path, patient: str, run_id: str) -> Path:
    """Return this run's model manifest path — beside the predictions it maps."""
    return pred_dir(root, patient, run_id) / MODELS_JSON


def runs(root: Path, patient: str) -> list[str]:
    """Return *patient*'s run ids, newest first (the ids sort lexically)."""
    folder = patient_dir(root, patient) / RUNS_SUBDIR
    if not folder.is_dir():
        return []
    return sorted((p.name for p in folder.iterdir() if p.is_dir()), reverse=True)


def prediction_name(staged_input: Path) -> str:
    """Name ``spectro infer`` gives the prediction for a staged timepoint."""
    return f"{Path(staged_input).stem}_pred.npz"


def hours_from_name(name: str) -> float | None:
    """Hours the dosimetry CLI will read off a staged/predicted filename."""
    matches = _NAME_HOURS_RE.findall(str(name))
    return float(matches[-1]) if matches else None


def model_manifest(
    *,
    run_id: str,
    patient: str,
    workstation: str,
    assignments: list[tuple[Path, str]],
    default_model: str = "",
    **meta: object,
) -> dict:
    """Describe which model produced which timepoint of one run.

    Args:
        run_id: Identifier from :func:`new_run_id`.
        patient: Patient key the run belongs to.
        workstation: Catalog the models were resolved against.
        assignments: ``(staged input path, model reference)`` per timepoint.
        default_model: Model the run was launched with, before overrides.
        **meta: Extra run settings worth recording (device, rescale, ...).

    Returns:
        A JSON-serialisable dict, sorted by acquisition time.
    """
    timepoints = sorted(
        (
            {
                "input": Path(source).name,
                "prediction": prediction_name(source),
                "hours": hours_from_name(Path(source).name),
                "model": model,
            }
            for source, model in assignments
        ),
        key=lambda tp: (tp["hours"] is None, tp["hours"] or 0.0, tp["input"]),
    )
    return {
        "run_id": run_id,
        "patient": patient,
        "workstation": workstation,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "default_model": default_model,
        "models": sorted({model for _, model in assignments}),
        "timepoints": timepoints,
        **meta,
    }


def write_model_manifest(root: Path, manifest: dict) -> Path:
    """Write *manifest* into its run folder, returning the path."""
    path = models_json(root, str(manifest["patient"]), str(manifest["run_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def annotate_dosimetry_json(json_path: Path, manifest: dict) -> bool:
    """Fold the model manifest into a written dosimetry result.

    The CLI knows nothing about staging or model selection, so the provenance
    is merged in afterwards under ``"run"`` — a result read back on the
    Dosimetry page then says which model produced each timepoint.

    Returns:
        Whether the file could be read, annotated and rewritten.
    """
    path = Path(json_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    payload["run"] = manifest
    by_prediction = {tp["prediction"]: tp["model"] for tp in manifest["timepoints"]}
    for entry in payload.get("timepoint_files", []):
        if isinstance(entry, dict):
            entry["model"] = by_prediction.get(str(entry.get("filename", "")), "")
    try:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        return False
    return True


def stage(patient_plan: PatientPlan, root: Path, *, link: bool = True) -> list[Path]:
    """Materialise one patient's input folder, returning the staged files.

    The input folder is rebuilt from scratch on every call: a stale timepoint
    left from an earlier selection would silently join the curve fit, since the
    dosimetry CLI consumes *every* NPZ in the folder.

    Args:
        patient_plan: A plan entry from :func:`plan`.
        root: Base directory holding one subfolder per patient.
        link: Prefer symlinks over copies. Falls back to copying per file when
            the filesystem refuses the link (no symlink support, cross-device).

    Returns:
        The staged file paths, ordered by timepoint.

    Raises:
        ExportError: If a source file is missing, or staging a file fails.
    """
    target_dir = input_dir(root, patient_plan.patient)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for item in patient_plan.items:
        if not item.source.exists():
            msg = (
                f"{patient_plan.patient} {item.timepoint_label}: source "
                f"'{item.source}' does not exist (alias '{item.alias}'). Is the "
                f"workstation mounted?"
            )
            raise ExportError(msg)
        destination = target_dir / item.target_name
        _place(item.source, destination, link=link)
        staged.append(destination)
    return staged


def _place(source: Path, destination: Path, *, link: bool) -> None:
    """Symlink *source* to *destination*, copying when linking is unavailable."""
    if link:
        try:
            destination.symlink_to(source)
        except (OSError, NotImplementedError):
            pass
        else:
            return
    try:
        shutil.copy2(source, destination)
    except OSError as exc:
        msg = f"Could not stage '{source}' to '{destination}': {exc}"
        raise ExportError(msg) from exc


def staged_inputs(root: Path, patient: str) -> list[Path]:
    """Return the NPZs currently staged for *patient*, ordered by name."""
    folder = input_dir(root, patient)
    return sorted(folder.glob("*.npz")) if folder.is_dir() else []


def writable(root: Path) -> bool:
    """Whether *root* (or its nearest existing ancestor) can be written to.

    ``os.access`` alone is not the answer: it says yes for root on every
    directory, ``/proc`` included, and yes on a read-only mount. So after the
    cheap permission check a throw-away file is actually created and removed.
    """
    anc = Path(root)
    while not anc.exists():
        parent = anc.parent
        if parent == anc:
            return False
        anc = parent
    if not anc.is_dir() or not os.access(anc, os.W_OK):
        return False
    try:
        with tempfile.NamedTemporaryFile(dir=anc, prefix=".spectro-write-probe-"):
            pass
    except OSError:
        return False
    return True
