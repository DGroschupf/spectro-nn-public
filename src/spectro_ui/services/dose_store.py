"""One index of every dosimetry result the UI knows about.

A dosimetry run leaves a JSON file behind; nothing else ties those files
together. This module is the single place that turns them into records with
provenance (patient, run id, models, timepoints, whether dose was computed),
so every page shows the same list under the same labels.

Two sources feed the index:

* **Saved** — bookmarks in ``prefs.json`` (``saved_dosimetries``). Written by
  the batch runner and by the "Save" button. Deduplicated by *resolved path*,
  not by label: re-saving the same file renames it instead of silently
  dropping the earlier entry, and two runs of the same patient can no longer
  overwrite each other.
* **Discovered** — a bounded scan of the staging root for
  ``<patient>/runs/<run id>/dosimetry.json``, so a result is browsable the
  moment it exists, with nothing to save by hand.

Records are read straight from the files (cached on mtime + size) rather than
duplicated into prefs — a bookmark only stores the path and the label, so a
recomputed result never shows stale metadata. Missing files are kept in the
list and flagged ``exists=False`` instead of disappearing, so a bookmark
pointing at an unmounted share explains itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from spectro_ui.services import prefs_service

RESULT_NAME = "dosimetry.json"
"""Filename the patient-dosimetry batch writes per run."""

_MAX_SCAN = 400
"""Upper bound on discovered results — a staging root can hold years of runs."""


@dataclass(frozen=True)
class DoseRecord:
    """One dosimetry result plus everything needed to list and pick it."""

    path: Path
    label: str
    patient: str = ""
    run_id: str = ""
    models: tuple[str, ...] = ()
    source_folder: str = ""
    created: str = ""
    timepoints: tuple[float, ...] = ()
    n_rois: int = 0
    has_prediction: bool = False
    has_true: bool = False
    dose_enabled: bool = False
    true_source: str = ""
    exists: bool = True
    saved: bool = False
    error: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def key(self) -> str:
        """Stable identity — the resolved path, which is what dedupes."""
        return str(self.path)

    @property
    def model_text(self) -> str:
        """The models that produced the predictions, joined for display."""
        return " + ".join(self.models) if self.models else "unknown model"

    def summary(self) -> str:
        """One-line description for a picker/table row."""
        bits = [
            f"{len(self.timepoints)} timepoints" if self.timepoints else "no timepoints"
        ]
        if self.n_rois:
            bits.append(f"{self.n_rois} ROIs")
        sources = ["input"]
        if self.has_prediction:
            sources.append("pred")
        if self.has_true:
            sources.append("true")
        bits.append(" + ".join(sources))
        if self.dose_enabled:
            bits.append("dose (Gy)")
        return " · ".join(bits)

    def option_label(self) -> str:
        """Label used in the result picker: what it is, then how it looks."""
        head = self.label
        if not self.exists:
            return f"⚠ {head} — file missing"
        tail = self.model_text
        when = self.created[:16].replace("T", " ") if self.created else ""
        return " · ".join(x for x in (head, tail, when) if x)


_meta_cache: dict[tuple[str, int, int], DoseRecord] = {}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_payload(path: Path | str) -> tuple[dict | None, str]:
    """Parse a dosimetry JSON. Returns ``(payload, error message)``."""
    p = Path(path).expanduser()
    if not p.is_file():
        return None, f"No file at {p}"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read {p.name}: {exc}"
    if not isinstance(data, dict):
        return None, f"{p.name} does not contain a dosimetry object"
    return data, ""


def _path_provenance(path: Path) -> tuple[str, str]:
    """(patient, run id) inferred from ``<patient>/runs/<run id>/<file>``."""
    parts = path.parent.parts
    if len(parts) >= 3 and parts[-2] == "runs":
        return parts[-3], parts[-1]
    return "", ""


def _default_label(patient: str, models: tuple[str, ...], path: Path) -> str:
    if patient and models:
        return f"{patient} · {'+'.join(models)}"
    if patient:
        return patient
    return path.parent.name or path.stem


def describe(path: Path | str, label: str = "", *, saved: bool = False) -> DoseRecord:
    """Build a :class:`DoseRecord` for *path*, reading the file when present.

    Cached on ``(path, mtime, size)`` so listing a directory of results does
    not re-parse every JSON on each Streamlit rerun; a recomputed file has a
    new mtime and is re-read.
    """
    p = Path(path).expanduser()
    try:
        stat = p.stat()
        cache_key: tuple[str, int, int] | None = (
            str(p),
            stat.st_mtime_ns,
            stat.st_size,
        )
    except OSError:
        cache_key = None

    base = _meta_cache.get(cache_key) if cache_key else None
    if base is None:
        base = _describe_uncached(p)
        if cache_key:
            _meta_cache[cache_key] = base
    return _relabel(base, label or base.label, saved=saved)


def _relabel(record: DoseRecord, label: str, *, saved: bool) -> DoseRecord:
    if record.label == label and record.saved == saved:
        return record
    return replace(record, label=label, saved=saved)


def _describe_uncached(p: Path) -> DoseRecord:
    fallback_patient, fallback_run = _path_provenance(p)
    payload, error = read_payload(p)
    if payload is None:
        return DoseRecord(
            path=p,
            label=_default_label(fallback_patient, (), p),
            patient=fallback_patient,
            run_id=fallback_run,
            exists=p.is_file(),
            error=error,
        )

    run = payload.get("run") if isinstance(payload.get("run"), dict) else {}
    patient = str(run.get("patient") or fallback_patient)
    run_id = str(run.get("run_id") or fallback_run)
    models = tuple(str(m) for m in (run.get("models") or []))
    timepoints = tuple(
        float(t) for t in (payload.get("timepoints_hours") or []) if _is_number(t)
    )
    created = str(run.get("created") or _mtime_iso(p))

    warnings: list[str] = []
    if not payload.get("has_prediction"):
        warnings.append("no prediction series")
    if not payload.get("has_true"):
        warnings.append("no ground truth")

    return DoseRecord(
        path=p,
        label=_default_label(patient, models, p),
        patient=patient,
        run_id=run_id,
        models=models,
        source_folder=str(payload.get("source_folder") or ""),
        created=created,
        timepoints=timepoints,
        n_rois=len(payload.get("rois") or {}),
        has_prediction=bool(payload.get("has_prediction")),
        has_true=bool(payload.get("has_true")),
        dose_enabled=bool(payload.get("dose_enabled")),
        true_source=str(payload.get("true_source") or ""),
        exists=True,
        warnings=tuple(warnings),
    )


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _mtime_iso(p: Path) -> str:
    from datetime import datetime

    try:
        return (
            datetime.fromtimestamp(p.stat().st_mtime)
            .astimezone()
            .isoformat(timespec="seconds")
        )
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# Bookmarks
# ---------------------------------------------------------------------------


def _entries(local_root: Path | None) -> list[dict[str, str]]:
    return prefs_service.list_saved_dosimetries(local_root)


def _resolved(path: Path | str) -> str:
    return str(Path(path).expanduser())


def saved_records(local_root: Path | None) -> list[DoseRecord]:
    """Bookmarked results, newest first, deduplicated by resolved path."""
    seen: dict[str, str] = {}
    for entry in _entries(local_root):
        key = _resolved(entry.get("json_path", ""))
        if key and key not in seen:
            seen[key] = str(entry.get("label") or "")
    return _sort([describe(path, label, saved=True) for path, label in seen.items()])


def save(local_root: Path | None, path: Path | str, label: str = "") -> str | None:
    """Bookmark *path* under *label*. Returns an error message, or None.

    Re-saving a path that is already bookmarked renames it — a path is only
    ever in the list once, so two runs of the same patient (which would share
    a proposed label) can no longer evict one another.
    """
    key = _resolved(path)
    if not key:
        return "No path given."
    keep = [e for e in _entries(local_root) if _resolved(e.get("json_path", "")) != key]
    final = label.strip() or describe(key).label
    keep.append({"label": final, "json_path": key})
    return _write(local_root, keep)


def remove(local_root: Path | None, path: Path | str) -> str | None:
    """Drop the bookmark pointing at *path*."""
    key = _resolved(path)
    keep = [e for e in _entries(local_root) if _resolved(e.get("json_path", "")) != key]
    return _write(local_root, keep)


def prune_missing(local_root: Path | None) -> tuple[int, str | None]:
    """Drop bookmarks whose file is gone. Returns ``(removed, error)``."""
    entries = _entries(local_root)
    keep = [e for e in entries if Path(_resolved(e.get("json_path", ""))).is_file()]
    if len(keep) == len(entries):
        return 0, None
    return len(entries) - len(keep), _write(local_root, keep)


def _write(local_root: Path | None, entries: list[dict[str, str]]) -> str | None:
    prefs = prefs_service.load_prefs(local_root)
    prefs["saved_dosimetries"] = entries
    return prefs_service.save_prefs(local_root, prefs)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover(roots: list[Path], *, limit: int = _MAX_SCAN) -> list[DoseRecord]:
    """Results found under *roots* as ``<patient>/runs/<run id>/dosimetry.json``.

    Only that one layout is scanned (plus a result sitting directly in a run
    folder), so the walk stays shallow even on a staging root holding tens of
    gigabytes of NPZ archives.
    """
    found: dict[str, Path] = {}
    for root in roots:
        r = Path(root).expanduser()
        if not r.is_dir():
            continue
        for pattern in (f"*/runs/*/{RESULT_NAME}", f"runs/*/{RESULT_NAME}"):
            for hit in r.glob(pattern):
                found.setdefault(str(hit), hit)
                if len(found) >= limit:
                    break
    return _sort([describe(p) for p in found.values()])


def index(
    local_root: Path | None, discovery_roots: list[Path] | None = None
) -> list[DoseRecord]:
    """Saved bookmarks merged with discovered results, newest first.

    A bookmarked path wins over the discovered copy of the same file, so a
    hand-picked label survives discovery.
    """
    records = {r.key: r for r in discover(discovery_roots or [])}
    for record in saved_records(local_root):
        records[record.key] = record
    return _sort(list(records.values()))


def _sort(records: list[DoseRecord]) -> list[DoseRecord]:
    """Newest first; missing files last so the list opens on something usable."""
    return sorted(
        records, key=lambda r: (r.exists, r.created or "", r.label), reverse=True
    )
