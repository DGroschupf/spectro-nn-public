"""Resolve runs across local/remote and download artifacts selectively.

Single place that knows the on-disk layout so pages can ask "is this run
local? if not, fetch just what I need to display it" instead of doing blunt
full-folder rsyncs.

Layout (per run dir)::

    {run}/normalization_stats.yaml
    {run}/checkpoints/config.json
    {run}/checkpoints/evaluation/test/metrics.json
    {run}/checkpoints/evaluation/test/per_sample_metrics.json
    {run}/checkpoints/evaluation/test/test/patientNNN.npz
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import streamlit as st

from spectro_ui.config import (
    INFERENCE_NPZ_SUBPATH,
    METRICS_JSON_NAME,
    NORM_STATS_JSON,
    NORM_STATS_YAML,
    PER_SAMPLE_METRICS_JSON_NAME,
)
from spectro_ui.services import metric_service, remote_service, volume_service

# Directory (relative to a run dir) that holds the aggregate + per-sample JSON.
_EVAL_SUBPATH = "checkpoints/evaluation/test"

_PATIENT_RE = re.compile(r"(patient|pt|case|subj(?:ect)?)[_-]?(\d+)", re.IGNORECASE)
_GENERIC_DIRS = {"test", "eval", "evaluation", "val", "valid", "train", ""}
# Scan-time suffix of a per-timepoint sample (``patient-001_…_-t24``,
# ``patient_042_t96h``, ``patient_042_96h``). A bare trailing number is not
# one — ``patient_042`` is a patient id.
_TIMEPOINT_RE = re.compile(
    r"[_-](?:t(\d+)(?:h|hr|hours)?|(\d+)(?:h|hr|hours))$", re.IGNORECASE
)


def timepoint_label(npz_path: Path) -> str | None:
    """Scan timepoint of a per-timepoint npz as ``tNN``, or None if it has none."""
    m = _TIMEPOINT_RE.search(npz_path.stem)
    if m is None:
        return None
    return f"t{int(m.group(1) or m.group(2))}"


def timepoint_hours(label: str | None) -> int | None:
    """Hours of a ``tNN`` label from :func:`timepoint_label`."""
    return int(label[1:]) if label else None


def patient_key(npz_path: Path) -> str:
    """Best-effort patient id used to group npz files.

    Prefer a ``patientNNN`` token in the filename (the flat
    ``…/test/patientNNN.npz`` layout); fall back to the parent dir name only
    when files are instead nested one folder per patient. The timepoint is not
    part of it — see :func:`sample_key`.
    """
    m = _PATIENT_RE.search(npz_path.stem)
    if m:
        return f"{m.group(1).lower()}{int(m.group(2)):03d}"
    parent = npz_path.parent.name
    if parent.lower() not in _GENERIC_DIRS:
        return parent
    return _TIMEPOINT_RE.sub("", npz_path.stem)


def sample_key(npz_path: Path) -> str:
    """Id of one npz file: its patient plus the timepoint, when it has one.

    The same patient scanned at several timepoints yields one file per scan;
    keying on the patient alone would keep only one of them.
    """
    tp = timepoint_label(npz_path)
    patient = patient_key(npz_path)
    return f"{patient}_{tp}" if tp else patient


# ---------------------------------------------------------------------------
# Candidate / path resolution
# ---------------------------------------------------------------------------


def remote_candidates(row: object, remote_base: str) -> tuple[str, ...]:
    """Ordered, de-duped remote dirs to probe for a run row.

    ``row`` is a pandas Series (or any mapping with ``.get`` / ``[]``).
    """
    get = row.get  # type: ignore[attr-defined]
    cands: list[str] = []
    out = get("output_dir")
    if out and isinstance(out, str):
        cands.append(out)
    base = (remote_base or "").rstrip("/")
    name = str(row["name"])  # type: ignore[index]
    exp = str(get("experiment") or "").strip()
    if base:
        if exp:
            cands.append(f"{base}/{exp}/{name}")
        cands.append(f"{base}/{name}")
    art = get("artifact_uri")
    if art and isinstance(art, str):
        cands.append(art.removeprefix("file://").removeprefix("file:"))
    seen: set[str] = set()
    return tuple(c for c in cands if c and not (c in seen or seen.add(c)))


def local_for(remote_dir: str, local_root: Path, remote_base: str) -> Path:
    """Local mirror path for a remote run dir (preserves rel under base)."""
    base = (remote_base or "").rstrip("/")
    if base and remote_dir.startswith(base):
        return local_root / Path(remote_dir).relative_to(base)
    return local_root / Path(remote_dir).name


def remote_for(local_dir: Path, local_root: Path, remote_base: str) -> str | None:
    """Remote mirror path for a local run dir; inverse of :func:`local_for`.

    ``None`` when no remote outputs base is configured, since there is then no
    sensible place to put the run.
    """
    base = (remote_base or "").rstrip("/")
    if not base:
        return None
    try:
        rel = Path(local_dir).relative_to(local_root)
    except ValueError:
        rel = Path(Path(local_dir).name)
    return f"{base}/{rel.as_posix()}"


def resolve_local(local_root: Path, row: object, remote_base: str) -> Path | None:
    """Resolve the local run dir (or None if not downloaded)."""
    get = row.get  # type: ignore[attr-defined]
    return metric_service.find_run_dir(
        local_root,
        get("experiment", ""),
        get("name", ""),
        artifact_uri=get("artifact_uri"),
        remote_outputs_base=remote_base or None,
        output_dir=get("output_dir"),
    )


@st.cache_data(ttl=60, show_spinner=False)
def resolve_remote(host: str, candidates: tuple[str, ...]) -> str | None:
    """First candidate that is an existing remote dir (probed via ssh)."""
    for c in candidates:
        if remote_service.remote_path_exists(host, c):
            return c
    return None


# ---------------------------------------------------------------------------
# Listings
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def remote_inferences(host: str, remote_dir: str) -> list[str]:
    """Sorted npz filenames available remotely for a run."""
    sub = INFERENCE_NPZ_SUBPATH.rstrip("/")
    entries = remote_service.list_remote_dir(host, f"{remote_dir.rstrip('/')}/{sub}")
    return sorted(e for e in entries if e.endswith(".npz"))


def local_inferences(local_dir: Path | None) -> dict[str, Path]:
    """Map ``sample_key`` → local npz path."""
    out: dict[str, Path] = {}
    if local_dir is None or not local_dir.exists():
        return out
    for p in volume_service.list_run_inferences(local_dir):
        out.setdefault(sample_key(p), p)
    return out


@dataclass(frozen=True)
class PatientEntry:
    """One patient file of a run, local, on the remote host, or both."""

    key: str  # unique per file: patient + timepoint (see sample_key)
    filename: str
    local_path: Path | None  # None => available remotely only
    is_remote: bool = False  # present in the remote run dir
    patient: str = ""  # patient_key; "" => same as key
    timepoint: str | None = None  # ``tNN`` for a per-timepoint scan

    @classmethod
    def for_file(
        cls, path: Path, *, local_path: Path | None, is_remote: bool = False
    ) -> PatientEntry:
        """Entry for one npz, with patient and timepoint parsed from its name."""
        return cls(
            key=sample_key(path),
            filename=path.name,
            local_path=local_path,
            is_remote=is_remote,
            patient=patient_key(path),
            timepoint=timepoint_label(path),
        )

    @property
    def is_local(self) -> bool:
        """Whether a local copy exists."""
        return self.local_path is not None

    @property
    def patient_id(self) -> str:
        """Patient this file belongs to (entries of one patient share it)."""
        return self.patient or self.key


def entry_order(e: PatientEntry) -> tuple[str, int]:
    """Patient, then chronological timepoint (``t24`` before ``t168``)."""
    hours = timepoint_hours(e.timepoint)
    return e.patient_id, -1 if hours is None else hours


def patient_index(
    host: str,
    local_dir: Path | None,
    remote_dir: str | None,
    *,
    include_remote: bool = True,
) -> list[PatientEntry]:
    """Union of local + remote inferences for a run, sorted by patient, timepoint.

    One entry per file — a patient scanned at several timepoints has one entry
    per timepoint. Each records where the file exists: ``local_path`` for the
    local copy, ``is_remote`` for the remote run dir (only probed when
    ``include_remote`` and a ``remote_dir`` is known).
    """
    entries: dict[str, PatientEntry] = {}
    for key, p in local_inferences(local_dir).items():
        entries[key] = PatientEntry.for_file(p, local_path=p)
    if include_remote and remote_dir:
        for fn in remote_inferences(host, remote_dir):
            key = sample_key(Path(fn))
            local = entries.get(key)
            entries[key] = (
                replace(local, is_remote=True)
                if local
                else PatientEntry.for_file(Path(fn), local_path=None, is_remote=True)
            )
    return sorted(entries.values(), key=entry_order)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def download_inferences(
    host: str,
    remote_dir: str,
    local_dir: Path,
    filenames: list[str],
    on_line=None,  # noqa: ANN001 — Callable[[str], None] | None
) -> tuple[int, int, list[str]]:
    """Download specific npz by filename. Returns (ok_count, total, errors)."""
    sub = INFERENCE_NPZ_SUBPATH.rstrip("/")
    ok = 0
    errors: list[str] = []
    for fn in filenames:
        rf = f"{remote_dir.rstrip('/')}/{sub}/{fn}"
        lf = local_dir / sub / fn
        good, msg = remote_service.rsync_file(host, rf, lf, on_line=on_line)
        if good:
            ok += 1
        else:
            errors.append(f"{fn}: {msg}")
    return ok, len(filenames), errors


def download_metadata(
    host: str,
    remote_dir: str,
    local_dir: Path,
    on_line=None,  # noqa: ANN001
) -> tuple[bool, str]:
    """Pull the small JSONs needed for Compare (metrics + per-sample)."""
    ok_all = True
    msgs: list[str] = []
    for fn in (METRICS_JSON_NAME, PER_SAMPLE_METRICS_JSON_NAME):
        rf = f"{remote_dir.rstrip('/')}/{_EVAL_SUBPATH}/{fn}"
        lf = local_dir / _EVAL_SUBPATH / fn
        good, msg = remote_service.rsync_file(host, rf, lf, on_line=on_line)
        ok_all = ok_all and good
        msgs.append(f"{fn}: {'ok' if good else msg}")
    return ok_all, "; ".join(msgs)


def download_norm_stats(host: str, remote_dir: str, local_dir: Path) -> None:
    """Best-effort fetch of normalization_stats.{yaml,json} (one may be absent)."""
    for fn in (NORM_STATS_YAML, NORM_STATS_JSON):
        lf = local_dir / fn
        if lf.exists():
            continue
        remote_service.rsync_file(host, f"{remote_dir.rstrip('/')}/{fn}", lf)


def download_full(
    host: str,
    remote_dir: str,
    local_dir: Path,
    excludes: list[str] | None = None,
    on_line=None,  # noqa: ANN001
) -> tuple[bool, str]:
    """Rsync the whole run dir (optionally excluding weights/logs)."""
    return remote_service.rsync_dir(
        host, remote_dir, local_dir, excludes=excludes, on_line=on_line
    )


def upload_full(
    host: str,
    local_dir: Path,
    remote_dir: str,
    excludes: list[str] | None = None,
    on_line=None,  # noqa: ANN001
) -> tuple[bool, str]:
    """Rsync the whole local run dir up to ``host:remote_dir``.

    Additive (nothing is deleted remotely) and ``--update``: a file that is
    newer on the remote is left alone, so a local copy that went stale while
    the cluster kept writing never clobbers the live run.

    ``--itemize-changes`` names every file sent (``--info=progress2`` alone
    prints none), so the summary can say how many went up — a re-scored
    evaluation is a few small JSONs and finishes in a second, which otherwise
    looks like nothing happened.
    """
    src = str(Path(local_dir)).rstrip("/") + "/"
    dst = f"{host}:{remote_dir.rstrip('/')}/"
    extra = [
        "--update",
        "--itemize-changes",
        *(f"--exclude={p}" for p in excludes or []),
    ]
    sent: list[str] = []

    def count(line: str) -> None:
        if line.startswith("<f"):  # itemized: a regular file sent to the remote
            sent.append(line.split(maxsplit=1)[-1])
        if on_line is not None:
            on_line(line)

    ok, msg = remote_service.rsync(src, dst, extra_args=extra, on_line=count)
    if not ok:
        return ok, msg
    if not sent:
        return True, "already up to date — nothing newer locally"
    return True, f"uploaded {len(sent)} file(s)"
