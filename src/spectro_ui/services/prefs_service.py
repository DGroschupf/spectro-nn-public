"""Persistent user preferences across Streamlit sessions.

Stores favorites, per-run overrides and ad-hoc metric sources in a JSON file
under a stable per-user directory (``~/.spectro-nn/prefs.json``, overridable
with ``SPECTRO_NN_PREFS``).  Earlier versions kept the file inside the local
outputs dir, which is sidebar-settable and machine-dependent — pins silently
vanished whenever that path changed or was not writable.  The old file is
imported once, then left alone.

Writes are atomic (temp file + ``Path.replace``) so a partial write can never
truncate the file and reset every favorite on the next read.  Mutating helpers
return an error string instead of swallowing ``OSError``, so callers can tell
the user their pin did *not* survive.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

LEGACY_PREFS_FILENAME = ".frontend_prefs.json"
PREFS_ENV_VAR = "SPECTRO_NN_PREFS"

_DEFAULTS: dict[str, Any] = {
    "favorite_runs": [],
    "favorite_metrics": {
        "scalar": [],
        "organ": [],
        "per_sample": [],
        "training": [],
        "radar": [],
    },
    "favorite_patients": [],
    # {source_label: absolute path to a per_sample_metrics.json}
    "per_sample_overrides": {},
    # [{"label": str, "metrics_path": str, "per_sample_path": str | ""}]
    "extra_sources": [],
    # [{"label": str, "json_path": str}]
    "saved_dosimetries": [],
    "saved_views": {},
    "last_used": {},
}


def prefs_file() -> Path:
    """Absolute path of the active prefs file."""
    env = os.environ.get(PREFS_ENV_VAR)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".spectro-nn" / "prefs.json"


def _legacy_path(local_root: Path | None) -> Path | None:
    return None if local_root is None else local_root / LEGACY_PREFS_FILENAME


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_prefs(local_root: Path | None = None) -> dict[str, Any]:
    """Read prefs, falling back to the legacy outputs-dir file, then defaults.

    ``local_root`` is only consulted to find a pre-move prefs file; the
    authoritative location is :func:`prefs_file`.
    """
    prefs = _clone_defaults()
    data = _read_json(prefs_file())
    if data is None:
        legacy = _legacy_path(local_root)
        if legacy is not None and legacy.is_file():
            data = _read_json(legacy)
    if data:
        prefs.update(data)
        # Merge nested category defaults so a file written by an older version
        # (no "per_sample"/"radar" keys) still resolves every category.
        merged = dict(_DEFAULTS["favorite_metrics"])
        stored = data.get("favorite_metrics")
        if isinstance(stored, dict):
            merged.update(stored)
        prefs["favorite_metrics"] = merged
    return prefs


def save_prefs(local_root: Path | None, prefs: dict[str, Any]) -> str | None:
    """Atomically persist prefs. Returns an error message, or None on success.

    ``local_root`` is accepted (and ignored) so call sites stay uniform with
    :func:`load_prefs`.
    """
    del local_root
    path = prefs_file()
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(prefs, indent=2, sort_keys=True), encoding="utf-8")
        Path(tmp).replace(path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return f"{path}: {exc}"
    return None


# ---------------------------------------------------------------------------
# Favorite (pinned) metrics
# ---------------------------------------------------------------------------


def set_favorite_metrics(
    local_root: Path | None, category: str, metrics: list[str]
) -> str | None:
    """Pin ``metrics`` for ``category``. Returns an error message, or None."""
    prefs = load_prefs(local_root)
    prefs.setdefault("favorite_metrics", {})[category] = list(metrics)
    return save_prefs(local_root, prefs)


def get_favorite_metrics(local_root: Path | None, category: str) -> list[str]:
    """Favourite metrics saved for *category*."""
    value = load_prefs(local_root).get("favorite_metrics", {}).get(category, [])
    return list(value) if isinstance(value, list) else []


# ---------------------------------------------------------------------------
# Per-sample file overrides — point a source at a per_sample_metrics.json that
# auto-discovery did not find (or that lives outside the run dir).
# ---------------------------------------------------------------------------


def set_per_sample_override(
    local_root: Path | None, source_label: str, path: str
) -> str | None:
    """Point *source_label* at a per-sample file; returns an error or None."""
    prefs = load_prefs(local_root)
    prefs.setdefault("per_sample_overrides", {})[source_label] = path
    return save_prefs(local_root, prefs)


def get_per_sample_override(local_root: Path | None, source_label: str) -> str | None:
    """The per-sample file set for *source_label*, if any."""
    value = load_prefs(local_root).get("per_sample_overrides", {}).get(source_label)
    return value if isinstance(value, str) and value.strip() else None


def clear_per_sample_override(local_root: Path | None, source_label: str) -> str | None:
    """Forget the per-sample file of *source_label*; returns an error or None."""
    prefs = load_prefs(local_root)
    prefs.get("per_sample_overrides", {}).pop(source_label, None)
    return save_prefs(local_root, prefs)


# ---------------------------------------------------------------------------
# Ad-hoc metric sources — a metrics.json anywhere on disk, compared alongside
# catalog runs.  Replaces the standalone Evaluate page's path input.
# ---------------------------------------------------------------------------


def list_extra_sources(local_root: Path | None) -> list[dict[str, str]]:
    """Ad-hoc metric sources added by hand."""
    value = load_prefs(local_root).get("extra_sources", [])
    return [s for s in value if isinstance(s, dict) and s.get("metrics_path")]


def add_extra_source(
    local_root: Path | None,
    label: str,
    metrics_path: str,
    per_sample_path: str = "",
) -> str | None:
    """Add or replace an ad-hoc metric source; returns an error or None."""
    prefs = load_prefs(local_root)
    sources = [
        s
        for s in prefs.setdefault("extra_sources", [])
        if isinstance(s, dict) and s.get("label") != label
    ]
    sources.append(
        {
            "label": label,
            "metrics_path": metrics_path,
            "per_sample_path": per_sample_path,
        }
    )
    prefs["extra_sources"] = sources
    return save_prefs(local_root, prefs)


def remove_extra_source(local_root: Path | None, label: str) -> str | None:
    """Remove the ad-hoc metric source *label*; returns an error or None."""
    prefs = load_prefs(local_root)
    prefs["extra_sources"] = [
        s
        for s in prefs.get("extra_sources", [])
        if isinstance(s, dict) and s.get("label") != label
    ]
    return save_prefs(local_root, prefs)


# ---------------------------------------------------------------------------
# Saved dosimetry results — bookmarks a computed dosimetry JSON under a label
# so it can be reloaded on the Dosimetry page without retyping its path.
# ---------------------------------------------------------------------------


def list_saved_dosimetries(local_root: Path | None) -> list[dict[str, str]]:
    """Raw ``{label, json_path}`` bookmarks.

    Reading only: ``spectro_ui.services.dose_store`` owns the writes, so a
    result cannot be bookmarked twice under two labels.
    """
    value = load_prefs(local_root).get("saved_dosimetries", [])
    return [s for s in value if isinstance(s, dict) and s.get("json_path")]


# ---------------------------------------------------------------------------
# Saved views / last-used selections
# ---------------------------------------------------------------------------


def set_last_used(local_root: Path | None, key: str, value: Any) -> None:  # noqa: ANN401
    """Remember *value* under *key* for the next session."""
    prefs = load_prefs(local_root)
    prefs.setdefault("last_used", {})[key] = value
    save_prefs(local_root, prefs)


def get_last_used(local_root: Path | None, key: str, default: Any = None) -> Any:  # noqa: ANN401
    """The value remembered under *key*, else *default*."""
    return load_prefs(local_root).get("last_used", {}).get(key, default)


def _clone_defaults() -> dict[str, Any]:
    return json.loads(json.dumps(_DEFAULTS))
