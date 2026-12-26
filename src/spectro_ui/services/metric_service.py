"""Load evaluation metric JSONs from downloaded run folders.

Discovery and decoding are both cached.  Streamlit reruns the whole page
script on every widget interaction, and the run folders normally sit on the
``/data`` network mount: uncached, changing one entry in a metric picker meant
another recursive scan of every selected run dir plus a re-parse of every JSON
before a single chart could redraw — and the page greys out while that runs.

Neither cache can be allowed to go stale, because a run's metrics can appear
mid-session (the Download-metrics button writes them, then reruns).  Discovery
therefore remembers only where a file *was* found and re-checks it still
exists, and decoding is keyed on the file's own mtime and size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from spectro_ui.config import METRICS_JSON_NAME, PER_SAMPLE_METRICS_JSON_NAME
from spectro_ui.services import metric_catalog


def find_run_dir(
    local_outputs: Path,
    experiment: str,
    run_name: str,
    artifact_uri: str | None = None,
    remote_outputs_base: str | None = None,
    output_dir: str | None = None,
) -> Path | None:
    """Best-effort lookup of a run folder under local_outputs.

    Resolution order:
    1. data_output_dir config param: map remote path → local by stripping remote base.
    2. artifact_uri: map remote base → local outputs.
    3. Standard candidates: outputs/{experiment}/{run_name}, outputs/{run_name}.
    4. :func:`locate_run_dir` — a run dir of that name a few levels down.

    Every match by name alone must be a run dir (see :func:`is_run_dir`):
    ``outputs/thesis_patients/<run>`` holds that run's patient predictions,
    not the run, and downloading into it scatters the run.
    """
    if output_dir and isinstance(output_dir, str):
        found = _try_remote_map(output_dir, local_outputs, remote_outputs_base)
        if found:
            return found

    if artifact_uri and isinstance(artifact_uri, str):
        uri_clean = artifact_uri.removeprefix("file://").removeprefix("file:")
        found = _try_remote_map(uri_clean, local_outputs, remote_outputs_base)
        if found:
            return found

    for cand in (local_outputs / experiment / run_name, local_outputs / run_name):
        if is_run_dir(cand):
            return cand

    return locate_run_dir(local_outputs, run_name)


def is_run_dir(path: Path) -> bool:
    """Whether *path* is a training run dir, i.e. holds ``checkpoints/``."""
    return (path / "checkpoints").is_dir()


def locate_run_dir(root: Path, run_name: str, max_depth: int = 3) -> Path | None:
    """First run dir named *run_name* at most *max_depth* levels below *root*.

    Finds a run downloaded to another spot than the catalog's mirror path
    (``outputs/hydra-run/hydra-run/<run>``). Bounded, not ``rglob``: the
    outputs tree holds every search trial and sits on a network mount.
    """
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + [run_name])
        for cand in sorted(root.glob(pattern)):
            if is_run_dir(cand):
                return cand
    return None


def _try_remote_map(
    remote_path_str: str,
    local_outputs: Path,
    remote_outputs_base: str | None,
) -> Path | None:
    """Map a remote run path to a local one by stripping the remote base."""
    p = Path(remote_path_str)
    if remote_outputs_base:
        try:
            rel = p.relative_to(remote_outputs_base)
            cand = local_outputs / rel
            if cand.exists():
                return cand
        except ValueError:
            pass
    cand = local_outputs / p.name
    return cand if is_run_dir(cand) else None


#: Resolved ``run dir → JSON path`` hits, remembered for the life of the server
#: process.  Only *hits* are memoised, and each is re-checked before it is
#: handed back: a miss that got cached would hide a file the user downloads a
#: second later, which is exactly what the Download-metrics button does.
_FOUND_JSON: dict[tuple[str, str], str] = {}


def _find_json(run_dir: Path, name: str) -> Path | None:
    """Locate ``name`` under a run dir. The ``rglob`` is the expensive half."""
    key = (str(run_dir), name)
    remembered = _FOUND_JSON.get(key)
    if remembered is not None and Path(remembered).is_file():
        return Path(remembered)

    direct = run_dir / name
    found = (
        direct if direct.is_file() else next(iter(sorted(run_dir.rglob(name))), None)
    )
    if found is None:
        _FOUND_JSON.pop(key, None)
        return None
    _FOUND_JSON[key] = str(found)
    return found


def _stamp(path: Path) -> tuple[int, int]:
    """``(mtime_ns, size)`` — the cache key that makes a re-download visible."""
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False, max_entries=256)
def _load_json_cached(
    path: str, stamp: tuple[int, int]
) -> dict[str, Any] | list[Any] | str | float | bool | None:
    """Decoded JSON, keyed on the file's own mtime/size rather than a TTL."""
    del stamp  # part of the cache key only
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_metrics_result(
    run_dir: Path,
) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    """``(payload, path, error)`` for a run's ``metrics.json``.

    Unlike :func:`load_metrics_json` this keeps the resolved path and the
    reason a load failed, so the UI can say *why* nothing showed up.
    """
    path = _find_json(run_dir, METRICS_JSON_NAME)
    if path is None:
        return None, None, f"no {METRICS_JSON_NAME} under {run_dir}"
    try:
        data = _load_json_cached(str(path), _stamp(path))
    except (OSError, json.JSONDecodeError) as exc:
        return None, path, str(exc)
    if not isinstance(data, dict):
        return None, path, f"expected a JSON object, got {type(data).__name__}"
    return data, path, None


def load_metrics_json(run_dir: Path) -> dict[str, Any] | None:
    """Aggregate evaluation metrics dict from run folder."""
    payload, _, _ = load_metrics_result(run_dir)
    return payload


# ---------------------------------------------------------------------------
# Per-sample loading.  Two schemas exist in the wild: the evaluator's nested
# ``{"output": {organ: {metric: value}}, "input": …}`` records and the flat
# evaluate-preds records (``{"nmae_body": …, "file": …}``, optionally wrapped
# in a ``{"per_sample": [...]}`` object).  Detect which one we got instead of
# silently returning an empty list for everything that is not a plain array.
# ---------------------------------------------------------------------------

SCHEMA_EVALUATOR = "evaluator"
SCHEMA_EVALPREDS = "evalpreds"
SCHEMA_UNKNOWN = "unknown"
SCHEMA_MISSING = "missing"


@dataclass(frozen=True)
class PerSampleLoad:
    """Outcome of resolving and reading a ``per_sample_metrics.json``."""

    records: list[dict[str, Any]] = field(default_factory=list)
    schema: str = SCHEMA_MISSING
    path: Path | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Whether records were found in a known schema."""
        return bool(self.records) and self.schema in (
            SCHEMA_EVALUATOR,
            SCHEMA_EVALPREDS,
        )


def detect_per_sample_schema(data: object) -> tuple[str, list[dict[str, Any]]]:
    """Classify a decoded per-sample payload → ``(schema, records)``."""
    if isinstance(data, dict):
        nested = data.get("per_sample")
        if isinstance(nested, list):
            return detect_per_sample_schema(nested)
        return SCHEMA_UNKNOWN, []
    if not isinstance(data, list):
        return SCHEMA_UNKNOWN, []
    records = [r for r in data if isinstance(r, dict)]
    if not records:
        return SCHEMA_UNKNOWN, []
    if any(
        isinstance(r.get("output"), dict) or isinstance(r.get("input"), dict)
        for r in records
    ):
        return SCHEMA_EVALUATOR, records
    return SCHEMA_EVALPREDS, records


def load_per_sample(
    run_dir: Path | None, override: Path | None = None
) -> PerSampleLoad:
    """Resolve + read per-sample metrics, keeping path/schema/error for the UI.

    ``override`` wins over auto-discovery so a file that lives outside the run
    dir (or was never registered) can be wired in by path.
    """
    path = override
    if path is None:
        path = _find_json(run_dir, PER_SAMPLE_METRICS_JSON_NAME) if run_dir else None
    if path is None:
        return PerSampleLoad(error=f"no {PER_SAMPLE_METRICS_JSON_NAME} under {run_dir}")
    if not path.is_file():
        return PerSampleLoad(path=path, error=f"file not found: {path}")
    try:
        data = _load_json_cached(str(path), _stamp(path))
    except (OSError, json.JSONDecodeError) as exc:
        return PerSampleLoad(path=path, schema=SCHEMA_UNKNOWN, error=str(exc))
    schema, records = detect_per_sample_schema(data)
    if schema == SCHEMA_UNKNOWN:
        return PerSampleLoad(
            path=path,
            schema=schema,
            error="unrecognised layout — expected a list of per-sample records "
            "or an object with a 'per_sample' list",
        )
    return PerSampleLoad(records=records, schema=schema, path=path)


def per_sample_dataframe_for(load: PerSampleLoad) -> pd.DataFrame:
    """Tidy per-patient frame for whichever schema ``load`` carries."""
    if not load.records:
        return pd.DataFrame()
    if load.schema == SCHEMA_EVALPREDS:
        return evalpreds_per_sample_dataframe(load.records)
    return per_sample_dataframe(load.records)


def per_sample_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten per-sample organ metrics into a tidy frame.

    Columns: patient_id, sample_idx, organ, metric, value, source ('output'|'input').
    """
    rows: list[dict[str, Any]] = []
    for rec in records:
        rows.extend(_per_sample_rows(rec))
    return pd.DataFrame(rows)


def _per_sample_rows(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Tidy output/input organ-metric rows for one per-sample record.

    Scalars that sit beside the organ blocks (``ssim``, ``ssim_body``,
    ``vaa``, ``dice``) are filed under the ``global`` region rather than
    dropped, so they get a per-patient distribution like everything else.
    The evaluate-preds schema already routes its organ-less metrics there,
    so both schemas now agree on where to find them.
    """
    pid = rec.get("patient_id")
    idx = rec.get("sample_idx")
    rows: list[dict[str, Any]] = []
    for source in ("output", "input"):
        block = rec.get(source) or {}
        if not isinstance(block, dict):
            continue
        for organ, metrics in block.items():
            if isinstance(metrics, dict):
                rows.extend(_organ_block_rows(pid, idx, source, organ, metrics))
            elif isinstance(metrics, (int, float)) and not isinstance(metrics, bool):
                rows.append(
                    {
                        "patient_id": pid,
                        "sample_idx": idx,
                        "organ": "global",
                        "metric": organ,
                        "value": float(metrics),
                        "source": source,
                    }
                )
    return rows


def _organ_block_rows(
    pid: object,
    idx: object,
    source: str,
    organ: str,
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rows for one ``{metric: value}`` organ block of a per-sample record."""
    rows: list[dict[str, Any]] = []
    for metric, value in metrics.items():
        try:
            fval = float(value)
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "patient_id": pid,
                "sample_idx": idx,
                "organ": organ,
                "metric": metric,
                "value": fval,
                "source": source,
            }
        )
    return rows


def aggregate_metrics_dataframe(
    runs: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Flatten {run_name: metrics_json} into long-form frame with std.

    Columns: run, metric, value, std, source ('pred'|'input'|'delta').
    """
    rows: list[dict[str, Any]] = []
    for run_name, payload in runs.items():
        if isinstance(payload, dict):
            rows.extend(_aggregate_rows(run_name, payload))
    return pd.DataFrame(rows)


_AGGREGATE_TRIPLES = (
    ("output_metrics_mean", "output_metrics_std", "pred"),
    ("input_metrics_mean", "input_metrics_std", "input"),
    ("delta_metrics_mean", "delta_metrics_std", "delta"),
)


def _aggregate_rows(run_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Long-form pred/input/delta metric rows for one run's metrics.json."""
    rows: list[dict[str, Any]] = []
    for mean_key, std_key, source_label in _AGGREGATE_TRIPLES:
        mean_block = payload.get(mean_key)
        std_block = payload.get(std_key) or {}
        if not isinstance(mean_block, dict):
            continue
        for metric, val in mean_block.items():
            if not isinstance(val, (int, float)):
                continue
            std_val = std_block.get(metric)
            rows.append(
                {
                    "run": run_name,
                    "metric": metric,
                    "value": float(val),
                    "std": float(std_val) if isinstance(std_val, (int, float)) else 0.0,
                    "source": source_label,
                }
            )
    return rows


def organ_metrics_dataframe(
    runs: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Flatten organ_metrics from metrics.json into long-form frame.

    metrics.json layout:
      organ_metrics.{organ}.{metric} = {output, output_std, input, input_std, delta}

    Returned columns: run, organ, metric, value, std, source.
    """
    rows: list[dict[str, Any]] = []
    for run_name, payload in runs.items():
        if isinstance(payload, dict):
            rows.extend(_organ_rows(run_name, payload))
    return pd.DataFrame(rows)


def _organ_metric_rows(
    run_name: str, organ: str, metric: str, sources: dict[str, Any]
) -> list[dict[str, Any]]:
    """Emit one row per source (pred/input/delta) for a single organ metric."""
    rows: list[dict[str, Any]] = []
    for source_key, source_label in (
        ("output", "pred"),
        ("input", "input"),
        ("delta", "delta"),
    ):
        val = sources.get(source_key)
        if not isinstance(val, (int, float)):
            continue
        std_val = sources.get(f"{source_key}_std")
        rows.append(
            {
                "run": run_name,
                "organ": organ,
                "metric": metric,
                "value": float(val),
                "std": float(std_val) if isinstance(std_val, (int, float)) else 0.0,
                "source": source_label,
            }
        )
    return rows


def _organ_rows(run_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Long-form organ-metric rows for one run's ``organ_metrics`` block."""
    organ_block = payload.get("organ_metrics") or {}
    if not isinstance(organ_block, dict):
        return []
    rows: list[dict[str, Any]] = []
    for organ, organ_metrics in organ_block.items():
        if not isinstance(organ_metrics, dict):
            continue
        for metric, sources in organ_metrics.items():
            if isinstance(sources, dict):
                rows.extend(_organ_metric_rows(run_name, organ, metric, sources))
    return rows


# ---------------------------------------------------------------------------
# evaluate-preds schema (cli/_evalpreds.py): top-level ``aggregated`` mapping
# ``{metric: {mean, std, n}}`` plus a flat ``per_sample`` list. Metric names
# carry an optional ``input_`` source prefix and an optional organ token
# (kidney/lesion/body/bone) somewhere in the name. The helpers below adapt that
# layout to the same long-form frames the trainer ``metrics.json`` produces.
# ---------------------------------------------------------------------------

_EVALPREDS_ORGANS = ("kidney", "lesion", "body", "bone")


def is_evalpreds_payload(payload: object) -> bool:
    """True if ``payload`` is an evaluate-preds metrics dict (has ``aggregated``)."""
    return isinstance(payload, dict) and isinstance(payload.get("aggregated"), dict)


def _evalpreds_source(name: str) -> tuple[str, str]:
    """Split a source prefix off a metric name → (source_label, base_name)."""
    if name.startswith("input_"):
        return "input", name[len("input_") :]
    return "pred", name


def _evalpreds_organ(base: str) -> tuple[str | None, str]:
    """Pull an organ token out of a base metric name → (organ|None, metric).

    ``rc_map_kidney`` → ("kidney", "rc_map"); ``nmae_body`` → ("body", "nmae");
    ``vaa5`` / ``rc_global`` → (None, unchanged) so they stay scalar-only.
    """
    parts = base.split("_")
    for organ in _EVALPREDS_ORGANS:
        if organ in parts:
            metric = "_".join(p for p in parts if p != organ)
            return organ, metric or base
    return None, base


def evalpreds_aggregate_dataframe(
    run_name: str, payload: dict[str, Any]
) -> pd.DataFrame:
    """Scalar long-form frame from the ``aggregated`` block.

    Columns: run, metric, value, std, source ('pred'|'input'). Every aggregated
    metric is kept under its full base name so nothing is hidden.
    """
    agg = payload.get("aggregated")
    if not isinstance(agg, dict):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for name, stats in agg.items():
        if not isinstance(stats, dict):
            continue
        mean = stats.get("mean")
        if not isinstance(mean, (int, float)):
            continue
        source, base = _evalpreds_source(name)
        std_val = stats.get("std")
        rows.append(
            {
                "run": run_name,
                "metric": base,
                "value": float(mean),
                "std": float(std_val) if isinstance(std_val, (int, float)) else 0.0,
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def evalpreds_organ_dataframe(run_name: str, payload: dict[str, Any]) -> pd.DataFrame:
    """Organ long-form frame: only ``aggregated`` metrics with an organ token.

    Columns: run, organ, metric, value, std, source.
    """
    agg = payload.get("aggregated")
    if not isinstance(agg, dict):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for name, stats in agg.items():
        if not isinstance(stats, dict):
            continue
        mean = stats.get("mean")
        if not isinstance(mean, (int, float)):
            continue
        source, base = _evalpreds_source(name)
        organ, metric = _evalpreds_organ(base)
        if organ is None:
            continue
        std_val = stats.get("std")
        rows.append(
            {
                "run": run_name,
                "organ": organ,
                "metric": metric,
                "value": float(mean),
                "std": float(std_val) if isinstance(std_val, (int, float)) else 0.0,
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def evalpreds_per_sample_dataframe(
    records: list[dict[str, Any]],
) -> pd.DataFrame:
    """Tidy per-patient frame from the flat ``per_sample`` list.

    Each record is ``{metric: value, ..., "file": path}``. Columns:
    patient_id, sample_idx, organ, metric, value, source ('output'|'input').
    """
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        file_val = rec.get("file")
        pid = Path(str(file_val)).stem.removesuffix("_pred") if file_val else f"#{idx}"
        for name, value in rec.items():
            if name == "file":
                continue
            try:
                fval = float(value)
            except (TypeError, ValueError):
                continue
            source, base = _evalpreds_source(name)
            organ, metric = _evalpreds_organ(base)
            rows.append(
                {
                    "patient_id": pid,
                    "sample_idx": idx,
                    "organ": organ or "global",
                    "metric": metric,
                    "value": fval,
                    "source": "input" if source == "input" else "output",
                }
            )
    return pd.DataFrame(rows)


def aggregate_dataframe_multi(payloads: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Scalar long-form frame over mixed-schema payloads, keyed by label."""
    frames: list[pd.DataFrame] = []
    for label, payload in payloads.items():
        if not isinstance(payload, dict):
            continue
        if is_evalpreds_payload(payload):
            frames.append(evalpreds_aggregate_dataframe(label, payload))
        else:
            frames.append(aggregate_metrics_dataframe({label: payload}))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def organ_dataframe_multi(payloads: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Organ long-form frame over mixed-schema payloads, keyed by label."""
    frames: list[pd.DataFrame] = []
    for label, payload in payloads.items():
        if not isinstance(payload, dict):
            continue
        if is_evalpreds_payload(payload):
            frames.append(evalpreds_organ_dataframe(label, payload))
        else:
            frames.append(organ_metrics_dataframe({label: payload}))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Metric direction ("what counts as better") — used to annotate the UI so
# users don't have to remember whether e.g. nmae or rc should go up or down.
# ---------------------------------------------------------------------------

_DIRECTION_ICON = {"lower": "↓", "higher": "↑", "close_to_1": "→1", "neutral": ""}
_DIRECTION_TEXT = {
    "lower": "lower is better",
    "higher": "higher is better",
    "close_to_1": "close to 1 is better",
    "neutral": "no fixed direction",
}


def metric_direction(metric_name: str) -> str:
    """Classify a metric as 'lower' | 'higher' | 'close_to_1' | 'neutral'.

    Delegates to :mod:`spectro_ui.services.metric_catalog`, which knows each
    metric by name.  This used to match keyword tokens, which got two metrics
    backwards: ``cnr_match`` carries the ``cnr`` token but is a ratio whose
    ideal is 1 (over-sharpening is as wrong as blurring), and every
    ``<metric>_absdev`` companion carries the ``rc`` token but is a deviation
    whose ideal is 0.
    """
    name = metric_name.lower().replace(".", "_")
    return metric_catalog.resolve(name).direction


def metric_direction_caption(metric_names: list[str]) -> str:
    """Markdown caption summarizing direction for each of several metrics."""
    parts = []
    for name in metric_names:
        direction = metric_direction(name)
        if direction == "neutral":
            continue
        icon = _DIRECTION_ICON[direction]
        parts.append(f"`{name}` {icon} {_DIRECTION_TEXT[direction]}")
    return "  ·  ".join(parts)


def config_params_dataframe(
    params_by_run: dict[str, dict[str, str]],
) -> pd.DataFrame:
    """Build a wide param table indexed by param name, columns = runs.

    Adds a 'differs' boolean column (True iff runs disagree on this param).
    """
    if not params_by_run:
        return pd.DataFrame()
    df = pd.DataFrame(params_by_run)
    df["differs"] = df.nunique(axis=1, dropna=False) > 1
    return df
