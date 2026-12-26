"""Assemble comparable metric sources from every place metrics can live.

Compare used to read only ``metrics.json`` files found under a downloaded run
dir.  Evaluations also live in the catalog DB (``evaluations.metrics``) and
users routinely have a ``metrics.json`` sitting somewhere outside the outputs
tree.  A :class:`MetricSource` normalises all three into the same shape so the
charts do not care where the numbers came from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectro_ui.services import metric_service
from spectro_ui.services.metric_service import PerSampleLoad

ORIGIN_RUN = "run"
ORIGIN_CATALOG_EVAL = "catalog-eval"
ORIGIN_PATH = "path"


@dataclass(frozen=True)
class MetricSource:
    """One comparable set of metrics plus its per-sample companion."""

    label: str
    payload: dict[str, Any]
    per_sample: PerSampleLoad
    origin: str = ORIGIN_RUN
    run_id: str | None = None
    run_dir: Path | None = None
    metrics_path: Path | None = None
    error: str | None = None

    @property
    def is_evalpreds(self) -> bool:
        """Whether the payload is a flat ``eval-preds`` file."""
        return metric_service.is_evalpreds_payload(self.payload)

    @property
    def has_run_history(self) -> bool:
        """True when the source maps to a catalog run (configs, curves)."""
        return self.origin == ORIGIN_RUN and self.run_id is not None


def _override_path(override: str | None) -> Path | None:
    return Path(override).expanduser() if override and override.strip() else None


def from_run_dir(
    label: str,
    run_dir: Path,
    run_id: str | None = None,
    per_sample_override: str | None = None,
) -> MetricSource:
    """Source for a downloaded run dir; ``error`` is set when it has no metrics."""
    payload, metrics_path, error = metric_service.load_metrics_result(run_dir)
    if payload is None:
        return MetricSource(
            label=label,
            payload={},
            per_sample=PerSampleLoad(),
            run_id=run_id,
            run_dir=run_dir,
            metrics_path=metrics_path,
            error=error,
        )
    return MetricSource(
        label=label,
        payload=payload,
        per_sample=metric_service.load_per_sample(
            run_dir, _override_path(per_sample_override)
        ),
        run_id=run_id,
        run_dir=run_dir,
        metrics_path=metrics_path,
    )


def from_metrics_path(
    label: str,
    metrics_path: str,
    per_sample_override: str | None = None,
) -> MetricSource:
    """Source for an arbitrary ``metrics.json`` path.

    The per-sample file is looked up beside it when no override is given —
    the evaluator always writes the two side by side.
    """
    path = Path(metrics_path).expanduser()
    if not path.is_file():
        return MetricSource(
            label=label,
            payload={},
            per_sample=PerSampleLoad(),
            origin=ORIGIN_PATH,
            metrics_path=path,
            error=f"file not found: {path}",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return MetricSource(
            label=label,
            payload={},
            per_sample=PerSampleLoad(),
            origin=ORIGIN_PATH,
            metrics_path=path,
            error=str(exc),
        )
    if not isinstance(payload, dict):
        return MetricSource(
            label=label,
            payload={},
            per_sample=PerSampleLoad(),
            origin=ORIGIN_PATH,
            metrics_path=path,
            error=f"expected a JSON object, got {type(payload).__name__}",
        )
    return MetricSource(
        label=label,
        payload=payload,
        per_sample=metric_service.load_per_sample(
            path.parent, _override_path(per_sample_override)
        ),
        origin=ORIGIN_PATH,
        metrics_path=path,
    )


def from_catalog_metrics(
    label: str,
    raw_metrics: object,
    per_sample_override: str | None = None,
) -> MetricSource:
    """Source for an ``evaluations`` row whose metrics blob lives in the DB.

    evaluate-preds payloads carry their per-sample records inline, so those
    need no companion file; the evaluator schema does, hence the override.
    """
    payload: dict[str, Any] | None = None
    error: str | None = None
    if isinstance(raw_metrics, dict):
        payload = raw_metrics
    elif isinstance(raw_metrics, str):
        try:
            decoded = json.loads(raw_metrics)
        except json.JSONDecodeError as exc:
            error = f"could not parse catalog metrics JSON: {exc}"
        else:
            if isinstance(decoded, dict):
                payload = decoded
            else:
                error = f"expected a JSON object, got {type(decoded).__name__}"
    else:
        error = f"unexpected metrics type: {type(raw_metrics).__name__}"

    if payload is None:
        return MetricSource(
            label=label,
            payload={},
            per_sample=PerSampleLoad(),
            origin=ORIGIN_CATALOG_EVAL,
            error=error,
        )

    override = _override_path(per_sample_override)
    if override is not None:
        per_sample = metric_service.load_per_sample(None, override)
    else:
        per_sample = _inline_per_sample(payload)
    return MetricSource(
        label=label,
        payload=payload,
        per_sample=per_sample,
        origin=ORIGIN_CATALOG_EVAL,
    )


def _inline_per_sample(payload: dict[str, Any]) -> PerSampleLoad:
    """Per-sample records embedded in the metrics payload itself, if any."""
    schema, records = metric_service.detect_per_sample_schema(payload.get("per_sample"))
    if not records:
        return PerSampleLoad(
            error="no per-sample records in this payload — add a "
            "per_sample_metrics.json by path"
        )
    return PerSampleLoad(records=records, schema=schema)


def payloads(sources: list[MetricSource]) -> dict[str, dict[str, Any]]:
    """``{label: metrics payload}`` for the sources that actually loaded."""
    return {s.label: s.payload for s in sources if s.payload}
