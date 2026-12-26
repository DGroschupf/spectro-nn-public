"""Training runs read API over the spectro_db catalog.

Serves the Analyze/Downloads pages with "runs"-shaped views of catalog rows.
The functions still accept a leading ``db_path`` argument (ignored — the
active workstation is resolved internally) from the era when these pages read
the DB file directly; the catalog is the only backend now.

A catalog "training run" is a model row; its ``output_dir`` is the run
directory derived from the checkpoint path (``checkpoint/../..``) so the
on-disk viewers keep working unchanged. Metric history comes from the model's
recorded per-epoch ``training_losses`` timeline; latest metrics come from the
model's metrics plus any linked evaluations.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from spectro_ui.services import catalog_service as cat

_OVERVIEW_COLUMNS = [
    "run_id",
    "name",
    "experiment",
    "experiment_id",
    "status",
    "start_time",
    "end_time",
    "output_dir",
    "model",
    "run_type",
    "phase",
    "phase_active",
    "artifact_uri",
]


def _ws() -> str:
    """Active workstation: the sidebar pick, else auto-detected."""
    return cat.active_workstation()


def _run_dir(workstation: str, model: dict[str, Any]) -> str:
    """Run directory for a model: the checkpoint's grandparent dir."""
    ckpt = cat.resolve_abs(
        workstation,
        model["checkpoint_workstation"],
        model["checkpoint_path_relative"],
    )
    return str(ckpt.parent.parent)


def _origin_run_dir(model: dict[str, Any]) -> str:
    """Run directory on the machine that recorded the checkpoint.

    Unlike :func:`_run_dir` this never swaps in the active workstation's copy,
    so a run trained on the cluster whose checkpoint was later synced to nuk
    still points the Downloads page at the cluster dir holding its inferences.
    """
    ckpt = cat.registry().resolve(
        model["checkpoint_workstation"], model["checkpoint_path_relative"]
    )
    return str(ckpt.parent.parent)


def _model_name(config_text: str | None) -> str:
    """Best-effort model name from the stored config JSON."""
    if not config_text:
        return ""
    try:
        cfg = json.loads(config_text)
    except (ValueError, TypeError):
        return ""
    model = cfg.get("model") if isinstance(cfg, dict) else None
    if isinstance(model, dict):
        return str(model.get("name", ""))
    return str(model) if model else ""


def runs_overview() -> pd.DataFrame:
    """Models as a runs table (the column set the Analyze pages expect)."""
    workstation = _ws()
    models = cat.open_catalog(workstation).list_models()
    if not models:
        return pd.DataFrame(columns=_OVERVIEW_COLUMNS)
    rows = []
    for m in models:
        rows.append(
            {
                "run_id": m["id"],
                "name": m.get("alias") or m["id"],
                "experiment": m["training_machine"],
                "experiment_id": m["training_machine"],
                "status": "FINISHED",
                "start_time": m.get("training_start_datetime"),
                "end_time": m.get("training_end_datetime"),
                "output_dir": _run_dir(workstation, m),
                "model": _model_name(m.get("config")),
                "run_type": "training",
                "phase": None,
                "phase_active": None,
                "artifact_uri": _origin_run_dir(m),
            }
        )
    df = pd.DataFrame(rows, columns=_OVERVIEW_COLUMNS)
    for col in ("start_time", "end_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _model(workstation: str, run_id: str) -> dict[str, Any] | None:
    from spectro_db.services.catalog import NotFoundError

    try:
        return cat.open_catalog(workstation).get_model(run_id)
    except NotFoundError:
        return None


def _all_metrics(workstation: str, run_id: str) -> dict[str, float]:
    """Model metrics merged with its latest evaluation's metrics."""
    model = _model(workstation, run_id)
    if model is None:
        return {}
    metrics: dict[str, float] = dict(model.get("metrics") or {})
    evals = cat.open_catalog(workstation).list_evaluations(model_ref=run_id)
    if evals:
        for k, v in (evals[0].get("metrics") or {}).items():
            if isinstance(v, (int, float)):
                metrics[k] = float(v)
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


def run_params(run_id: str) -> dict[str, str]:
    """Flatten the model's stored config into a string param dict."""
    model = _model(_ws(), run_id)
    if model is None or not model.get("config"):
        return {}
    try:
        cfg = json.loads(model["config"])
    except (ValueError, TypeError):
        return {}
    if not isinstance(cfg, dict):
        return {}
    return {str(k): str(v) for k, v in cfg.items()}


def list_metric_keys(run_id: str) -> list[str]:
    """Available metric keys for a run."""
    return sorted(_all_metrics(_ws(), run_id))


def latest_metrics_bulk(
    run_ids: list[str], keys: list[str] | None = None
) -> pd.DataFrame:
    """Long-form metrics ``[run_id, key, value]`` for several runs."""
    workstation = _ws()
    rows = []
    for run_id in run_ids:
        for k, v in _all_metrics(workstation, run_id).items():
            if keys is None or k in keys:
                rows.append({"run_id": run_id, "key": k, "value": v})
    return pd.DataFrame(rows, columns=["run_id", "key", "value"])


def metric_history(run_id: str, key: str) -> pd.DataFrame:
    """Per-step history of *key* from the model's training-loss timeline."""
    model = _model(_ws(), run_id)
    losses = (model or {}).get("training_losses") or []
    rows = [
        {"step": entry.get("step", i), "value": float(entry[key])}
        for i, entry in enumerate(losses)
        if isinstance(entry, dict) and isinstance(entry.get(key), (int, float))
    ]
    return pd.DataFrame(rows, columns=["step", "value"])


def has_test_metrics(run_id: str) -> bool:
    """True if the run has at least one linked evaluation."""
    return bool(cat.open_catalog(_ws()).list_evaluations(model_ref=run_id))
