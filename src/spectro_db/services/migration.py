"""On-disk training-run importer for the ``spectro_db`` catalog.

Scans a tree of legacy training-run directories (an old ``data.output_dir``,
recognised by ``checkpoints/best_model.pt`` and/or a ``search_results.json``)
and registers each as a model plus its auxiliary evaluation, inference, and
hyperparameter-search records. Files are parsed directly off disk, keeping
``spectro_db`` torch-free.

The import is best-effort and idempotent: a run whose id already exists as a
model is skipped (never overwritten), and anything that cannot be mapped
cleanly is collected into the returned ``warnings`` list instead of aborting.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spectro_db.services.catalog import ModelExistsError, NotFoundError

if TYPE_CHECKING:
    from spectro_db.io.paths import WorkstationRegistry
    from spectro_db.services.catalog import Catalog


def _now_compact() -> str:
    """Return a compact UTC timestamp for migration naming (YYYYMMDDhhmmss)."""
    return datetime.now(UTC).strftime("%Y%m%d%H%M%S")


# A legacy run directory (an old ``data.output_dir``) is recognised by this
# checkpoint; its config and (optional) metrics sit alongside it.
_LEGACY_CHECKPOINT = ("checkpoints", "best_model.pt")
_LEGACY_CONFIG = ("checkpoints", "config.json")


def ingest_run_dir(
    catalog: Catalog,
    run_dir: Path,
    workstation: str,
    registry: WorkstationRegistry,
    *,
    dry_run: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, int]:
    """Register everything one legacy run directory holds, in one pass.

    Creates the model (``checkpoints/best_model.pt`` + ``config.json``), an
    evaluation from ``metrics.json``, an inference per ``<stem>_pred.npz`` and a
    search row from ``search_results.json`` (upserted by name). Auxiliary records
    are created only with a new model, so re-scanning is idempotent. See
    docs/spectro_db.md (Importing old run directories).

    Args:
        catalog: Target catalog.
        run_dir: A single legacy run directory.
        workstation: Workstation owning these paths.
        registry: Registry for absolute-to-relative path conversion.
        dry_run: Count what would be created without writing.
        warnings: List that human-readable warnings are appended to.

    Returns:
        Counts ``models_created``, ``evaluations_created``, ``inferences_created``
        and ``skipped``.
    """
    warnings = warnings if warnings is not None else []
    run_dir = Path(run_dir)
    counts = {
        "models_created": 0,
        "evaluations_created": 0,
        "inferences_created": 0,
        "hp_searches_created": 0,
        "skipped": 0,
    }

    search = _read_search_results(run_dir, warnings)
    if search is not None:
        counts["hp_searches_created"] = 1
        if not dry_run:
            catalog.register_hp_search(**search)

    if not run_dir.joinpath(*_LEGACY_CHECKPOINT).is_file():
        if search is None:
            warnings.append(
                f"{run_dir.name}: no checkpoints/best_model.pt and no "
                "search_results.json; nothing to ingest"
            )
        return counts

    model = _run_dir_to_model(run_dir, workstation, registry, warnings)
    _attach_config_path(model, run_dir, workstation, registry)
    metrics, metrics_split = _read_metrics_json(run_dir)
    preds = _find_prediction_npzs(run_dir, workstation, registry, warnings)

    if dry_run:
        counts["models_created"] = 1
        counts["evaluations_created"] = 1 if metrics else 0
        counts["inferences_created"] = len(preds)
        return counts

    try:
        catalog.register_model(**model)
        counts["models_created"] = 1
    except ModelExistsError:
        counts["skipped"] = 1
        return counts  # idempotent: skip aux records for an existing model

    _write_aux_records(
        catalog,
        model["id"],
        metrics,
        preds,
        workstation,
        run_dir,
        warnings,
        counts,
        metrics_split=metrics_split,
    )
    return counts


def _attach_config_path(
    model: dict,
    run_dir: Path,
    workstation: str,
    registry: WorkstationRegistry,
) -> None:
    """Store the config path so inference resolves its normalization sidecar."""
    config_path = run_dir.joinpath(*_LEGACY_CONFIG)
    if not config_path.is_file():
        return
    try:
        model["config_path_relative"] = registry.to_relative(workstation, config_path)
        model["config_workstation"] = workstation
    except Exception:  # noqa: BLE001 - outside base; text config already set
        pass


def _write_aux_records(
    catalog: Catalog,
    model_id: str,
    metrics: dict[str, float] | None,
    preds: list[tuple[str, str, str]],
    workstation: str,
    run_dir: Path,
    warnings: list[str],
    counts: dict[str, int],
    metrics_split: str | None = None,
) -> None:
    """Register the evaluation and inference rows for a newly created model."""
    if metrics:
        # Naming the split is not cosmetic: a val number and a test number are
        # not comparable, and the row is what the Compare page ranks on.
        split_note = f" ({metrics_split} split)" if metrics_split else ""
        catalog.register_evaluation(
            model_ref=model_id,
            metrics=metrics,
            notes=f"imported from run dir{split_note}",
        )
        counts["evaluations_created"] = 1
    for input_rel, output_rel, alias in preds:
        try:
            catalog.register_inference(
                model_ref=model_id,
                input_path_relative=input_rel,
                input_workstation=workstation,
                output_path_relative=output_rel,
                output_workstation=workstation,
                input_alias=alias,
                notes="imported from run dir",
            )
            counts["inferences_created"] += 1
        except NotFoundError as exc:  # model vanished mid-import; unlikely
            warnings.append(f"{run_dir.name}: inference skipped ({exc})")


def _find_prediction_npzs(
    run_dir: Path,
    workstation: str,
    registry: WorkstationRegistry,
    warnings: list[str],
) -> list[tuple[str, str, str]]:
    """Return ``(input_rel, output_rel, input_alias)`` per inference npz found.

    Two layouts are recognised:

    * **Current** (``spectro_nn.application.evaluator``) — evaluation writes
      self-contained files under ``checkpoints/evaluation/<split>/...``: each
      npz already holds a copy of the original input arrays plus an added
      ``inference`` array, so there is no separate sibling input file.
      Input and output both point at the same file.
    * **Legacy** — a standalone ``<stem>_pred.npz`` next to its ``<stem>.npz``
      input. Predictions with no locatable sibling input are reported as
      warnings and skipped, since an inference row needs an input path.
    """
    out: list[tuple[str, str, str]] = []
    seen: set[Path] = set()

    eval_root = run_dir / "checkpoints" / "evaluation"
    for f in sorted(eval_root.rglob("*.npz")):
        if not f.is_file():
            continue
        try:
            rel = registry.to_relative(workstation, f)
        except Exception:  # noqa: BLE001 - outside base; can't store portably
            warnings.append(
                f"{run_dir.name}: {f.name} outside workstation base; skipped"
            )
            continue
        out.append((rel, rel, f.stem))
        seen.add(f)

    suffix = "_pred.npz"
    for pred in sorted(run_dir.rglob(f"*{suffix}")):
        if not pred.is_file() or pred in seen:
            continue
        stem = pred.name[: -len(suffix)]
        input_npz = pred.with_name(f"{stem}.npz")
        if not input_npz.is_file():
            warnings.append(
                f"{run_dir.name}: prediction {pred.name} has no sibling "
                f"{stem}.npz input; inference not logged"
            )
            continue
        try:
            input_rel = registry.to_relative(workstation, input_npz)
            output_rel = registry.to_relative(workstation, pred)
        except Exception:  # noqa: BLE001 - outside base; can't store portably
            warnings.append(
                f"{run_dir.name}: {pred.name} outside workstation base; skipped"
            )
            continue
        out.append((input_rel, output_rel, stem))
    return out


def import_run_dirs(
    catalog: Catalog,
    root: Path,
    workstation: str,
    registry: WorkstationRegistry,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan *root* for legacy training-run directories and ingest each fully.

    A run directory is any folder containing ``checkpoints/best_model.pt``. Each
    is passed to :func:`ingest_run_dir`, so besides the model this also creates
    an evaluation (from ``metrics.json``) and inference rows (from
    ``*_pred.npz``). Existing models are skipped whole (never overwritten), which
    keeps re-scanning idempotent.

    Args:
        catalog: Target catalog.
        root: Directory tree to scan (e.g. ``.../outputs``).
        workstation: Workstation owning these paths.
        registry: Registry for absolute->relative conversion.
        dry_run: When ``True``, scan and report without writing.

    Returns:
        Report dict: ``runs_found``, ``models_created``, ``evaluations_created``,
        ``inferences_created``, ``skipped``, ``warnings``.
    """
    root = Path(root)
    if not root.is_dir():
        return {
            "runs_found": 0,
            "models_created": 0,
            "evaluations_created": 0,
            "inferences_created": 0,
            "hp_searches_created": 0,
            "skipped": 0,
            "warnings": [f"root not found: {root}"],
        }

    warnings: list[str] = []
    runs_found = 0
    totals = {
        "models_created": 0,
        "evaluations_created": 0,
        "inferences_created": 0,
        "hp_searches_created": 0,
        "skipped": 0,
    }

    for run_dir in _iter_legacy_run_dirs(root):
        runs_found += 1
        try:
            counts = ingest_run_dir(
                catalog,
                run_dir,
                workstation,
                registry,
                dry_run=dry_run,
                warnings=warnings,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            # sqlite3.Error included deliberately: one malformed run used to
            # abort the whole bulk scan after a partial commit. A per-run
            # failure belongs in warnings like every other, so the remaining
            # runs still import and record_migration still runs.
            warnings.append(f"{run_dir.name}: failed to read ({exc})")
            continue
        for key, value in counts.items():
            totals[key] += value

    if not dry_run:
        catalog.record_migration(
            name=f"runs_import_{_now_compact()}",
            source=str(root),
            records_created=totals["models_created"],
            warnings=warnings or None,
        )

    return {"runs_found": runs_found, **totals, "warnings": warnings}


def _iter_legacy_run_dirs(root: Path) -> list[Path]:
    """Find ingestable directories under *root*.

    A directory qualifies with a legacy best-model checkpoint and/or a
    ``search_results.json`` (search base dirs keep no checkpoints — trial
    artifacts are deleted at trial end).
    """
    ckpt_name = _LEGACY_CHECKPOINT[-1]
    run_dirs: list[Path] = []
    for checkpoint in sorted(root.rglob(ckpt_name)):
        # checkpoint == <run_dir>/checkpoints/best_model.pt
        if checkpoint.parent.name == _LEGACY_CHECKPOINT[0] and checkpoint.is_file():
            run_dirs.append(checkpoint.parent.parent)
    for summary in sorted(root.rglob("search_results.json")):
        if summary.is_file() and summary.parent not in run_dirs:
            run_dirs.append(summary.parent)
    return run_dirs


def _run_dir_to_model(
    run_dir: Path,
    workstation: str,
    registry: WorkstationRegistry,
    warnings: list[str],
) -> dict[str, Any]:
    """Map a legacy run directory to ``Catalog.register_model`` kwargs."""
    checkpoint = run_dir.joinpath(*_LEGACY_CHECKPOINT)
    config_path = run_dir.joinpath(*_LEGACY_CONFIG)
    config_text = (
        config_path.read_text(encoding="utf-8") if config_path.is_file() else "{}"
    )
    if not config_path.is_file():
        warnings.append(f"{run_dir.name}: no config.json; stored empty config")

    try:
        checkpoint_rel = registry.to_relative(workstation, checkpoint)
    except Exception:  # noqa: BLE001 - outside base; keep absolute path
        checkpoint_rel = str(checkpoint)
        warnings.append(f"{run_dir.name}: checkpoint outside base; stored absolute")

    return {
        "id": run_dir.name,
        "checkpoint_path_relative": checkpoint_rel,
        "checkpoint_workstation": workstation,
        "config": config_text,
        "training_machine": workstation,
        "training_start_datetime": _mtime_iso(checkpoint),
        "metrics": _read_metrics_json(run_dir)[0],
        "notes": "imported from legacy run dir",
    }


def _read_search_results(run_dir: Path, warnings: list[str]) -> dict[str, Any] | None:
    """Map a run dir's ``search_results.json`` to ``register_hp_search`` kwargs.

    ``spectro optimize`` writes this summary (study name, best trial and the
    full completed-trial ranking) at search end. Returns ``None`` when the file
    is absent; a malformed file is reported as a warning instead of aborting.
    """
    path = run_dir / "search_results.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        warnings.append(f"{run_dir.name}: unreadable search_results.json ({exc})")
        return None
    if not isinstance(data, dict):
        warnings.append(f"{run_dir.name}: search_results.json is not an object")
        return None
    ranking = data.get("ranking") if isinstance(data.get("ranking"), list) else []
    best_trial = ranking[0] if ranking else {}
    weights = data.get("objective_weights")
    # A Pareto study's best_value is a LIST of objectives. The column is REAL,
    # so binding the list raised sqlite3.ProgrammingError mid-scan — and
    # import_run_dirs catches only (OSError, ValueError), so the whole bulk
    # import aborted after a partial commit, with record_migration never
    # reaching the log. Four shipped configs set multi_objective: true.
    # Collapse it the same way the live path does (optimizer.py:477).
    multi = bool(data.get("multi_objective"))
    best_value = data.get("best_value")
    if isinstance(best_value, list):
        best_value = sum(best_value) if best_value else None
        multi = True
    return {
        "search_name": str(data.get("study_name") or run_dir.name),
        "search_config": json.dumps({"objective_weights": weights}),
        "objective_metric": (
            "Pareto[recovery_penalty, denoise_penalty] (minimize)"
            if multi
            else "weighted recovery + denoise penalty (minimize)"
        ),
        "n_trials": data.get("n_trials"),
        "best_trial_id": best_trial.get("number"),
        "best_params": data.get("best_params") or None,
        "best_value": best_value,
        "trials_metadata": ranking or None,
        "notes": "imported from search_results.json",
    }


def _number(value: object) -> float | None:
    """*value* as a float when it is a real number; ``None`` otherwise.

    ``isinstance(x, (int, float))`` is True for bools, which would silently
    import a flag as 1.0 alongside the measurements.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _flatten_metrics_payload(data: dict[str, Any]) -> dict[str, float]:
    """Flat ``{name: value}`` from one evaluator ``metrics.json`` payload.

    The evaluator writes exactly three scalars at the top level -- ssim, dice
    and vaa (evaluator._write_metrics_json). Everything this project actually
    optimises sits one or two levels down: every recovery coefficient, NMAE,
    CNR and per-organ number is inside ``output_metrics_mean`` or
    ``organ_metrics``. Keeping only the top-level scalars left an imported run
    with three numbers in the catalog while a live-registered one carried the
    whole payload, so the Compare page could not rank imported models on RC --
    the metric the whole pipeline exists to improve.

    Flat, not nested, because the Catalog page renders a model's metrics as a
    two-column ``metric | value`` table (frontend/pages/catalog.py:101).
    Organ numbers become ``{organ}_{metric}`` (``kidney_rc``, ``body_nmae``),
    which is the naming ObjectiveWeightsConfig already uses. Only the
    prediction's own value is taken from each organ block; the ``input`` and
    ``delta`` columns describe the baseline, not the model.
    """
    flat = _scalar_entries(data)
    means = data.get("output_metrics_mean")
    if isinstance(means, dict):
        flat.update(_scalar_entries(means))
    organs = data.get("organ_metrics")
    if isinstance(organs, dict):
        flat.update(_organ_entries(organs))
    return flat


def _scalar_entries(mapping: dict[str, Any]) -> dict[str, float]:
    """The entries of ``mapping`` whose values are numbers."""
    out: dict[str, float] = {}
    for key, value in mapping.items():
        number = _number(value)
        if number is not None:
            out[str(key)] = number
    return out


def _organ_entries(organs: dict[str, Any]) -> dict[str, float]:
    """``{organ}_{metric}`` -> the prediction's own value, per organ block."""
    out: dict[str, float] = {}
    for organ, metrics in organs.items():
        if not isinstance(metrics, dict):
            continue
        for metric, sources in metrics.items():
            raw = sources.get("output") if isinstance(sources, dict) else sources
            number = _number(raw)
            if number is not None:
                out[f"{organ}_{metric}"] = number
    return out


def _read_metrics_json(run_dir: Path) -> tuple[dict[str, float] | None, str | None]:
    """``(flat metrics, split name)`` from a sibling ``metrics.json``, if any.

    Checks the modern evaluator layout (``checkpoints/evaluation/<split>/
    metrics.json``) before falling back to older flat layouts.

    Prefers ``val`` over ``test``. It was the other way round, which is the
    same leak configs/hydra/base.yaml had: the catalog's numbers are what the
    Compare page ranks models on, so importing a milestone run that scored
    both splits put its held-out test metrics in front of every architecture
    and loss decision made afterwards. The test split is only read when a run
    has nothing else.
    """
    eval_root = run_dir / "checkpoints" / "evaluation"
    split_dirs = sorted(
        (p for p in eval_root.glob("*") if p.is_dir()),
        key=lambda p: (p.name != "val", p.name == "test", p.name),
    )
    candidates: list[tuple[Path, str | None]] = [
        (d / "metrics.json", d.name) for d in split_dirs
    ]
    candidates += [(run_dir / "metrics.json", None)]
    candidates += [(run_dir / "checkpoints" / "metrics.json", None)]
    for candidate, split in candidates:
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None, None
            if isinstance(data, dict):
                flat = _flatten_metrics_payload(data)
                label = split or str(data.get("split") or "") or None
                return (flat or None), (label if flat else None)
    return None, None


def _mtime_iso(path: Path) -> str:
    """Return the file's modification time as an ISO-8601 UTC string."""
    return (
        datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        .replace(microsecond=0)
        .isoformat()
    )
