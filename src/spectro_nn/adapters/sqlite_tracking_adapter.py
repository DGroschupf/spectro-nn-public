"""SQLite-backed tracking adapter satisfying ``TrackingPort``.

Accumulates the params/metrics/checkpoint logged during training and, on
``end_run``, registers (or refuses to overwrite) a model in the ``spectro_db``
catalog via :class:`SqliteCatalogAdapter`.

Metric-by-metric history is kept as a compact training-loss timeline. Image
logging is a no-op here — those artefacts live on disk in the run's
``output_dir``; the catalog stores only metadata + paths.

The run's row is held in memory until that one write, so the adapter first
saves it as :data:`PENDING_RECORD_NAME` in the run's ``output_dir`` and removes
the file once the row is in. A write that fails for good leaves the record
behind; the next run that registers from the same outputs folder writes it,
and ``scripts/register_finished_run.py`` uses it instead of rebuilding the row.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spectro_nn.ports.tracking_port import REGISTER_MODEL_TAG

if TYPE_CHECKING:
    import numpy as np

    from spectro_nn.ports.catalog_port import CatalogPort

logger = logging.getLogger(__name__)

_CHECKPOINT_SUFFIXES = (".pt", ".pth")

PENDING_RECORD_NAME = "catalog_pending.json"
"""The row a run has not yet written to the catalog, in its ``output_dir``.

A file left behind marks a finished run the catalog is missing.
"""

# The run's one catalog write happens at its very end, and losing it hides a
# finished model from the catalog and every sync. Lock contention with other
# jobs is transient, so it is retried: waits of 5, 10, 20 and 40 s.
_REGISTER_ATTEMPTS = 5
_REGISTER_FIRST_WAIT_S = 5.0
_LOCK_MESSAGES = ("locked", "locking protocol", "busy")


def _is_lock_error(exc: BaseException) -> bool:
    """A SQLite error that another writer's lock caused, worth retrying."""
    return isinstance(exc, sqlite3.OperationalError) and any(
        text in str(exc).lower() for text in _LOCK_MESSAGES
    )


def _utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _is_model_exists(exc: BaseException) -> bool:
    """The catalog already holds a row with this id.

    Matched by name so this module stays free of ``spectro_db`` imports
    (``sqlite_catalog_adapter`` is the one place that has them).
    """
    return type(exc).__name__ == "ModelExistsError"


def read_pending_record(path: Path) -> dict[str, Any]:
    """Load a :data:`PENDING_RECORD_NAME` file as ``register_trained_model`` kwargs."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    record["checkpoint_path"] = Path(record["checkpoint_path"])
    return record


def _write_pending_record(path: Path, record: dict[str, Any]) -> None:
    """Write *record* next to the run, replacing any older one in one step."""
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(json.dumps(record, default=str), encoding="utf-8")
    staging.replace(path)


class SqliteTrackingAdapter:
    """``TrackingPort`` implementation that records runs into the catalog.

    Args:
        catalog: Catalog port used to persist the model on ``end_run``.
        model_id: Identifier (and default alias) for the trained model.
        training_machine: Workstation that ran the training.
        allow_overwrite: Permit replacing an existing model of the same id.
        alias: Optional explicit alias; defaults to ``model_id``.
    """

    def __init__(
        self,
        catalog: CatalogPort,
        *,
        model_id: str,
        training_machine: str,
        allow_overwrite: bool = False,
        alias: str | None = None,
    ) -> None:
        self._catalog = catalog
        self._model_id = model_id
        self._machine = training_machine
        self._allow_overwrite = allow_overwrite
        self._alias = alias or model_id
        self._params: dict[str, Any] = {}
        self._metrics: dict[str, float] = {}
        self._losses: list[dict[str, Any]] = []
        self._checkpoint: Path | None = None
        self._started_at: str = _utcnow()
        self._run_output_dir: str | None = None
        self._register_model = True

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        """Begin accumulating a run; resets per-run buffers."""
        self._params, self._metrics, self._losses = {}, {}, []
        self._checkpoint = None
        self._started_at = _utcnow()
        run_tags = tags or {}
        self._run_output_dir = run_tags.get("output_dir")
        self._register_model = run_tags.get(REGISTER_MODEL_TAG, "true") != "false"

    def _effective_model_id(self) -> str:
        """Per-run catalog id, distinguishing runs that share one adapter.

        One adapter instance can serve several runs with the same base
        ``model_id`` but different ``output_dir``s (``.../trial_00001``).
        Derive a unique id from that dir's basename so such runs would register
        as distinct rows instead of overwriting one another. Normal runs
        (basename == base id) are unaffected.

        Search trials no longer reach registration at all (they clear
        :data:`REGISTER_MODEL_TAG`); this remains the safety net for any run
        that shares an adapter *and* opts back into registration.
        """
        if not self._run_output_dir:
            return self._model_id
        basename = Path(self._run_output_dir).name
        if not basename or basename == self._model_id:
            return self._model_id
        return f"{self._model_id}-{basename}"

    def set_tags(self, tags: dict[str, str]) -> None:
        """Fold run tags into the stored config snapshot."""
        self._params.update({f"tag.{k}": v for k, v in tags.items()})

    def log_params(self, params: dict[str, str | float | int | bool]) -> None:
        """Accumulate run parameters (become the model ``config`` snapshot)."""
        self._params.update(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Record latest metric values and append a timeline entry."""
        self._metrics.update(metrics)
        self._losses.append({"step": step, **metrics})

    def log_artifact(self, local_path: Path, artifact_path: str | None = None) -> None:
        """Capture the checkpoint path; ignore other artifacts."""
        path = Path(local_path)
        if path.suffix in _CHECKPOINT_SUFFIXES or artifact_path == "models":
            self._checkpoint = path

    def log_image(self, image: np.ndarray, artifact_file: str) -> None:
        """No-op: the catalog stores metadata only, not image artifacts."""

    def end_run(self) -> None:
        """Register the trained model from the accumulated run state.

        Registration is skipped for runs that opted out via
        :data:`REGISTER_MODEL_TAG` (search trials, metric-only post-training
        runs), and — with a warning — when no checkpoint was logged, so a run
        that crashes before saving does not create an empty model row.
        Tracking failures never propagate into the training loop.

        The row is saved to :data:`PENDING_RECORD_NAME` before it is written
        and the file removed afterwards, so a write that fails for good (or a
        job killed during it) loses nothing. After a successful write, rows
        other runs of the same outputs folder left pending are written too.
        """
        model_id = self._effective_model_id()
        if not self._register_model:
            # Expected for HPO trials and post-training val/test runs: they are
            # not finished models, so the catalog must not carry a row for
            # them. Debug, not warning — this is the designed path.
            logger.debug(
                "sqlite tracking: run '%s' opted out of model registration.",
                model_id,
            )
            return
        if self._checkpoint is None:
            logger.warning(
                "sqlite tracking: no checkpoint logged for '%s'; skipping "
                "model registration.",
                model_id,
            )
            return
        record = self._record(model_id, self._checkpoint)
        pending = self._save_pending(record)
        error = self._register_with_retry(record)
        if error is not None:
            later = (
                f"its row is kept in {pending} and written when the next run in "
                "this outputs folder registers, or now with"
                if pending is not None
                else "add it to the catalog with"
            )
            logger.warning(
                "sqlite tracking: failed to register model '%s': %s — the run "
                "itself is complete; %s scripts/register_finished_run.py %s",
                model_id,
                error,
                later,
                self._run_output_dir or "<output_dir>",
            )
            return
        logger.info("sqlite tracking: registered model '%s'.", model_id)
        if pending is None:
            return
        try:
            pending.unlink(missing_ok=True)
            self._register_left_behind(pending)
        except OSError as exc:
            logger.warning("sqlite tracking: pending-row cleanup failed: %s", exc)

    def _record(self, model_id: str, checkpoint: Path) -> dict[str, Any]:
        """The ``register_trained_model`` kwargs for the finished run."""
        return {
            "model_id": model_id,
            "checkpoint_path": checkpoint,
            "config_yaml": json.dumps(self._params, default=str),
            "training_machine": self._machine,
            "started_at": self._started_at,
            "ended_at": _utcnow(),
            "metrics": self._metrics or None,
            "training_losses": self._losses or None,
            "alias": self._alias if model_id == self._model_id else model_id,
            "allow_overwrite": self._allow_overwrite,
        }

    def _save_pending(self, record: dict[str, Any]) -> Path | None:
        """Save *record* in the run's output dir; ``None`` if that is impossible."""
        if not self._run_output_dir:
            return None
        path = Path(self._run_output_dir) / PENDING_RECORD_NAME
        try:
            _write_pending_record(path, record)
        except OSError as exc:
            logger.warning("sqlite tracking: could not save %s: %s", path, exc)
            return None
        return path

    def _register_with_retry(self, record: dict[str, Any]) -> Exception | None:
        """Write *record*, retrying lock errors; the final error, or ``None``."""
        error: Exception | None = None
        wait = _REGISTER_FIRST_WAIT_S
        for attempt in range(1, _REGISTER_ATTEMPTS + 1):
            try:
                self._catalog.register_trained_model(**record)
            except Exception as exc:  # noqa: BLE001 - never break training on logging
                error = exc
                if not _is_lock_error(exc) or attempt == _REGISTER_ATTEMPTS:
                    break
                logger.info(
                    "sqlite tracking: catalog locked registering '%s' (%s); "
                    "retry %d/%d in %.0f s.",
                    record["model_id"],
                    exc,
                    attempt,
                    _REGISTER_ATTEMPTS - 1,
                    wait,
                )
                time.sleep(wait)
                wait *= 2
            else:
                return None
        return error

    def _register_left_behind(self, own: Path) -> None:
        """Write the rows earlier runs of the same outputs folder left pending.

        Every run of a preset lands in ``<outputs>/<run name>/``, so the
        siblings of this run's dir are where a failed write sits.
        """
        for path in sorted(own.parent.parent.glob(f"*/{PENDING_RECORD_NAME}")):
            if path != own:
                self._register_pending_file(path)

    def _register_pending_file(self, path: Path) -> None:
        """Write one left-behind row and remove its file once the catalog has it.

        Only the machine that trained the run writes it: a run dir copied
        over from another workstation keeps its file for that machine. A row
        the catalog already has (registered by hand meanwhile) is dropped.
        """
        try:
            record = read_pending_record(path)
            if record.get("training_machine") != self._machine:
                return
            self._catalog.register_trained_model(**record)
        except Exception as exc:  # noqa: BLE001 - never break training on logging
            if not _is_model_exists(exc):
                logger.warning(
                    "sqlite tracking: %s left by an earlier run is still not in "
                    "the catalog: %s",
                    path,
                    exc,
                )
                return
            logger.info("sqlite tracking: %s is already in the catalog; removed.", path)
        else:
            logger.info(
                "sqlite tracking: registered model '%s' left pending by an "
                "earlier run (%s).",
                record["model_id"],
                path,
            )
        path.unlink(missing_ok=True)
