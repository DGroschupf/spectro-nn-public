"""Catalog service: typed CRUD over the spectro_db tables.

Wraps a single SQLite connection and exposes the domain operations the CLI,
the tracking bridge, and the sync engine build on. JSON columns (config,
metrics, tags, ...) are (de)serialised transparently. All write paths stamp
``updated_at`` / ``updated_machine`` so the diff-based sync can resolve
conflicts deterministically.

Overwrite protection (spec requirement): :meth:`Catalog.register_model`
refuses to replace an existing model unless the caller passes ``force=True``
or the stored row has ``allow_overwrite=1``.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

# Model ids minted per hyperparameter-search trial by older versions of the
# tracking adapter: '<search-name>-trial_00042'. Anchored at the end so only
# the generated suffix matches.
_HPO_TRIAL_ID_RE = re.compile(r"-trial_\d+$")

# Columns stored as JSON text, keyed by table, decoded on read.
_JSON_COLUMNS: dict[str, frozenset[str]] = {
    "models": frozenset({"metrics", "training_losses", "tags"}),
    "inferences": frozenset({"config_used", "metrics", "tags"}),
    "evaluations": frozenset({"eval_config", "metrics", "evaled_files"}),
    "salience_maps": frozenset({"params", "tags"}),
    "hyperparameter_searches": frozenset({"best_params", "trials_metadata"}),
    "npz_datasets": frozenset({"metadata"}),
    "jobs": frozenset({"overrides"}),
}


class CatalogError(RuntimeError):
    """Base class for catalog domain errors."""


class ModelExistsError(CatalogError):
    """Raised when registering over an existing model without permission."""


class NotFoundError(CatalogError):
    """Raised when a referenced model / inference / dataset does not exist."""


class DuplicateDatasetError(CatalogError):
    """Raised when an NPZ registration would duplicate or overlap another one."""


def normalize_relative_path(path_relative: str) -> str:
    r"""Normalise a stored catalog path so equal files compare equal.

    Collapses ``./`` segments and duplicate separators and rewrites Windows
    separators, so ``./a//b.npz`` and ``a\b.npz`` both become ``a/b.npz`` and
    the duplicate check cannot be bypassed by spelling the same file two ways.

    Args:
        path_relative: Workstation-relative path as supplied by the caller.

    Returns:
        The POSIX-style normalised path.

    Raises:
        CatalogError: If the path is absolute or escapes the workstation base
            via ``..``, since neither can be resolved on another machine.
    """
    raw = str(path_relative).replace("\\", "/").strip()
    if not raw:
        msg = "Dataset path is empty."
        raise CatalogError(msg)
    pure = PurePosixPath(raw)
    if pure.is_absolute():
        msg = (
            f"Dataset path '{path_relative}' is absolute; the catalog stores "
            f"workstation-relative paths only."
        )
        raise CatalogError(msg)
    parts = [p for p in pure.parts if p != "."]
    if ".." in parts:
        msg = (
            f"Dataset path '{path_relative}' escapes the workstation base "
            f"directory via '..'."
        )
        raise CatalogError(msg)
    return str(PurePosixPath(*parts))


def _paths_overlap(a: str, b: str) -> bool:
    """Return ``True`` if two normalised paths address overlapping storage.

    Overlap means identical, or one nested inside the other — the latter
    catches registering a directory dataset and a file inside it as two
    separate rows, which would silently train on the same data twice.
    """
    pa, pb = PurePosixPath(a), PurePosixPath(b)
    return pa == pb or pa.is_relative_to(pb) or pb.is_relative_to(pa)


def utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds precision)."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def new_id() -> str:
    """Return a fresh 32-char hex identifier."""
    return uuid.uuid4().hex


class Catalog:
    """Domain CRUD facade over the catalog connection.

    Args:
        conn: Open connection (see :func:`spectro_db.io.store.connect`).
        machine: Name of the workstation running this process; stamped into
            ``updated_machine`` and the ``*_machine`` provenance columns.
    """

    def __init__(self, conn: sqlite3.Connection, machine: str) -> None:
        self._conn = conn
        self._machine = machine

    def close(self) -> None:
        """Close the underlying connection.

        Callers that open a :class:`Catalog` for a bulk loop (many writes in
        one pass) must call this when done — each open connection holds a
        file descriptor (plus WAL/SHM handles) that isn't released until
        garbage collection otherwise, and a big loop can exhaust the process
        fd limit before that happens.
        """
        self._conn.close()

    # -- models -----------------------------------------------------------

    def register_model(
        self,
        *,
        id: str,
        checkpoint_path_relative: str,
        checkpoint_workstation: str,
        config: str,
        training_machine: str,
        training_start_datetime: str,
        alias: str | None = None,
        config_path_relative: str | None = None,
        config_workstation: str | None = None,
        training_end_datetime: str | None = None,
        metrics: dict[str, float] | None = None,
        training_losses: object | None = None,
        training_duration_seconds: int | None = None,
        allow_overwrite: bool = False,
        tags: list[str] | None = None,
        notes: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Insert a model row, refusing silent overwrites.

        If a model with ``id`` already exists, the write only proceeds when
        ``force`` is ``True`` or the existing row has ``allow_overwrite=1``;
        otherwise :class:`ModelExistsError` is raised.

        Returns:
            The stored row as a decoded dict.
        """
        existing = self._conn.execute(
            "SELECT allow_overwrite, created_at FROM models WHERE id = ?", (id,)
        ).fetchone()
        if existing is not None and not (force or bool(existing["allow_overwrite"])):
            msg = (
                f"Model '{id}' already exists and allow_overwrite is false. "
                f"Pass force=True (CLI: --force) or set allow_overwrite to replace it."
            )
            raise ModelExistsError(msg)

        now = utcnow()
        created = existing["created_at"] if existing is not None else now
        row = {
            "id": id,
            "alias": alias,
            "checkpoint_path_relative": checkpoint_path_relative,
            "checkpoint_workstation": checkpoint_workstation,
            "config_path_relative": config_path_relative,
            "config_workstation": config_workstation,
            "config": config,
            "training_start_datetime": training_start_datetime,
            "training_end_datetime": training_end_datetime,
            "training_machine": training_machine,
            "metrics": _dumps(metrics),
            "training_losses": _dumps(training_losses),
            "training_duration_seconds": training_duration_seconds,
            "allow_overwrite": int(allow_overwrite),
            "tags": _dumps(tags),
            "notes": notes,
            "created_at": created,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("models", row)
        return self.get_model(id)

    def get_model(self, ref: str) -> dict[str, Any]:
        """Fetch a live model by id or alias. Raises :class:`NotFoundError`."""
        row = self._conn.execute(
            "SELECT * FROM models WHERE (id = ? OR alias = ?) AND deleted_at IS NULL",
            (ref, ref),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No model with id or alias '{ref}'.")
        return _decode("models", row)

    def list_models(
        self, *, machine: str | None = None, tag: str | None = None
    ) -> list[dict[str, Any]]:
        """List live models, optionally filtered by training machine and/or tag."""
        rows = self._conn.execute(
            "SELECT * FROM models WHERE deleted_at IS NULL "
            "ORDER BY training_start_datetime DESC"
        ).fetchall()
        models = [_decode("models", r) for r in rows]
        if machine is not None:
            models = [m for m in models if m["training_machine"] == machine]
        if tag is not None:
            models = [m for m in models if tag in (m.get("tags") or [])]
        return models

    def set_alias(self, ref: str, alias: str) -> dict[str, Any]:
        """Assign or change a model's alias (must be globally unique)."""
        model = self.get_model(ref)
        self._touch("models", model["id"], {"alias": alias})
        return self.get_model(model["id"])

    def update_tags(
        self, ref: str, *, add: list[str] | None = None, remove: list[str] | None = None
    ) -> dict[str, Any]:
        """Add and/or remove tags on a model, preserving order and uniqueness."""
        model = self.get_model(ref)
        tags = list(model.get("tags") or [])
        for t in remove or []:
            if t in tags:
                tags.remove(t)
        for t in add or []:
            if t not in tags:
                tags.append(t)
        self._touch("models", model["id"], {"tags": _dumps(tags)})
        return self.get_model(model["id"])

    def delete_model(self, ref: str) -> str:
        """Soft-delete a model and cascade its inferences/evaluations/salience.

        Soft deletes (set ``deleted_at``) so the deletion replicates during
        sync. FK cascade can't be used because rows are retained as tombstones,
        so children are tombstoned explicitly.

        Returns:
            The deleted model's id.
        """
        model = self.get_model(ref)
        model_id = model["id"]
        now = utcnow()
        for table, where in (
            ("evaluations", "model_id = ?"),
            ("salience_maps", "model_id = ?"),
            ("inferences", "model_id = ?"),
            ("models", "id = ?"),
        ):
            self._conn.execute(
                f"UPDATE {table} SET deleted_at = ?, updated_at = ?, "
                f"updated_machine = ? WHERE {where} AND deleted_at IS NULL",
                (now, now, self._machine, model_id),
            )
        self._log("DELETE", "models", model_id)
        self._conn.commit()
        return model_id

    def purge_hpo_trial_models(self, *, dry_run: bool = False) -> list[str]:
        """Remove model rows that are hyperparameter-search trials.

        Until the tracking adapter learned to opt trials out of registration,
        every trial of a search registered its own model row (ids of the form
        ``<search-name>-trial_00042``) whose checkpoint the optimizer deleted
        immediately afterwards. The catalog holds finished models, so those
        rows are cleaned out here; new searches no longer create them.

        Args:
            dry_run: Only report which rows would be removed.

        Returns:
            The affected model ids, oldest first.
        """
        rows = self._conn.execute(
            "SELECT id FROM models WHERE deleted_at IS NULL "
            "ORDER BY training_start_datetime"
        ).fetchall()
        # Matched in Python rather than with LIKE: SQL patterns cannot express
        # "digits to the end", so a legitimately named model such as
        # 'unet-trial_run_v2' would be caught by any LIKE broad enough.
        trial_ids = [r["id"] for r in rows if _HPO_TRIAL_ID_RE.search(r["id"])]
        if not dry_run:
            for model_id in trial_ids:
                self.delete_model(model_id)
        return trial_ids

    def delete_inference(self, inference_id: str) -> str:
        """Soft-delete an inference and cascade-tombstone its evaluations."""
        now = utcnow()
        for table, where in (
            ("evaluations", "inference_id = ?"),
            ("inferences", "id = ?"),
        ):
            self._conn.execute(
                f"UPDATE {table} SET deleted_at = ?, updated_at = ?, "
                f"updated_machine = ? WHERE {where} AND deleted_at IS NULL",
                (now, now, self._machine, inference_id),
            )
        self._log("DELETE", "inferences", inference_id)
        self._conn.commit()
        return inference_id

    # -- npz datasets -----------------------------------------------------

    def register_npz(
        self,
        *,
        alias: str,
        path_relative: str,
        workstation: str,
        metadata: dict[str, Any] | None = None,
        notes: str | None = None,
        pseudonym: str | None = None,
        patient_key: str | None = None,
        timepoint_label: str | None = None,
        hours_post_injection: float | None = None,
        source_artifact_id: str | None = None,
        npz_schema_version: int | None = None,
        real_data: bool | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Register an NPZ file under a unique alias for quick inference input.

        One live row per physical file: registering a path that another live
        alias already owns — or that is nested inside one — raises rather than
        creating a second handle on the same data. Re-registering the *same*
        alias and path is idempotent and refreshes the provenance columns.

        Args:
            alias: Unique handle used by ``spectro infer --input <alias>``.
            path_relative: Workstation-relative path to the ``.npz``.
            workstation: Name of the workstation holding the file.
            metadata: Free-form JSON metadata.
            notes: Human notes.
            pseudonym: Timepoint-scoped spectro partition key
                (e.g. ``"patient-001_t24"``) the archive was built from.
            patient_key: Patient-level pseudonym base (e.g. ``"patient-001"``).
            timepoint_label: Canonical timepoint label (e.g. ``"t24"``).
            hours_post_injection: Post-injection delay of the acquisition.
            source_artifact_id: ``artifacts.id`` of the producing spectro
                ``network_prep`` artifact.
            npz_schema_version: Value of the archive's ``schema_version`` key.
            real_data: ``True`` for inference-only patient data, ``False`` for
                simulated data carrying a ground-truth target.
            force: Re-point an existing alias at a different path. Never
                bypasses the overlap check against *other* aliases.

        Returns:
            The stored row as a decoded dict.

        Raises:
            DuplicateDatasetError: If the path is already covered by another
                live alias, or the alias would move without ``force``.
        """
        rel = normalize_relative_path(path_relative)
        now = utcnow()
        existing = self._conn.execute(
            "SELECT id, created_at, path_relative FROM npz_datasets "
            "WHERE alias = ? AND deleted_at IS NULL",
            (alias,),
        ).fetchone()
        if existing is not None and existing["path_relative"] != rel and not force:
            msg = (
                f"Alias '{alias}' already points at "
                f"'{existing['path_relative']}'; refusing to re-point it at "
                f"'{rel}'. Pass force=True (CLI: --force) to move it, or pick "
                f"a new alias."
            )
            raise DuplicateDatasetError(msg)
        self._assert_path_free(
            workstation=workstation,
            path_relative=rel,
            own_id=existing["id"] if existing else None,
        )
        row = {
            "id": existing["id"] if existing else new_id(),
            "alias": alias,
            "path_relative": rel,
            "workstation": workstation,
            "registered_datetime": now,
            "registered_machine": self._machine,
            "metadata": _dumps(metadata),
            "notes": notes,
            "pseudonym": pseudonym,
            "patient_key": patient_key,
            "timepoint_label": timepoint_label,
            "hours_post_injection": hours_post_injection,
            "source_artifact_id": source_artifact_id,
            "npz_schema_version": npz_schema_version,
            "real_data": None if real_data is None else int(real_data),
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("npz_datasets", row)
        return self.get_npz(alias)

    def _assert_path_free(
        self, *, workstation: str, path_relative: str, own_id: str | None
    ) -> None:
        """Raise if another live dataset on *workstation* overlaps *path_relative*."""
        rows = self._conn.execute(
            "SELECT id, alias, path_relative FROM npz_datasets "
            "WHERE workstation = ? AND deleted_at IS NULL",
            (workstation,),
        ).fetchall()
        for row in rows:
            if row["id"] == own_id:
                continue
            if _paths_overlap(path_relative, row["path_relative"]):
                msg = (
                    f"Dataset path '{workstation}:{path_relative}' overlaps "
                    f"alias '{row['alias']}' at '{row['path_relative']}'. "
                    f"Each NPZ may be registered once — reuse that alias, or "
                    f"delete it first with delete_npz()."
                )
                raise DuplicateDatasetError(msg)

    def get_npz(self, ref: str) -> dict[str, Any]:
        """Fetch an NPZ dataset by alias or id. Raises :class:`NotFoundError`."""
        row = self._conn.execute(
            "SELECT * FROM npz_datasets WHERE (alias = ? OR id = ?) "
            "AND deleted_at IS NULL",
            (ref, ref),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No NPZ dataset with alias or id '{ref}'.")
        return _decode("npz_datasets", row)

    def list_npz(
        self,
        *,
        workstation: str | None = None,
        patient_key: str | None = None,
        pseudonym: str | None = None,
        timepoint_labels: list[str] | None = None,
        real_data: bool | None = None,
    ) -> list[dict[str, Any]]:
        """List registered NPZ datasets, filtered by provenance.

        Args:
            workstation: Restrict to datasets stored on this workstation.
            patient_key: Restrict to one patient (pseudonym base).
            pseudonym: Restrict to one patient *timepoint* partition.
            timepoint_labels: Keep only these labels (e.g. ``["t24", "t72"]``);
                datasets with no recorded label are excluded when set.
            real_data: ``True`` for inference-only patient datasets, ``False``
                for simulated ones. ``None`` keeps both.

        Returns:
            Matching rows, newest registration first.
        """
        rows = self._conn.execute(
            "SELECT * FROM npz_datasets WHERE deleted_at IS NULL "
            "ORDER BY registered_datetime DESC"
        ).fetchall()
        items = [_decode("npz_datasets", r) for r in rows]
        if workstation is not None:
            items = [i for i in items if i["workstation"] == workstation]
        if patient_key is not None:
            items = [i for i in items if i["patient_key"] == patient_key]
        if pseudonym is not None:
            items = [i for i in items if i["pseudonym"] == pseudonym]
        if timepoint_labels is not None:
            wanted = set(timepoint_labels)
            items = [i for i in items if i["timepoint_label"] in wanted]
        if real_data is not None:
            items = [i for i in items if bool(i["real_data"]) is real_data]
        return items

    def list_npz_patients(self) -> list[str]:
        """Return the distinct patient keys that have live NPZ datasets."""
        rows = self._conn.execute(
            "SELECT DISTINCT patient_key FROM npz_datasets "
            "WHERE deleted_at IS NULL AND patient_key IS NOT NULL "
            "ORDER BY patient_key"
        ).fetchall()
        return [str(r["patient_key"]) for r in rows]

    def delete_npz(self, ref: str) -> str:
        """Soft-delete an NPZ dataset by alias or id."""
        npz = self.get_npz(ref)
        now = utcnow()
        self._conn.execute(
            "UPDATE npz_datasets SET deleted_at = ?, updated_at = ?, "
            "updated_machine = ? WHERE id = ? AND deleted_at IS NULL",
            (now, now, self._machine, npz["id"]),
        )
        self._log("DELETE", "npz_datasets", npz["id"])
        self._conn.commit()
        return npz["id"]

    # -- inferences -------------------------------------------------------

    def register_inference(
        self,
        *,
        model_ref: str,
        input_path_relative: str,
        input_workstation: str,
        output_path_relative: str,
        output_workstation: str,
        input_alias: str | None = None,
        inference_duration_seconds: int | None = None,
        config_used: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Log an inference run linked to an existing model."""
        model = self.get_model(model_ref)
        now = utcnow()
        row = {
            "id": new_id(),
            "model_id": model["id"],
            "input_path_relative": input_path_relative,
            "input_workstation": input_workstation,
            "input_alias": input_alias,
            "output_path_relative": output_path_relative,
            "output_workstation": output_workstation,
            "inference_datetime": now,
            "inference_machine": self._machine,
            "inference_duration_seconds": inference_duration_seconds,
            "config_used": _dumps(config_used),
            "metrics": _dumps(metrics),
            "tags": _dumps(tags),
            "notes": notes,
            "created_at": now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("inferences", row)
        return _decode(
            "inferences",
            self._conn.execute(
                "SELECT * FROM inferences WHERE id = ?", (row["id"],)
            ).fetchone(),
        )

    def list_inferences(
        self, *, model_ref: str | None = None, machine: str | None = None
    ) -> list[dict[str, Any]]:
        """List inferences, optionally filtered by model and/or machine."""
        rows = self._conn.execute(
            "SELECT * FROM inferences WHERE deleted_at IS NULL "
            "ORDER BY inference_datetime DESC"
        ).fetchall()
        items = [_decode("inferences", r) for r in rows]
        if model_ref is not None:
            model_id = self.get_model(model_ref)["id"]
            items = [i for i in items if i["model_id"] == model_id]
        if machine is not None:
            items = [i for i in items if i["inference_machine"] == machine]
        return items

    # -- evaluations ------------------------------------------------------

    def register_evaluation(
        self,
        *,
        model_ref: str,
        metrics: dict[str, float],
        inference_id: str | None = None,
        eval_config: dict[str, Any] | None = None,
        evaled_files: list[dict[str, Any]] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Log an evaluation linked to a model (and optionally an inference)."""
        model = self.get_model(model_ref)
        now = utcnow()
        row = {
            "id": new_id(),
            "model_id": model["id"],
            "inference_id": inference_id,
            "evaluation_datetime": now,
            "evaluation_machine": self._machine,
            "eval_config": _dumps(eval_config),
            "metrics": _dumps(metrics),
            "evaled_files": _dumps(evaled_files),
            "notes": notes,
            "created_at": now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("evaluations", row)
        return _decode(
            "evaluations",
            self._conn.execute(
                "SELECT * FROM evaluations WHERE id = ?", (row["id"],)
            ).fetchone(),
        )

    def list_evaluations(self, *, model_ref: str | None = None) -> list[dict[str, Any]]:
        """List evaluations, optionally filtered by model."""
        rows = self._conn.execute(
            "SELECT * FROM evaluations WHERE deleted_at IS NULL "
            "ORDER BY evaluation_datetime DESC"
        ).fetchall()
        items = [_decode("evaluations", r) for r in rows]
        if model_ref is not None:
            model_id = self.get_model(model_ref)["id"]
            items = [e for e in items if e["model_id"] == model_id]
        return items

    def delete_evaluation(self, evaluation_id: str) -> str:
        """Soft-delete a single evaluation (no cascade — it's a leaf record)."""
        now = utcnow()
        cur = self._conn.execute(
            "UPDATE evaluations SET deleted_at = ?, updated_at = ?, "
            "updated_machine = ? WHERE id = ? AND deleted_at IS NULL",
            (now, now, self._machine, evaluation_id),
        )
        if cur.rowcount == 0:
            raise NotFoundError(f"No evaluation with id '{evaluation_id}'.")
        self._log("DELETE", "evaluations", evaluation_id)
        self._conn.commit()
        return evaluation_id

    # -- salience maps ----------------------------------------------------

    def register_salience(
        self,
        *,
        model_ref: str,
        input_path_relative: str,
        input_workstation: str,
        map_path_relative: str,
        map_workstation: str,
        target: str,
        method: str,
        overlay_path_relative: str | None = None,
        input_alias: str | None = None,
        samples: int | None = None,
        noise: float | None = None,
        params: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Log a salience mapping (``*_salience.npz`` + overlay) for a model.

        Re-running the same model/input/target/method combination replaces the
        existing row rather than piling up duplicates: ``spectro salience``
        overwrites the output files in place, so a second row would point at
        the same artefact.
        """
        model = self.get_model(model_ref)
        now = utcnow()
        existing = self._conn.execute(
            "SELECT id, created_at FROM salience_maps WHERE model_id = ? "
            "AND map_path_relative = ? AND map_workstation = ? AND target = ? "
            "AND method = ?",
            (model["id"], map_path_relative, map_workstation, target, method),
        ).fetchone()
        row = {
            "id": existing["id"] if existing else new_id(),
            "model_id": model["id"],
            "input_path_relative": input_path_relative,
            "input_workstation": input_workstation,
            "input_alias": input_alias,
            "map_path_relative": map_path_relative,
            "map_workstation": map_workstation,
            "overlay_path_relative": overlay_path_relative,
            "target": target,
            "method": method,
            "samples": samples,
            "noise": noise,
            "salience_datetime": now,
            "salience_machine": self._machine,
            "params": _dumps(params),
            "tags": _dumps(tags),
            "notes": notes,
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("salience_maps", row)
        return self.get_salience(row["id"])

    def get_salience(self, salience_id: str) -> dict[str, Any]:
        """Fetch a live salience map by id. Raises :class:`NotFoundError`."""
        row = self._conn.execute(
            "SELECT * FROM salience_maps WHERE id = ? AND deleted_at IS NULL",
            (salience_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No salience map with id '{salience_id}'.")
        return _decode("salience_maps", row)

    def list_salience(
        self,
        *,
        model_ref: str | None = None,
        machine: str | None = None,
        target: str | None = None,
    ) -> list[dict[str, Any]]:
        """List salience maps, newest first, with optional filters."""
        rows = self._conn.execute(
            "SELECT * FROM salience_maps WHERE deleted_at IS NULL "
            "ORDER BY salience_datetime DESC"
        ).fetchall()
        items = [_decode("salience_maps", r) for r in rows]
        if model_ref is not None:
            model_id = self.get_model(model_ref)["id"]
            items = [s for s in items if s["model_id"] == model_id]
        if machine is not None:
            items = [s for s in items if s["salience_machine"] == machine]
        if target is not None:
            items = [s for s in items if s["target"] == target]
        return items

    def delete_salience(self, salience_id: str) -> str:
        """Soft-delete a salience map (a leaf record — no cascade)."""
        now = utcnow()
        cur = self._conn.execute(
            "UPDATE salience_maps SET deleted_at = ?, updated_at = ?, "
            "updated_machine = ? WHERE id = ? AND deleted_at IS NULL",
            (now, now, self._machine, salience_id),
        )
        if cur.rowcount == 0:
            raise NotFoundError(f"No salience map with id '{salience_id}'.")
        self._log("DELETE", "salience_maps", salience_id)
        self._conn.commit()
        return salience_id

    # -- hyperparameter searches -----------------------------------------

    def register_hp_search(
        self,
        *,
        search_name: str,
        search_config: str,
        search_machine: str | None = None,
        objective_metric: str | None = None,
        n_trials: int | None = None,
        best_trial_id: int | None = None,
        best_params: dict[str, Any] | None = None,
        best_value: float | None = None,
        search_duration_seconds: int | None = None,
        trials_metadata: list[dict[str, Any]] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Register (or replace by ``search_name``) a hyperparameter search."""
        now = utcnow()
        existing = self._conn.execute(
            "SELECT id, created_at FROM hyperparameter_searches WHERE search_name = ?",
            (search_name,),
        ).fetchone()
        row = {
            "id": existing["id"] if existing else new_id(),
            "search_name": search_name,
            "search_datetime": now,
            "search_machine": search_machine or self._machine,
            "search_config": search_config,
            "objective_metric": objective_metric,
            "n_trials": n_trials,
            "best_trial_id": best_trial_id,
            "best_params": _dumps(best_params),
            "best_value": best_value,
            "search_duration_seconds": search_duration_seconds,
            "trials_metadata": _dumps(trials_metadata),
            "notes": notes,
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("hyperparameter_searches", row)
        return self.get_hp_search(search_name)

    def get_hp_search(self, ref: str) -> dict[str, Any]:
        """Fetch a hyperparameter search by name or id."""
        row = self._conn.execute(
            "SELECT * FROM hyperparameter_searches "
            "WHERE (search_name = ? OR id = ?) AND deleted_at IS NULL",
            (ref, ref),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No hyperparameter search '{ref}'.")
        return _decode("hyperparameter_searches", row)

    def list_hp_searches(self) -> list[dict[str, Any]]:
        """List all hyperparameter searches, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM hyperparameter_searches WHERE deleted_at IS NULL "
            "ORDER BY search_datetime DESC"
        ).fetchall()
        return [_decode("hyperparameter_searches", r) for r in rows]

    def delete_hp_search(self, ref: str) -> str:
        """Soft-delete a hyperparameter search by name or id."""
        search = self.get_hp_search(ref)
        self._touch("hyperparameter_searches", search["id"], {"deleted_at": utcnow()})
        return search["id"]

    # -- jobs (SLURM / remote execution provenance) ------------------------

    def register_job(
        self,
        *,
        workstation: str,
        kind: str,
        slurm_job_id: str | None = None,
        experiment_preset: str | None = None,
        overrides: list[str] | None = None,
        resolved_config: str | None = None,
        sbatch_script: str | None = None,
        output_dir: str | None = None,
        log_path: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Record a submitted job: which config went to which scheduler id.

        ``workstation`` names the machine the job runs on (e.g. ``cluster``);
        the submitting machine is stamped separately. Rows are only ever
        written by the submitting machine, so they merge cleanly on sync.
        """
        now = utcnow()
        row = {
            "id": new_id(),
            "slurm_job_id": slurm_job_id,
            "workstation": workstation,
            "kind": kind,
            "experiment_preset": experiment_preset,
            "overrides": _dumps(overrides),
            "resolved_config": resolved_config,
            "sbatch_script": sbatch_script,
            "submitted_at": now,
            "submitted_machine": self._machine,
            "last_state": "SUBMITTED",
            "state_updated_at": now,
            "output_dir": output_dir,
            "log_path": log_path,
            "linked_model_id": None,
            "notes": notes,
            "created_at": now,
            "updated_at": now,
            "updated_machine": self._machine,
        }
        self._upsert("jobs", row)
        return self.get_job(row["id"])

    def get_job(self, ref: str) -> dict[str, Any]:
        """Fetch a job by catalog id or SLURM job id."""
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE (id = ? OR slurm_job_id = ?) "
            "AND deleted_at IS NULL",
            (ref, ref),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No job '{ref}'.")
        return _decode("jobs", row)

    def list_jobs(self, workstation: str | None = None) -> list[dict[str, Any]]:
        """List jobs newest first, optionally filtered by target workstation."""
        rows = self._conn.execute(
            "SELECT * FROM jobs WHERE deleted_at IS NULL ORDER BY submitted_at DESC"
        ).fetchall()
        items = [_decode("jobs", r) for r in rows]
        if workstation is not None:
            items = [j for j in items if j["workstation"] == workstation]
        return items

    def update_job_state(
        self,
        ref: str,
        state: str,
        *,
        linked_model_id: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Update a job's scheduler state (and optionally link its model).

        ``notes`` replaces the job's notes — a local launch registers the row
        first and only knows its process id once the process is spawned.
        """
        job = self.get_job(ref)
        changes: dict[str, Any] = {
            "last_state": state,
            "state_updated_at": utcnow(),
        }
        if linked_model_id is not None:
            changes["linked_model_id"] = linked_model_id
        if notes is not None:
            changes["notes"] = notes
        self._touch("jobs", job["id"], changes)
        return self.get_job(job["id"])

    def delete_job(self, ref: str) -> str:
        """Soft-delete a job row (propagates on sync)."""
        job = self.get_job(ref)
        self._touch("jobs", job["id"], {"deleted_at": utcnow()})
        return job["id"]

    # -- migrations -------------------------------------------------------

    def record_migration(
        self,
        *,
        name: str,
        source: str,
        records_created: int,
        warnings: list[str] | None = None,
    ) -> None:
        """Append an audit row describing a completed import (e.g. run dirs)."""
        now = utcnow()
        self._conn.execute(
            "INSERT OR REPLACE INTO migrations "
            "(migration_name, migration_datetime, source, records_created, "
            "warnings, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (name, now, source, records_created, _dumps(warnings), now),
        )
        self._conn.commit()

    # -- internals --------------------------------------------------------

    def _upsert(self, table: str, row: dict[str, Any]) -> None:
        """Insert *row*, or UPDATE it in place on an id clash; log the upsert.

        Deliberately not ``INSERT OR REPLACE``. That resolves a UNIQUE conflict
        by DELETING the conflicting row and inserting a new one — and with
        ``PRAGMA foreign_keys = ON`` (io/store.py) plus ``ON DELETE CASCADE``
        (schema.py), the delete took every child row with it. Re-registering a
        model therefore wiped every evaluation, inference and salience row it
        owned:

            before re-register: models 1, inferences 1, evaluations 1, salience 1
            after  re-register: models 1, inferences 0, evaluations 0, salience 0

        Hard deletes, no tombstone, nothing in the log beyond a plain UPSERT
        entry. And ``_derive_model_id`` is ``run_name or output_dir.name`` with
        no timestamp, so simply re-running a preset that pins its output_dir
        with ``allow_overwrite: true`` destroyed its own measurement history.

        ``ON CONFLICT(id) DO UPDATE`` mutates the existing row instead, so no
        delete fires and no cascade runs.
        """
        cols = ", ".join(row)
        placeholders = ", ".join(f":{c}" for c in row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in row if c != "id")
        conflict = (
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
            if updates
            else "ON CONFLICT(id) DO NOTHING"
        )
        self._conn.execute(
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) {conflict}", row
        )
        self._log("UPSERT", table, str(row.get("id")))
        self._conn.commit()

    def _touch(self, table: str, row_id: str, changes: dict[str, Any]) -> None:
        """Apply a partial UPDATE, refreshing ``updated_at`` / ``updated_machine``."""
        changes = {
            **changes,
            "updated_at": utcnow(),
            "updated_machine": self._machine,
        }
        assignments = ", ".join(f"{c} = :{c}" for c in changes)
        self._conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = :_row_id",
            {**changes, "_row_id": row_id},
        )
        self._log("UPDATE", table, row_id)
        self._conn.commit()

    def _log(self, operation: str, table: str, row_id: str | None) -> None:
        """Append a local audit-trail entry (never synced)."""
        self._conn.execute(
            "INSERT INTO sync_log "
            "(operation, table_name, row_id, source_machine, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (operation, table, row_id, self._machine, utcnow()),
        )


def _dumps(value: object | None) -> str | None:
    """Serialise *value* to JSON, passing ``None`` through unchanged."""
    return None if value is None else json.dumps(value)


def _decode(table: str, row: sqlite3.Row) -> dict[str, Any]:
    """Convert a row to a dict, JSON-decoding the table's JSON columns."""
    out = dict(row)
    for col in _JSON_COLUMNS.get(table, ()):
        raw = out.get(col)
        out[col] = json.loads(raw) if raw is not None else None
    return out
