"""Adapter bridging ``CatalogPort`` to the standalone ``spectro_db`` catalog.

This is the single point where ``spectro_nn`` depends on ``spectro_db``; the
dependency arrow only ever points this way. It opens the local workstation's
catalog lazily and translates absolute paths into the portable
``(workstation, relative_path)`` form the catalog stores.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectro_db.io.paths import WorkstationRegistry, current_workstation
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog

logger = logging.getLogger(__name__)


class SqliteCatalogAdapter:
    """Concrete :class:`CatalogPort` over a ``spectro_db`` SQLite catalog.

    Args:
        workstation: Override the active workstation name; defaults to the
            value resolved by ``spectro_db`` (``SPECTRO_WORKSTATION`` / host).
    """

    def __init__(self, workstation: str | None = None) -> None:
        self._registry = WorkstationRegistry.load()
        self._workstation = workstation or current_workstation()
        db_path = default_db_path(self._registry.base_dir(self._workstation))
        self._catalog = Catalog(connect(db_path), machine=self._workstation)

    def register_trained_model(
        self,
        *,
        model_id: str,
        checkpoint_path: Path,
        config_yaml: str,
        training_machine: str,
        started_at: str,
        ended_at: str | None = None,
        metrics: dict[str, float] | None = None,
        training_losses: object | None = None,
        alias: str | None = None,
        allow_overwrite: bool = False,
    ) -> None:
        """Register a model, storing a workstation-relative checkpoint path."""
        rel = self._registry.to_relative(self._workstation, Path(checkpoint_path))
        self._catalog.register_model(
            id=model_id,
            alias=alias,
            checkpoint_path_relative=rel,
            checkpoint_workstation=self._workstation,
            config=config_yaml,
            training_machine=training_machine,
            training_start_datetime=started_at,
            training_end_datetime=ended_at,
            metrics=metrics,
            training_losses=training_losses,
            allow_overwrite=allow_overwrite,
            force=allow_overwrite,
        )

    @property
    def workstation(self) -> str:
        """The active workstation name for this adapter."""
        return self._workstation

    def register_inference_record(
        self,
        *,
        model_ref: str,
        input_path: Path,
        output_path: Path,
        input_alias: str | None = None,
        duration_seconds: int | None = None,
    ) -> bool:
        """Log an inference run, converting paths to portable form.

        Returns ``True`` on success, ``False`` if a path lies outside the
        workstation base (logged but not fatal to the caller).
        """
        from spectro_db.io.paths import WorkstationError

        try:
            input_rel = self._registry.to_relative(self._workstation, Path(input_path))
            output_rel = self._registry.to_relative(
                self._workstation, Path(output_path)
            )
        except WorkstationError:
            return False
        self._catalog.register_inference(
            model_ref=model_ref,
            input_path_relative=input_rel,
            input_workstation=self._workstation,
            output_path_relative=output_rel,
            output_workstation=self._workstation,
            input_alias=input_alias,
            inference_duration_seconds=duration_seconds,
        )
        return True

    def register_salience_record(
        self,
        *,
        model_ref: str,
        input_path: Path,
        map_path: Path,
        target: str,
        method: str,
        overlay_path: Path | None = None,
        input_alias: str | None = None,
        samples: int | None = None,
        noise: float | None = None,
    ) -> bool:
        """Log a salience mapping, converting paths to portable form.

        Returns ``True`` on success, ``False`` if a path lies outside the
        workstation base (logged but not fatal to the caller) — same
        best-effort contract as :meth:`register_inference_record`.
        """
        from spectro_db.io.paths import WorkstationError

        try:
            input_rel = self._registry.to_relative(self._workstation, Path(input_path))
            map_rel = self._registry.to_relative(self._workstation, Path(map_path))
            overlay_rel = (
                self._registry.to_relative(self._workstation, Path(overlay_path))
                if overlay_path is not None
                else None
            )
        except WorkstationError:
            return False
        self._catalog.register_salience(
            model_ref=model_ref,
            input_path_relative=input_rel,
            input_workstation=self._workstation,
            map_path_relative=map_rel,
            map_workstation=self._workstation,
            overlay_path_relative=overlay_rel,
            target=target,
            method=method,
            input_alias=input_alias,
            samples=samples,
            noise=noise,
        )
        return True

    def register_evaluation(
        self,
        *,
        model_ref: str,
        metrics: dict[str, float],
        evaled_files: list[dict[str, Any]] | None = None,
    ) -> None:
        """Record an evaluation linked to *model_ref*."""
        self._catalog.register_evaluation(
            model_ref=model_ref, metrics=metrics, evaled_files=evaled_files
        )

    def log_hp_search(
        self,
        *,
        search_name: str,
        search_config: str,
        objective_metric: str | None = None,
        n_trials: int | None = None,
        best_trial_id: int | None = None,
        best_params: dict[str, Any] | None = None,
        best_value: float | None = None,
        search_duration_seconds: int | None = None,
        trials_metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        """Record (upsert by ``search_name``) a hyperparameter-search summary."""
        self._catalog.register_hp_search(
            search_name=search_name,
            search_config=search_config,
            search_machine=self._workstation,
            objective_metric=objective_metric,
            n_trials=n_trials,
            best_trial_id=best_trial_id,
            best_params=best_params,
            best_value=best_value,
            search_duration_seconds=search_duration_seconds,
            trials_metadata=trials_metadata,
        )

    def _resolve_synced(self, recorded_workstation: str, relative_path: str) -> Path:
        """Resolve a stored ``(workstation, relative_path)`` pair, sync-aware.

        A file registered on one workstation and later rsynced to another
        keeps the same relative path, so prefer the *current* workstation's
        base dir when the file actually landed there; otherwise fall back to
        the workstation it was recorded under (e.g. still only on cluster).

        The fallback is logged with both candidates: "no config.json under
        /data2/..." on a machine that is not the cluster is otherwise a
        mystery — the message names the local path that was expected and
        missing, which is the one the user has to fix.
        """
        local = self._registry.resolve(self._workstation, relative_path)
        if local.exists():
            return local
        fallback = self._registry.resolve(recorded_workstation, relative_path)
        logger.warning(
            "Catalog path not local on workstation '%s' (tried %s); falling "
            "back to the path recorded on '%s' (%s).",
            self._workstation,
            local,
            recorded_workstation,
            fallback,
        )
        return fallback

    def resolve_model_checkpoint(self, ref: str) -> Path:
        """Return the absolute checkpoint path for a model id or alias."""
        model = self._catalog.get_model(ref)
        return self._resolve_synced(
            model["checkpoint_workstation"], model["checkpoint_path_relative"]
        )

    def resolve_model_config(self, ref: str) -> tuple[str | None, Path | None]:
        """Return ``(config_yaml, config_path)`` for a model id or alias.

        ``config_yaml`` is the config string captured at registration.
        ``config_path`` is the absolute path of ``config_path_relative`` when it
        resolves to an existing file on this host, else ``None``.
        """
        from spectro_db.io.paths import WorkstationError

        model = self._catalog.get_model(ref)
        cfg_yaml = model.get("config")
        cfg_path: Path | None = None
        rel = model.get("config_path_relative")
        ws = model.get("config_workstation")
        if rel and ws:
            try:
                cand = self._resolve_synced(str(ws), str(rel))
            except (WorkstationError, KeyError, ValueError):
                cand = None
            if cand is not None and cand.exists():
                cfg_path = cand
        return cfg_yaml, cfg_path

    def resolve_npz_input(self, ref: str) -> Path:
        """Resolve an NPZ alias to an absolute path, else treat *ref* as a path.

        A registered alias wins; otherwise *ref* is returned as a plain
        filesystem path so existing ``--input /some/file.npz`` usage keeps
        working.
        """
        from spectro_db.services.catalog import NotFoundError

        try:
            dataset = self._catalog.get_npz(ref)
        except NotFoundError:
            return Path(ref)
        return self._resolve_synced(dataset["workstation"], dataset["path_relative"])
