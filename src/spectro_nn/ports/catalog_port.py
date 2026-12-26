"""Catalog port: contract for recording and resolving catalog entities.

Backed by the ``spectro_db`` SQLite catalog (see
``spectro_nn.adapters.sqlite_catalog_adapter``). Kept torch-free so the
application layer can depend on it without pulling the DB package's concrete
types into the domain.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CatalogPort(Protocol):
    """Contract for persisting and resolving catalog records."""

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
        """Register a freshly trained model, converting paths to be portable.

        Implementations must refuse to overwrite an existing model unless
        ``allow_overwrite`` is set.
        """
        ...

    def register_evaluation(
        self,
        *,
        model_ref: str,
        metrics: dict[str, float],
        evaled_files: list[dict[str, Any]] | None = None,
    ) -> None:
        """Record an evaluation linked to an existing model."""
        ...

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
        """Record (upsert by name) a hyperparameter-search summary.

        Called at search end by every worker of a distributed study; upsert
        semantics make the last writer win with the freshest journal view.
        """
        ...

    def resolve_model_checkpoint(self, ref: str) -> Path:
        """Return the absolute checkpoint path for a model id or alias."""
        ...

    def resolve_model_config(self, ref: str) -> tuple[str | None, Path | None]:
        """Return the model's stored config for inference.

        ``(config_yaml, config_path)`` — the YAML string persisted at
        registration and, when a portable ``config_path_relative`` resolves to
        an existing file on this host, its absolute path. Either may be ``None``.
        """
        ...

    def resolve_npz_input(self, ref: str) -> Path:
        """Resolve an NPZ alias to an absolute path, or pass a path through."""
        ...
