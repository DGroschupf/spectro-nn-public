"""Experiment-tracking port for logging parameters, metrics, and artifacts."""

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

REGISTER_MODEL_TAG = "register_model"
"""Run tag gating catalog model registration (``"true"`` / ``"false"``).

The catalog is a record of *finished* models. Runs that are a means to an end
— hyperparameter-search trials, whose checkpoints are deleted the moment the
trial ends, and the metric-only post-training validation/test runs — set this
to ``"false"`` so they never create a model row. Absent tag means ``"true"``,
so a caller that knows nothing about the tag keeps the old behaviour.
"""


@runtime_checkable
class TrackingPort(Protocol):
    """Contract for experiment tracking providers (the spectro_db catalog)."""

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        """Start or resume a tracking run with an optional tag dict.

        Two tags are interpreted by the provider rather than being stored
        verbatim: ``output_dir`` (the run's artifact directory) and
        :data:`REGISTER_MODEL_TAG` (whether this run may create a catalog
        model row).
        """
        ...

    def set_tags(self, tags: dict[str, str]) -> None:
        """Set additional run-level tags after a run has started."""
        ...

    def log_params(self, params: dict[str, str | float | int | bool]) -> None:
        """Log run parameters (hyperparameters, config values, etc.)."""
        ...

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        """Log a dict of scalar metrics keyed by name, with optional step."""
        ...

    def log_artifact(self, local_path: Path, artifact_path: str | None = None) -> None:
        """Upload a local file or directory as a run artifact."""
        ...

    def log_image(self, image: "np.ndarray", artifact_file: str) -> None:
        """Log a NumPy uint8 array as an image artifact directly (no disk I/O)."""
        ...

    def end_run(self) -> None:
        """Finalise and close the current tracking run."""
        ...
