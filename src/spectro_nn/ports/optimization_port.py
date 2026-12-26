"""Hyperparameter optimisation port."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable


@runtime_checkable
class OptimizationPort(Protocol):
    """Contract for hyperparameter optimisation engines (e.g. Optuna).

    The objective callable receives a trial object from the backend (e.g.
    ``optuna.Trial``) which the application layer uses to suggest values.  The
    port stays backend-agnostic by typing the trial as ``object`` — callers
    that need Optuna-specific APIs should depend on the adapter directly.
    """

    def optimize(
        self,
        objective: Callable[[object], float],
        n_trials: int,
        timeout: float | None = None,
    ) -> dict[str, float]:
        """Run the optimisation study and return the best parameter mapping.

        Args:
            objective: Callable that accepts a trial object and returns a
                scalar metric to minimise.
            n_trials:  Maximum number of trials this worker evaluates.
            timeout:   Optional wall-clock budget in seconds; the worker stops
                launching new trials once exceeded (whichever of ``n_trials``
                or ``timeout`` is reached first).

        Returns:
            Best hyperparameter values found during the study.
        """
        ...
