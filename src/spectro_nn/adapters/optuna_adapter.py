"""Optuna-backed hyperparameter optimisation adapter.

Requires ``optuna >= 3.6`` (declared in ``pyproject.toml``).

The adapter creates or resumes an in-memory (or RDB-backed) Optuna study and
exposes a clean ``optimize()`` interface compatible with ``OptimizationPort``.
Callers pass a trial-aware objective; the adapter handles study lifecycle.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import optuna

from spectro_nn.slurm_signals import shutdown_requested

logger = logging.getLogger(__name__)

# Silence Optuna's default INFO spam; application layer can re-enable if needed
optuna.logging.set_verbosity(optuna.logging.WARNING)

# URL scheme that selects Optuna's file-based JournalStorage. Unlike SQLite,
# the journal backend tolerates many workers writing over a shared (NFS)
# filesystem, which is exactly the SLURM-array distributed-study case.
_JOURNAL_PREFIX = "journal:"


def _build_journal_storage(path: str) -> optuna.storages.BaseStorage:
    """Construct a file-based JournalStorage, tolerant of the Optuna version.

    ``JournalFileBackend`` is the modern (Optuna >= 4.0) backend class; older
    3.x releases expose the same behaviour as ``JournalFileStorage``.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:  # Optuna >= 4.0
        from optuna.storages.journal import JournalFileBackend

        backend = JournalFileBackend(path)
    except ImportError:  # Optuna 3.x fallback
        from optuna.storages import JournalFileStorage

        backend = JournalFileStorage(path)
    return optuna.storages.JournalStorage(backend)


def _resolve_storage(
    storage: str | None,
) -> str | optuna.storages.BaseStorage | None:
    """Map a config storage value to an Optuna storage argument.

    - ``None``                 -> in-memory study (single process only).
    - ``journal:<abs-path>``   -> file JournalStorage (distributed-safe).
    - any other string         -> passed through as an RDB URL (e.g.
      ``sqlite:///...`` or ``postgresql://...``).
    """
    if storage is None:
        return None
    if storage.startswith(_JOURNAL_PREFIX):
        raw = storage[len(_JOURNAL_PREFIX) :]
        # Normalise journal:/p, journal://p and journal:///p to an absolute path.
        path = "/" + raw.lstrip("/")
        return _build_journal_storage(path)
    return storage


def _stop_study_on_shutdown(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
) -> None:
    """Stop pulling new trials once a SLURM shutdown signal arrived.

    Runs after every finished trial. Together with the epoch-end pruning in
    the Optimizer this lets a worker that received ``--signal=B:USR1`` end
    its current trial in a recorded state and exit before SLURM's hard kill,
    so no orphaned RUNNING trial is left in the shared journal.
    """
    if shutdown_requested():
        logger.warning(
            "Shutdown requested — stopping study after trial %d", trial.number
        )
        study.stop()


class OptunaAdapter:
    """Optuna adapter satisfying ``OptimizationPort``.

    Each ``OptunaAdapter`` instance manages exactly one Optuna study. The study
    is created lazily on the first call to ``optimize()``.  Pass a
    ``storage`` URL to persist the study across runs (e.g. SQLite or
    PostgreSQL).
    """

    def __init__(
        self,
        study_name: str = "spectro-default-study",
        direction: str = "minimize",
        directions: list[str] | None = None,
        storage: str | None = None,
        load_if_exists: bool = True,
        sampler: optuna.samplers.BaseSampler | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
    ) -> None:
        """Create or load an Optuna study.

        Args:
            study_name:      Human-readable study identifier.
            direction:       ``"minimize"`` or ``"maximize"`` (single-objective).
            directions:      Per-objective directions for a multi-objective
                             (Pareto) study, e.g. ``["minimize", "minimize"]``.
                             When given it takes precedence over ``direction``.
            storage:         Optional Optuna storage URL (e.g.
                             ``"sqlite:///optuna.db"``). When ``None`` the
                             study lives in memory only.
            load_if_exists:  If ``True`` and ``storage`` is set, resumes an
                             existing study with the same name.
            sampler:         Optional Optuna sampler implementation.
            pruner:          Optional Optuna pruner implementation.
        """
        self._multi_objective = directions is not None and len(directions) > 1
        create_kwargs: dict[str, object] = {
            "study_name": study_name,
            "storage": _resolve_storage(storage),
            "load_if_exists": load_if_exists,
            "sampler": sampler,
            "pruner": pruner,
        }
        if self._multi_objective:
            create_kwargs["directions"] = directions
        else:
            create_kwargs["direction"] = direction
        self._study: optuna.Study = optuna.create_study(**create_kwargs)

    @property
    def study(self) -> optuna.Study:
        """Provide direct access to the underlying ``optuna.Study`` object."""
        return self._study

    def optimize(
        self,
        objective: Callable[[optuna.Trial], float],
        n_trials: int,
        timeout: float | None = None,
    ) -> dict[str, float]:
        """Run the Optuna study and return the best parameters.

        Args:
            objective: Callable that accepts an ``optuna.Trial`` and returns
                a scalar metric to optimise.
            n_trials:  Maximum number of trials this worker evaluates.
            timeout:   Optional wall-clock budget in seconds; no new trial is
                started once exceeded.

        Returns:
            Mapping of hyperparameter names to their best found values.
        """
        # catch=(Exception,): a single failing trial (e.g. an OOM that slips
        # past the objective's own handler) is recorded as FAILED and the
        # worker keeps pulling trials, instead of crashing the whole job.
        self._study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            catch=(Exception,),
            callbacks=[_stop_study_on_shutdown],
            show_progress_bar=False,
        )
        if self._multi_objective:
            return self._representative_best_params()
        try:
            return dict(self._study.best_params)
        except ValueError:
            return {}

    def _representative_best_params(self) -> dict[str, float]:
        """Pick a single representative point from the Pareto front.

        A multi-objective study has no unique best (``best_params`` raises), so
        this returns the params of the completed trial with the smallest sum of
        (minimised) objectives — a reasonable knee-agnostic default for the
        downstream retrain. The full front stays available via ``study``.
        """
        completed = [
            t
            for t in self._study.trials
            if t.state.name == "COMPLETE" and t.values is not None
        ]
        if not completed:
            return {}
        best = min(completed, key=lambda t: sum(t.values))
        return dict(best.params)
