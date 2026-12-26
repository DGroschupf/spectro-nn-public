"""Graceful-shutdown signal handling for SLURM-scheduled Optuna workers.

SLURM jobs submitted with ``#SBATCH --signal=B:USR1@180`` receive SIGUSR1
180 s before the wall-time kill. Installing the handler here lets a running
Optuna worker end its current trial in a recorded terminal state instead of
being killed mid-trial and leaving an orphaned RUNNING trial in the shared
journal that would skew future study resumption.

That terminal state is FAIL, not PRUNED, and the distinction matters:
Optuna's TPE sampler builds its model from COMPLETE *and* PRUNED trials, so
recording an administratively-interrupted trial as PRUNED would feed the
sampler a data point saying "this configuration was stopped early", which it
cannot tell apart from a genuine Hyperband quality prune. A scancel, a job
timeout, or a Ctrl+C says nothing about how good the sampled configuration
was. FAILED trials are excluded from the sampler entirely, so the interrupt
leaves the search model untouched while still closing out the trial.

Ctrl+C (SIGINT) takes the same path: the first press only sets the flag, so
a training run finishes its epoch, writes ``latest.pt`` and exits for
``--resume``; a second press raises ``KeyboardInterrupt`` for an immediate
abort.

Usage:
    - ``install_shutdown_handlers()`` once at worker start (CLI entrypoint).
    - ``shutdown_requested()`` polled at safe boundaries (epoch end, trial
      start) to wind down cleanly.
"""

import logging
import signal
import threading
from types import FrameType

logger = logging.getLogger(__name__)


class WorkerShutdownError(Exception):
    """Raised inside a trial when a graceful shutdown was requested.

    Deliberately a plain ``Exception`` rather than
    ``optuna.exceptions.TrialPruned``: Optuna records it as a FAILED trial,
    which the TPE sampler ignores, so an interrupted trial contributes no
    misleading quality signal to the study. See this module's docstring.
    """


_shutdown_event = threading.Event()


def _default_signals() -> tuple[signal.Signals, ...]:
    """SIGUSR1, SIGTERM and SIGINT, minus any this platform lacks (Windows: SIGUSR1)."""
    return tuple(
        getattr(signal, name)
        for name in ("SIGUSR1", "SIGTERM", "SIGINT")
        if hasattr(signal, name)
    )


def install_shutdown_handlers(
    handled_signals: tuple[signal.Signals, ...] | None = None,
) -> None:
    """Install handlers that flag a pending shutdown without raising.

    Args:
        handled_signals: Signals that should trigger the graceful-shutdown
            flag. Defaults to SIGUSR1 (the SLURM pre-kill warning), SIGTERM
            (scancel and node drains) and SIGINT (Ctrl+C), as far as the
            platform has them.
    """
    if handled_signals is None:
        handled_signals = _default_signals()

    def _handler(signum: int, _frame: FrameType | None) -> None:  # skylos: ignore
        if signum == signal.SIGINT and _shutdown_event.is_set():
            raise KeyboardInterrupt
        hint = " — Ctrl+C again to abort now" if signum == signal.SIGINT else ""
        logger.warning(
            "Received signal %s — requesting graceful shutdown at the next "
            "epoch boundary%s",
            signal.Signals(signum).name,
            hint,
        )
        _shutdown_event.set()

    for sig in handled_signals:
        signal.signal(sig, _handler)


def shutdown_requested() -> bool:
    """Return True once a shutdown signal has been received."""
    return _shutdown_event.is_set()


def reset_shutdown_state() -> None:
    """Clear the shutdown flag (intended for tests)."""
    _shutdown_event.clear()
