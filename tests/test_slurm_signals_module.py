"""Tests for SLURM graceful-shutdown signal handling."""

import os
import signal

import pytest

from spectro_nn import slurm_signals


@pytest.fixture(autouse=True)
def _clean_shutdown_state() -> None:
    slurm_signals.reset_shutdown_state()
    yield
    slurm_signals.reset_shutdown_state()


def test_flag_unset_by_default() -> None:
    assert slurm_signals.shutdown_requested() is False


def test_usr1_sets_shutdown_flag() -> None:
    previous = signal.getsignal(signal.SIGUSR1)
    try:
        slurm_signals.install_shutdown_handlers(handled_signals=(signal.SIGUSR1,))
        os.kill(os.getpid(), signal.SIGUSR1)
        assert slurm_signals.shutdown_requested() is True
    finally:
        signal.signal(signal.SIGUSR1, previous)


def test_reset_clears_flag() -> None:
    previous = signal.getsignal(signal.SIGUSR1)
    try:
        slurm_signals.install_shutdown_handlers(handled_signals=(signal.SIGUSR1,))
        os.kill(os.getpid(), signal.SIGUSR1)
        slurm_signals.reset_shutdown_state()
        assert slurm_signals.shutdown_requested() is False
    finally:
        signal.signal(signal.SIGUSR1, previous)


def test_interrupted_trial_is_failed_not_pruned_so_tpe_ignores_it() -> None:
    """A shutdown must not look like a quality-based prune to the sampler.

    Optuna's TPE samples from COMPLETE + PRUNED trials, so recording an
    interrupted trial as PRUNED would tell the sampler that configuration was
    stopped early on its merits. A scancel / timeout / Ctrl+C says no such
    thing, so the trial is FAILED instead and stays out of the model.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    calls = {"n": 0}

    def objective(trial: optuna.Trial) -> float:
        value = trial.suggest_float("x", 0.0, 1.0)
        calls["n"] += 1
        if calls["n"] == 2:
            raise slurm_signals.WorkerShutdownError("interrupted")
        if calls["n"] == 3:
            raise optuna.exceptions.TrialPruned()
        return value

    # Mirrors OptunaAdapter.optimize's catch, which turns a raised
    # WorkerShutdownError into a recorded FAILED trial.
    study.optimize(objective, n_trials=4, catch=(Exception,))

    states = [t.state.name for t in study.get_trials(deepcopy=False)]
    assert states == ["COMPLETE", "FAIL", "PRUNED", "COMPLETE"]

    tpe_visible = study.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED),
    )
    # The interrupted trial (#1) is absent; the genuine prune (#2) is kept.
    assert [t.number for t in tpe_visible] == [0, 2, 3]


def test_default_signals_skip_what_the_platform_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows has no SIGUSR1; importing and installing must still work."""
    assert slurm_signals._default_signals() == (
        signal.SIGUSR1,
        signal.SIGTERM,
        signal.SIGINT,
    )
    monkeypatch.delattr(signal, "SIGUSR1")
    assert slurm_signals._default_signals() == (signal.SIGTERM, signal.SIGINT)


def test_first_ctrl_c_requests_shutdown_second_aborts() -> None:
    """Ctrl+C once finishes the epoch and saves; twice aborts immediately."""
    slurm_signals.install_shutdown_handlers(handled_signals=(signal.SIGINT,))

    os.kill(os.getpid(), signal.SIGINT)
    assert slurm_signals.shutdown_requested() is True

    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
