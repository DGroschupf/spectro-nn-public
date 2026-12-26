"""Tests for the structlog-backed logging setup."""

import logging

import pytest

from spectro_nn.logging_setup import (
    bind_log_context,
    configure_logging,
    unbind_log_context,
)


@pytest.fixture(autouse=True)
def _restore_root_logger() -> None:
    """Snapshot and restore root handlers so other tests keep their logging."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    root.handlers.clear()
    root.handlers.extend(handlers)
    root.setLevel(level)


def test_bound_context_appears_in_stdlib_logs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Context bound via structlog must show up on plain stdlib log lines."""
    configure_logging()
    bind_log_context(trial=7, phase="train")
    try:
        logging.getLogger("spectro_nn.test").info("hello from stdlib")
    finally:
        unbind_log_context("trial", "phase")

    out = capsys.readouterr().out
    assert "hello from stdlib" in out
    assert "trial=7" in out
    assert "phase=train" in out


def test_unbound_context_no_longer_logged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    bind_log_context(trial=7)
    unbind_log_context("trial")
    logging.getLogger("spectro_nn.test").info("after unbind")

    out = capsys.readouterr().out
    assert "after unbind" in out
    assert "trial=7" not in out


def test_unbind_missing_key_is_safe() -> None:
    unbind_log_context("never_bound_key")
