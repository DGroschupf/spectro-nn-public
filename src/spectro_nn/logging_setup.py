"""Structured logging configuration (structlog + stdlib bridge).

The codebase logs through stdlib ``logging.getLogger(__name__)`` everywhere.
This module routes those records through structlog's ProcessorFormatter so
every line — stdlib or structlog — carries the contextvars bound at runtime
(``model``, ``phase``, ``epoch``, ``trial``). Parallel runs (Optuna workers,
training phases) therefore produce correlatable logs without rewriting any
existing logger call.

Usage:
    configure_logging()                       # once per process, at CLI entry
    bind_log_context(trial=3, phase="train")  # at scope entry
    unbind_log_context("trial", "phase")      # at scope exit
"""

import logging
import sys
from pathlib import Path

import structlog


def _shared_processors() -> list[structlog.typing.Processor]:
    """Processors applied to BOTH structlog events and foreign (stdlib) records.

    Ensures bound contextvars (``model``, ``phase``, ``epoch``, ``trial``)
    appear on every line regardless of the emitting API.
    """
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
    ]


def _console_formatter() -> structlog.stdlib.ProcessorFormatter:
    """Plain (uncolored) formatter shared by the stdout and file handlers."""
    return structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(colors=False),
        ],
        foreign_pre_chain=_shared_processors(),
    )


def configure_logging(level: int = logging.INFO) -> None:
    """Install a structlog-backed root handler for stdlib and structlog logs.

    Replaces any existing root handlers (e.g. from ``logging.basicConfig`` or
    Hydra's job logging) so there is exactly one formatting path.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_console_formatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    structlog.configure(
        processors=[
            *_shared_processors(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def add_file_logging(log_path: Path, level: int = logging.INFO) -> Path | None:
    """Tee root logs to ``log_path`` with the same formatting as stdout.

    Idempotent per resolved path: a second call for the same file is a no-op so
    repeated CLI entries don't stack duplicate handlers. Returns the resolved
    path, or ``None`` if the file handler could not be created (logging never
    blocks compute). Uses append mode so concurrent SLURM array workers sharing
    an output dir don't truncate each other's lines.
    """
    try:
        resolved = Path(log_path).resolve()
        root = logging.getLogger()
        for existing in root.handlers:
            base = getattr(existing, "baseFilename", None)
            if base is not None and Path(base) == resolved:
                return resolved
        resolved.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(resolved, mode="a", encoding="utf-8")
        handler.setFormatter(_console_formatter())
        handler.setLevel(level)
        root.addHandler(handler)
        return resolved
    except OSError:
        return None


def bind_log_context(**values: object) -> None:
    """Bind key/value pairs into the log context of the current task."""
    structlog.contextvars.bind_contextvars(**values)


def unbind_log_context(*keys: str) -> None:
    """Remove previously bound keys from the log context (missing keys ok)."""
    structlog.contextvars.unbind_contextvars(*keys)
