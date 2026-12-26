"""Process launcher: start training under the plan the config implies.

Split out of ``application.distributed`` because of what the spawn path has
to do. ``torch.multiprocessing.spawn`` starts a fresh interpreter per worker,
so each one must build its own data port, tracking adapter, trainer and
evaluator from the config alone — that is composition, and composition belongs
to ``orchestration``, not to a use case.

``application.distributed`` keeps the primitives the Trainer and Optimizer
need (``unwrap_model``, ``barrier``, ``is_main_process``, the wrap/gather
helpers). Only the launching lives here.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import tempfile
from pathlib import Path

import torch.multiprocessing as mp

from spectro_nn.application.distributed import (
    cleanup,
    init_process_group_from_env,
    is_main_process,
    resolve_plan,
    seed_everything,
)
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.results import TrainingResult

logger = logging.getLogger(__name__)


def _find_free_port() -> int:
    """Grab an ephemeral TCP port for the spawn-mode rendezvous."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def _run_once(config: ExperimentConfig, resume: bool = False) -> TrainingResult:
    """Build the runner in this process and run one training workflow."""
    from spectro_nn.application.runner import ApplicationRunner
    from spectro_nn.orchestration.training_service import TrainingService

    runner = ApplicationRunner(training_service=TrainingService(config=config))
    return runner.run_training(config, resume=resume)


def _spawn_worker(
    local_rank: int,
    config: ExperimentConfig,
    nprocs: int,
    master_addr: str,
    master_port: int,
    result_path: str,
    resume: bool = False,
) -> None:
    """Entry point for each :func:`torch.multiprocessing.spawn` worker."""
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(nprocs)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    init_process_group_from_env(config)
    try:
        result = _run_once(config, resume=resume)
        if is_main_process():
            import json

            with Path(result_path).open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "train_loss": float(result.train_loss),
                        "preempted": result.preempted,
                    },
                    handle,
                )
    finally:
        cleanup()


def _spawn(
    config: ExperimentConfig, nprocs: int, resume: bool = False
) -> TrainingResult:
    """Start ``nprocs`` workers and return rank 0's training result.

    Full metrics/checkpoints are produced inside the rank-0 worker via its own
    tracking backend; only the final loss is marshalled back to the parent for
    the CLI's summary line.
    """
    from spectro_nn.core.results import TrainingResult

    master_addr = "127.0.0.1"
    master_port = _find_free_port()

    logger.info(
        "Launching DDP via spawn: %d local worker(s), master=%s:%d",
        nprocs,
        master_addr,
        master_port,
    )

    with tempfile.NamedTemporaryFile(mode="r", suffix=".json", delete=False) as handle:
        result_path = handle.name

    try:
        mp.spawn(  # pyright: ignore[reportPrivateImportUsage] - stub gap
            _spawn_worker,
            args=(config, nprocs, master_addr, master_port, result_path, resume),
            nprocs=nprocs,
            join=True,
        )
        train_loss = 0.0
        preempted = False
        try:
            with Path(result_path).open(encoding="utf-8") as handle:
                payload = json.load(handle)
            train_loss = float(payload.get("train_loss", 0.0))
            preempted = bool(payload.get("preempted", False))
        except (OSError, ValueError):
            logger.warning("Could not read spawned rank-0 training result")
        return TrainingResult(
            train_loss=train_loss,
            val_metrics=None,
            test_metrics=None,
            preempted=preempted,
        )
    finally:
        with contextlib.suppress(OSError):
            Path(result_path).unlink()


def run_training_distributed(
    config: ExperimentConfig, resume: bool = False
) -> TrainingResult:
    """Run training under the launch plan implied by config and environment.

    * single — run directly in this process (unchanged legacy path).
    * env — this process was launched by torchrun/srun; init from env and run.
    * spawn — start one worker per local GPU and collect rank 0's result.

    ``resume=True`` continues an interrupted run from ``config.data.output_dir``
    (seeding is skipped in that path — RNG state is restored from the saved
    bundle instead, to keep the data-shuffling sequence continuing rather than
    restarting from the configured seed).
    """
    plan = resolve_plan(config)

    if plan.kind == "single":
        if not resume:
            seed_everything(config.runtime.seed)
        return _run_once(config, resume=resume)

    if plan.kind == "env":
        init_process_group_from_env(config)
        try:
            return _run_once(config, resume=resume)
        finally:
            cleanup()

    return _spawn(config, plan.nprocs, resume=resume)
