"""Checkpoints and the resume bundle of the Trainer."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
from torch import optim
from torch.amp.grad_scaler import GradScaler

from spectro_nn.application import distributed as dist
from spectro_nn.application.trainer_state import TrainerState
from spectro_nn.config.experiment import (
    ExperimentConfig,
)
from spectro_nn.io.model_io import (
    load_training_state,
    read_checkpoint_state_dict,
    save_state_dict,
    save_training_state,
)

logger = logging.getLogger(__name__)


class CheckpointMixin(TrainerState):
    """Write and restore model weights and the ``latest.pt`` resume bundle."""

    def _save_model_checkpoint(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        filename: str,
    ) -> None:
        # Gather the full (unsharded) weights first: under FSDP this is a
        # collective every rank must enter, so it precedes the rank-0 guard.
        # For DDP / single-process it just returns the replicated state dict.
        state_dict = dist.gather_full_state_dict(model)
        # Only rank 0 owns disk writes; replicas hold identical weights.
        if not dist.is_main_process():
            return
        save_dir = config.data.output_dir / "checkpoints"
        path = save_state_dict(state_dict, save_dir, filename)
        logger.info("Saved %s checkpoint to %s", filename, path)

        # Record the checkpoint path with the tracking backend so the run gets
        # registered and its per-epoch loss timeline is persisted (the catalog
        # stores only the path). HPO trials need this to surface their training
        # curves in the catalog.
        self._tracking_port.log_artifact(path, artifact_path="models")

    def _save_training_state(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        optimizer: optim.Optimizer | None,
        scheduler: optim.lr_scheduler.LRScheduler | None,
        scaler: GradScaler,
        epoch: int,
        best_prune_metric: float,
        patience_counter: int,
        epoch_losses: list[float],
    ) -> None:
        """Save the resume bundle ``latest.pt``.

        It holds weights, optimizer/scheduler/scaler state, early-stopping
        counters, loss history and RNG state.

        Collective under FSDP, like :meth:`_save_model_checkpoint` — every rank
        must call this together so sharded model/optimizer state can be
        gathered before rank 0 writes ``latest.pt``.
        """
        model_state = dist.gather_full_state_dict(model)
        optim_state = (
            dist.gather_full_optim_state_dict(model, optimizer)
            if optimizer is not None
            else None
        )
        if not dist.is_main_process():
            return
        optimizer_type, weight_decay = self._regulariser_fingerprint(config)
        state = {
            "model": model_state,
            "optimizer": optim_state,
            # Adam and AdamW share a state-dict layout (exp_avg, exp_avg_sq,
            # step), so resuming one into the other loads cleanly and silently
            # changes the regulariser. Recording which one wrote the bundle is
            # what lets _restore_training_state say so.
            "optimizer_type": optimizer_type,
            "weight_decay": weight_decay,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_prune_metric": best_prune_metric,
            "patience_counter": patience_counter,
            "epoch_losses": epoch_losses,
            "selection_history": list(self._selection_history),
            "rng": dist.capture_rng_state(),
        }
        save_dir = config.data.output_dir / "checkpoints"
        path = save_training_state(save_dir, state)
        logger.info("Saved training-resume state to %s", path)

    @staticmethod
    def _warn_on_optimizer_mismatch(
        config: ExperimentConfig,
        state: Mapping[str, object],
    ) -> None:
        """Log when a resume changes the regulariser out from under the run.

        Adam and AdamW load each other's state dicts without complaint, so a
        config edit between the crash and the resume would otherwise swap the
        regulariser mid-run with nothing in the log to explain the kink in the
        loss curve. Bundles written before these keys existed report the old
        defaults, which is what they in fact used.
        """
        was_type = str(state.get("optimizer_type", "adam"))
        was_decay = float(cast(float, state.get("weight_decay", 0.0)))
        now_type, now_decay = TrainerState._regulariser_fingerprint(config)
        if was_type == now_type and was_decay == now_decay:
            return
        logger.warning(
            "Resume changes the regulariser: bundle was trained with "
            "%s(wd=%.3g), this run is configured as %s(wd=%.3g). The optimizer "
            "moment state loads regardless — the weight-norm trajectory before "
            "and after this epoch is not one experiment.",
            was_type,
            was_decay,
            now_type,
            now_decay,
        )

    def _restore_training_state(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        optimizer: optim.Optimizer | None,
        scheduler: optim.lr_scheduler.LRScheduler | None,
        scaler: GradScaler,
    ) -> tuple[int, float, int, list[float]]:
        """Restore model, optimizer, scheduler, scaler and RNG from ``latest.pt``.

        Returns ``(start_epoch, best_prune_metric, patience_counter,
        epoch_losses)`` for the caller to resume the loop with; falls back to a
        fresh start, with a warning, when no bundle exists.
        """
        checkpoint_dir = config.data.output_dir / "checkpoints"
        try:
            state = load_training_state(checkpoint_dir)
        except FileNotFoundError:
            logger.warning(
                "--resume given but no latest.pt found under %s; starting fresh",
                checkpoint_dir,
            )
            return 0, float("inf"), 0, []

        dist.load_full_state_dict_into_model(model, state["model"])
        self._warn_on_optimizer_mismatch(config, state)
        if optimizer is not None and state.get("optimizer") is not None:
            dist.scatter_full_optim_state_dict(model, optimizer, state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        dist.restore_rng_state(state["rng"])
        # Older bundles predate the smoothing window; they resume with an
        # empty history, which only widens the first few medians after resume.
        self._selection_history = [float(v) for v in state.get("selection_history", [])]

        start_epoch = int(state["epoch"]) + 1
        logger.info("Resumed training from epoch %d", start_epoch)
        return (
            start_epoch,
            float(state["best_prune_metric"]),
            int(state["patience_counter"]),
            list(state["epoch_losses"]),
        )

    @staticmethod
    def _should_save_resume_state(
        config: ExperimentConfig,
        epoch: int,
        num_epochs: int,
        preempted: bool,
    ) -> bool:
        """Whether this epoch writes the ``latest.pt`` resume bundle.

        Rank-uniform by construction — every input is identical on every rank —
        because the write it gates is an FSDP collective that all ranks must
        enter together.

        A preemption always writes: the interval trades crash-recovery
        granularity for I/O, never the correctness of a graceful shutdown.
        """
        if preempted:
            return True
        every = config.training.resume_checkpoint_every
        if every <= 0:
            return False
        # ``epoch`` is 0-based, so +1 makes every=1 write each epoch and every=N
        # write on the Nth. The last epoch of the phase always writes, so a
        # completed phase leaves a loadable bundle whatever the interval is.
        return (epoch + 1) % every == 0 or epoch + 1 == num_epochs

    @staticmethod
    def _load_best_weights(checkpoint_dir: Path, final_model: torch.nn.Module) -> None:
        """Load ``best_model.pt`` into ``final_model`` on every rank."""
        best_ckpt = checkpoint_dir / "best_model.pt"
        if not (isinstance(best_ckpt, Path) and best_ckpt.exists()):
            return
        try:
            # FSDP-aware: the plain load_checkpoint would call load_state_dict
            # outside the FULL_STATE_DICT context, which is wrong for a sharded
            # module. Same helper the resume path already uses.
            dist.load_full_state_dict_into_model(
                final_model,
                read_checkpoint_state_dict(checkpoint_dir, "best_model"),
            )
            if dist.is_main_process():
                logger.info("Loaded best_model weights into final model")
        except FileNotFoundError:
            if dist.is_main_process():
                logger.warning("best_model checkpoint not found; using current weights")
