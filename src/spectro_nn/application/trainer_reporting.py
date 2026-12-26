"""Per-epoch reporting of the Trainer: metrics, traces, selection and images."""

import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from monai.data.dataloader import DataLoader
from torch import Tensor

from spectro_nn.application import distributed as dist
from spectro_nn.application.trainer_state import _model_input
from spectro_nn.application.trainer_validation import (
    OBJECTIVE_SELECTION_KEY,
    ValidationMixin,
)
from spectro_nn.config.experiment import (
    ExperimentConfig,
)
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.optimizers import (
    weight_norm,
)
from spectro_nn.io.grokking_trace import TRACE_NAME as GROKKING_TRACE_NAME

logger = logging.getLogger(__name__)


VALIDATION_TRACE_NAME = "validation_trace.jsonl"
"""Per-validation-pass sidecar, written beside the checkpoints.

One JSON line per FRESH full-volume validation pass: the selection key, the
raw and smoothed selection value, and every ``val/...`` metric of the pass —
including each ``val/objective/<term>``. The term-level record is what lets a
study be re-scored under changed objective weights without retraining; the
tracking port cannot serve it for search trials, which never flush their
metrics to the catalog.
"""


def _finite_or_none(value: object) -> float | None:
    """``float(value)`` when it is finite, else ``None``.

    A diverged epoch logs NaN/inf. Writing those into the trace as literal
    ``NaN`` produces JSON that the standard library emits happily and most
    other parsers reject, so the diagnostic file would become unreadable at
    exactly the moment it is most interesting.
    """
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class EpochReportingMixin(ValidationMixin):
    """Assemble and log each epoch's metrics and pick the selection value."""

    @staticmethod
    def _phase_train_metrics(
        phase_name: str,
        breakdown_sums: dict[str, float],
        breakdown_count: int,
        avg_epoch_loss: float,
    ) -> dict[str, float]:
        """Create canonical per-phase train metrics for tracking."""
        train_metrics = {
            f"phase/{phase_name}/{name}": value / max(breakdown_count, 1)
            for name, value in breakdown_sums.items()
        }
        train_metrics[f"phase/{phase_name}/epoch_loss"] = avg_epoch_loss
        train_metrics["train/epoch_loss"] = avg_epoch_loss
        return train_metrics

    @staticmethod
    def _train_val_gap_metrics(
        phase_name: str,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
        fast_metrics: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute optional train-vs-validation gap metrics.

        Prefers the tier-1 patch loss when it is available, because that is
        the only val number measured on the same support as the training loss.
        The full-volume tier-2 loss covers a whole scan, whose body fraction is
        far lower than a body-centred training crop's — and with the legacy
        whole-patch L1 denominator (``region_normalized_l1: false``) that alone
        changes the weighting between terms, so "train minus val" was partly
        measuring patch geometry rather than generalisation.

        ``train_val_gap/source`` records which tier the gap came from so the
        two are never silently mixed on one chart.
        """
        train_total = train_metrics.get(f"phase/{phase_name}/loss_total")
        if train_total is None:
            return {}
        patch_total = (fast_metrics or {}).get("val/patch/loss_total")
        if patch_total is not None:
            return {
                "train_val_gap/loss_total": train_total - patch_total,
                "train_val_gap/source": 1.0,  # 1 = tier-1 patch (comparable)
            }
        val_total = val_metrics.get("val/loss_total")
        if val_total is None:
            return {}
        return {
            "train_val_gap/loss_total": train_total - val_total,
            "train_val_gap/source": 2.0,  # 2 = tier-2 full volume
        }

    def _append_grokking_trace(
        self,
        config: ExperimentConfig,
        *,
        phase_name: str,
        epoch_step: int,
        train_metrics: dict[str, float],
        gap_metrics: dict[str, float],
        weight_norm_value: float,
        prune_metric: float,
    ) -> None:
        """Append one epoch to ``checkpoints/grokking_trace.jsonl``.

        A sidecar file rather than the tracking port, because the port cannot
        serve this: the sqlite adapter holds per-epoch metrics in memory and
        flushes them once, at ``end_run``. Nothing is readable while a run is
        in flight, so a live diagnostic has no source to read. One appended
        JSON line per epoch is readable by anything that can tail a file, it
        survives a crash mid-run, and it costs one write against a
        multi-minute epoch.

        Never fatal. A run must not die because a diagnostic could not be
        written — the failure is logged once and training continues.
        """
        record = {
            "step": int(epoch_step),
            "phase": str(phase_name),
            "train_loss": _finite_or_none(train_metrics.get("train/epoch_loss")),
            "weight_norm": _finite_or_none(weight_norm_value),
            "val_selection": _finite_or_none(prune_metric),
            "train_val_gap": _finite_or_none(
                gap_metrics.get("train_val_gap/loss_total")
            ),
            "lr": _finite_or_none(train_metrics.get("train/learning_rate")),
            "weight_decay": self._regulariser_fingerprint(config)[1],
            "optimizer": self._regulariser_fingerprint(config)[0],
        }
        try:
            path = Path(config.data.output_dir) / "checkpoints"
            path.mkdir(parents=True, exist_ok=True)
            with (path / GROKKING_TRACE_NAME).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except (OSError, TypeError, ValueError):
            if not self._grokking_trace_failed:
                self._grokking_trace_failed = True
                logger.warning(
                    "Could not write %s; grokking diagnostics will be "
                    "unavailable for this run. Training is unaffected.",
                    GROKKING_TRACE_NAME,
                    exc_info=True,
                )

    def _append_validation_trace(
        self,
        config: ExperimentConfig,
        *,
        phase_name: str,
        epoch_step: int,
        val_metrics: dict[str, float],
        selection: tuple[str, float, float],
    ) -> None:
        """Append one fresh validation pass to ``checkpoints/validation_trace.jsonl``.

        ``selection`` is ``(key, raw, smoothed)``. Re-reported epochs are
        skipped: their metrics are bit-identical to the last fresh pass, and
        a line per pass is what a re-scoring reads.

        Why a file: search trials opt out of catalog registration, so the
        sqlite adapter discards their per-epoch metrics at ``end_run``, and
        the trial directory is deleted when the trial ends (the optimizer
        copies this file out first). Without it a study whose objective
        weights change can only be retrained, never re-scored — which is what
        happened to search_loss_v8b.

        Non-finite values are written as ``null`` (see ``_finite_or_none``).
        Never fatal; a failure is logged once.
        """
        if not self._val_fresh:
            return
        key, raw, smoothed = selection
        record = {
            "step": int(epoch_step),
            "phase": str(phase_name),
            "selection_key": str(key),
            "selection_raw": _finite_or_none(raw),
            "selection_smoothed": _finite_or_none(smoothed),
            "metrics": {
                name: _finite_or_none(value)
                for name, value in val_metrics.items()
                if not name.startswith("val/patch/")
            },
        }
        try:
            path = Path(config.data.output_dir) / "checkpoints"
            path.mkdir(parents=True, exist_ok=True)
            with (path / VALIDATION_TRACE_NAME).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except (OSError, TypeError, ValueError):
            if not self._validation_trace_failed:
                self._validation_trace_failed = True
                logger.warning(
                    "Could not write %s; per-pass objective terms will be "
                    "unavailable for this run. Training is unaffected.",
                    VALIDATION_TRACE_NAME,
                    exc_info=True,
                )

    def _log_phase_epoch_metrics(
        self,
        config: ExperimentConfig,
        phase_name: str,
        epoch_step: int,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
        train_metrics: dict[str, float],
    ) -> tuple[dict[str, float], float]:
        """Log train/validation metrics and return prune score.

        Validation is one full-volume inference per case. Under DDP the
        unwrapped module is local, so only rank 0 pays for it and the prune
        metric is broadcast, keeping every rank's early-stopping and
        best-checkpoint decision identical.

        Under FSDP the forward is a **collective**: the parameters are sharded
        and only the wrapper's forward all-gathers them. Running it on rank 0
        alone left rank 0 in an all-gather while ranks 1..N-1 had already
        skipped ahead to ``broadcast_from_main`` below — NCCL matches
        collectives by issue order, so the job hung at the first epoch
        boundary. Every rank therefore enters the validation forward when the
        model is sharded; only rank 0 derives and logs the metrics from it.
        """
        val_metrics: dict[str, float] = {}
        prune_metric = 0.0
        sharded = dist.is_sharded(model)
        fast_metrics: dict[str, float] = {}
        if dist.is_main_process() or sharded:
            val_metrics = self._maybe_validate(
                config, model, loss_fn, device, global_epoch=epoch_step
            )
            fast_every = max(1, int(config.evaluation.fast_validation.every_n_epochs))
            if epoch_step % fast_every == 0:
                fast_metrics = self._compute_fast_validation_epoch(
                    config, model, loss_fn, device
                )
        if dist.is_main_process():
            selection_key, raw_selection = self._select_prune_metric_item(val_metrics)
            self._selection_metric_key = selection_key
            prune_metric = self._reject_non_finite_selection_metric(
                self._smooth_selection_metric(config, raw_selection),
                epoch_step,
            )
            if "val/patch/loss_total" in fast_metrics:
                self._last_fast_loss = float(fast_metrics["val/patch/loss_total"])
            gap_metrics = self._train_val_gap_metrics(
                phase_name, train_metrics, val_metrics, fast_metrics
            )
            norm = weight_norm(model)
            self._append_grokking_trace(
                config,
                phase_name=phase_name,
                epoch_step=epoch_step,
                train_metrics=train_metrics,
                gap_metrics=gap_metrics,
                weight_norm_value=norm,
                prune_metric=prune_metric,
            )
            self._append_validation_trace(
                config,
                phase_name=phase_name,
                epoch_step=epoch_step,
                val_metrics=val_metrics,
                selection=(selection_key, raw_selection, prune_metric),
            )
            self._tracking_port.log_metrics(
                {
                    **train_metrics,
                    **val_metrics,
                    **fast_metrics,
                    **gap_metrics,
                    # Regime indicator. Read together with
                    # train_val_gap/loss_total: a shrinking norm while the gap
                    # stays flat is the compression the grokking literature
                    # describes; a shrinking norm that takes the training loss
                    # with it is just underfitting. One pass over the
                    # parameters per epoch, against a multi-minute epoch.
                    "train/weight_norm": norm,
                    # The smoothed value that actually ranks checkpoints and
                    # trials; the raw pass stays under its own val/... key.
                    "val/selection_metric": prune_metric,
                },
                step=epoch_step,
            )
        prune_metric = dist.broadcast_from_main(prune_metric)
        return val_metrics, prune_metric

    @staticmethod
    def _reject_non_finite_selection_metric(value: float, epoch_step: int) -> float:
        """Map a NaN/inf selection metric to ``+inf`` so it can never win.

        A validation pass that comes back non-finite means the model diverged.
        The value must still be *reported* — a diverged architecture is a real
        observation the sampler should learn from, not an extraneous failure to
        exclude — but it must lose every comparison it enters:

        * ``inf < best_prune_metric`` is False, so ``best_model.pt`` is never
          overwritten with diverged weights and the patience counter keeps
          climbing toward early stopping;
        * ``ReduceLROnPlateau`` reads it as no improvement;
        * the pruner receives a finite-comparable worst-case instead of a NaN,
          whose comparisons are all False and would quietly read as "not worse".

        A pass that measured no weighted objective term arrives as NaN too
        (see ``_objective_validation_metrics``): nothing measured is not
        nothing wrong. This is the backstop, so no future term can resurrect a
        flawless score for a diverged model silently.
        """
        if math.isfinite(value):
            return value
        logger.error(
            "Validation selection metric is %s at epoch %d — the model has "
            "diverged. Scoring this epoch as +inf: it cannot become "
            "best_model.pt, and early stopping keeps counting.",
            value,
            epoch_step + 1,
        )
        return float("inf")

    @staticmethod
    def _select_prune_metric(val_metrics: dict[str, float]) -> float:
        """The scalar reported to the pruner and to early stopping.

        See :meth:`_select_prune_metric_item` for the precedence.
        """
        return EpochReportingMixin._select_prune_metric_item(val_metrics)[1]

    @staticmethod
    def _select_prune_metric_item(val_metrics: dict[str, float]) -> tuple[str, float]:
        """``(key, value)`` of the metric the pruner and early stopping see.

        Precedence:

        1. ``val/objective`` (``optimization.prune_metric="objective"``) —
           the study objective itself, every term of ``objective_weights``
           scored by the same code the optimizer uses for the final value, so
           the pruner ranks trials on exactly the axis the study scores on.
           Measured on search_l1_v5, the L1-based alternative below ran
           *against* the objective (rho -0.39/-0.58/-0.51 at rungs 25/75/225):
           organ L1 is minimised by predicting toward the mean, which
           undershoots activity and drives RC away from 1, so lower loss meant
           worse recovery. Its predecessor, a recovery-only sub-sum, left out
           the terms that decided about half of search-loss-v8's ranking.
        2. ``val/ref/loss_total`` (``optimization.prune_reference_loss``) — a
           fixed weighting, consistent across trials. Fixes the older failure
           where ``val/loss_total`` let each trial pick its own scale, but
           still measures L1 rather than recovery.
        3. ``val/loss_total`` — plain training runs, where the weights are
           already constant and the comparison is unambiguous.

        There is deliberately no fallback to the training loss: selecting on
        it would pick the most overfitted epoch, silently. A run without
        validation metrics is a bug and raises.
        """
        # Tier-1 (patch) metrics must never reach selection: they are measured
        # on one crop, not the full volume, and are not the quantity the study
        # scores. The precedence list below cannot name one, and this asserts
        # that a future key never sneaks in through a rename.
        patch_keys = sorted(k for k in val_metrics if k.startswith("val/patch/"))
        for key in (OBJECTIVE_SELECTION_KEY, "val/ref/loss_total", "val/loss_total"):
            if key.startswith("val/patch/"):  # pragma: no cover - guards a rename
                msg = f"selection metric {key!r} is a tier-1 patch metric"
                raise AssertionError(msg)
            if key in val_metrics:
                return key, float(val_metrics[key])
        if patch_keys:
            msg = (
                "Only tier-1 patch metrics are available for model selection "
                f"({patch_keys}). Selection requires a full-volume validation "
                "metric; patch metrics are for the loss curve only."
            )
            raise RuntimeError(msg)
        msg = (
            "No validation metric available for model selection (expected one "
            f"of val/objective, val/ref/loss_total, val/loss_total; got "
            f"{sorted(val_metrics)})"
        )
        raise RuntimeError(msg)

    @staticmethod
    def _log_epoch_loss(
        phase_name: str,
        epoch_step: int,
        total_epochs: int,
        avg_epoch_loss: float,
        breakdown_sums: dict[str, float] | None = None,
        breakdown_count: int = 1,
    ) -> None:
        """Log canonical epoch-level training loss, showing only active components."""
        active = ""
        if breakdown_sums:
            n = max(breakdown_count, 1)
            parts = [
                f"{k}={v / n:.4f}"
                for k, v in sorted(breakdown_sums.items())
                if v / n > 0 and k != "loss_total"
            ]
            if parts:
                active = "  " + "  ".join(parts)
        logger.info(
            "[%s] epoch %d/%d  train_loss=%.6f%s",
            phase_name,
            epoch_step + 1,
            total_epochs,
            avg_epoch_loss,
            active,
        )

    def _finalize_phase_epoch(
        self,
        config: ExperimentConfig,
        phase_name: str,
        epoch_step: int,
        total_epochs: int,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
        device: torch.device,
        breakdown_sums: dict[str, float],
        breakdown_count: int,
        avg_epoch_loss: float,
        extra_metrics: dict[str, float] | None = None,
    ) -> float:
        """Log all phase epoch metrics and return prune metric.

        ``extra_metrics`` (learning rate, gradient norm, epoch time, …) are
        merged into the tracking call.
        """
        train_metrics = self._phase_train_metrics(
            phase_name=phase_name,
            breakdown_sums=breakdown_sums,
            breakdown_count=breakdown_count,
            avg_epoch_loss=avg_epoch_loss,
        )
        if extra_metrics:
            train_metrics.update(extra_metrics)
        self._log_epoch_loss(
            phase_name=phase_name,
            epoch_step=epoch_step,
            total_epochs=total_epochs,
            avg_epoch_loss=avg_epoch_loss,
            breakdown_sums=breakdown_sums,
            breakdown_count=breakdown_count,
        )
        _, prune_metric = self._log_phase_epoch_metrics(
            config=config,
            phase_name=phase_name,
            epoch_step=epoch_step,
            model=model,
            loss_fn=loss_fn,
            device=device,
            train_metrics=train_metrics,
        )

        return prune_metric

    def _maybe_log_image_slice(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        device: torch.device,
        epoch_step: int,
        phase_name: str,
    ) -> None:
        """Log a mid-axial 2D slice of a validation prediction as an artifact.

        Fires every ``evaluation.log_image_every_n_epochs`` steps (1-based).
        When zero or when no cached validation data is available the method
        returns immediately.  The model is switched to eval, a single batch
        is forwarded with ``torch.no_grad``, and training modes are restored
        afterwards.
        """
        every = getattr(config.evaluation, "log_image_every_n_epochs", 0)
        if not isinstance(every, int) or every < 1:
            return
        if (epoch_step + 1) % every != 0:
            return
        if self._cached_val_dataset is None:
            return
        # Artifact logging is a rank-0-only side effect — but under FSDP the
        # forward below is a collective, so returning early on the other ranks
        # would strand rank 0 in an all-gather. Skip the whole thing on every
        # rank instead (the slice is a convenience, not a result), rather than
        # paying a sharded forward on N ranks to draw one PNG.
        if dist.is_sharded(model):
            return
        if not dist.is_main_process():
            return

        model = dist.unwrap_model(model)
        mode_snapshot = self._snapshot_training_modes(model)
        model.eval()
        try:
            loader = DataLoader(self._cached_val_dataset, batch_size=1, shuffle=False)
            batch = next(iter(loader))
            pred_input = _model_input(batch["input"].to(device))
            target_vol = batch["target"].to(device)

            with torch.no_grad():
                prediction = model(pred_input)

            def _to_slice(tensor: Tensor) -> np.ndarray:
                """Extract normalised mid-axial uint8 slice from a 5-D tensor."""
                arr = tensor[0, 0].cpu().float().numpy()
                z_mid = arr.shape[0] // 2
                sl = arr[z_mid]
                sl_min, sl_max = float(sl.min()), float(sl.max())
                if sl_max > sl_min:
                    sl = (sl - sl_min) / (sl_max - sl_min)
                return (sl * 255).astype(np.uint8)

            pred_slice = _to_slice(prediction)
            target_slice = _to_slice(target_vol)

            tag = f"epoch_{epoch_step + 1:04d}"
            self._tracking_port.log_image(
                pred_slice,
                f"images/{phase_name}/{tag}_prediction.png",
            )
            self._tracking_port.log_image(
                target_slice,
                f"images/{phase_name}/{tag}_target.png",
            )
        except Exception:  # noqa: BLE001 - image logging must never fail a run
            logger.debug(
                "Image slice logging skipped at epoch %d",
                epoch_step + 1,
                exc_info=True,
            )
        finally:
            self._restore_training_modes(mode_snapshot)
