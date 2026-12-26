"""``TrainingResult.train_loss`` is an epoch mean, not one mini-batch.

``Trainer._run_training_loop`` used to return ``final_loss``, which
``_train_phase_epoch`` sets to ``loss.item()`` of whichever batch came last --
its own docstring calls that value ``final_batch_loss``. With batch_size 4 on
3D patches it carries the full batch-to-batch noise, and it is what reached
the study's tracking run (via Optimizer's best-metrics holder) and the
"Training complete final_loss=..." line, as though it described the run.

Every other consumer -- the per-epoch log, ``train/epoch_loss``, the
``phase.<name>.final_epoch_loss`` tag -- already used the epoch mean, which is
also all-reduced across ranks.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from spectro_nn.application.trainer import Trainer


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The MagicMock config's ``data.output_dir`` resolves to a relative path;
    keep the traces the loop writes there out of the repository."""
    monkeypatch.chdir(tmp_path)


#: Deliberately skewed: the last batch is far from the mean, so the two
#: candidate answers cannot be confused.
BATCH_LOSSES = (1.0, 2.0, 9.0)


class _PassthroughModel(nn.Module):
    """One trainable scalar, so the optimizer has a parameter to step."""

    def __init__(self) -> None:
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.shift


class _ScriptedLoss(nn.Module):
    """Returns ``BATCH_LOSSES`` in order, one per batch."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        seg: torch.Tensor,
        body_mask: torch.Tensor,
        lesion_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        value = BATCH_LOSSES[self.calls % len(BATCH_LOSSES)]
        self.calls += 1
        # Keep it attached to the graph so backward() has something to do.
        return prediction.sum() * 0.0 + self.anchor.sum() * 0.0 + value, {}


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input": torch.zeros(1, 1, 4, 4, 4),
        "target": torch.zeros(1, 1, 4, 4, 4),
        "seg": torch.zeros(1, 4, 4, 4),
        "body_mask": torch.ones(1, 4, 4, 4),
    }


def _run_one_epoch() -> tuple[float, list[float]]:
    _trainer, last_loss, epoch_losses = _train_one_epoch()
    return last_loss, epoch_losses


def _train_one_epoch() -> tuple[Trainer, float, list[float]]:
    model = _PassthroughModel()
    trainer = Trainer(data_port=MagicMock(), tracking_port=MagicMock())

    # Validation is not under test; give selection a constant to chew on. The
    # stub marks the pass fresh, as the real _maybe_validate does, so the
    # selection window and best_model bookkeeping see it.
    def _validate(*_args: object, **_kwargs: object) -> dict[str, float]:
        trainer._val_fresh = True
        return {"val/loss_total": 0.5}

    trainer._maybe_validate = _validate  # type: ignore[method-assign]
    trainer._compute_fast_validation_epoch = lambda *a, **k: {}  # type: ignore[method-assign]
    # Checkpoint writing is not under test either.
    trainer._save_model_checkpoint = lambda *a, **k: None  # type: ignore[method-assign]

    config = MagicMock()
    config.training.use_amp = False
    config.training.gradient_clip_norm = float("inf")
    config.training.resume_checkpoint_every = 1
    config.runtime.distributed = "none"

    last_loss, epoch_losses, preempted = trainer._run_training_loop(
        config=config,
        num_epochs=1,
        epoch_offset=0,
        phase_name="train",
        model=model,
        loss_fn=_ScriptedLoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
        train_batches=[_batch() for _ in BATCH_LOSSES],
        device=torch.device("cpu"),
    )
    assert not preempted
    return trainer, last_loss, epoch_losses


def test_the_loop_records_what_best_model_was_selected_on() -> None:
    """The optimizer scores a trial on this pair, so the loop must leave it."""
    trainer, _, _ = _train_one_epoch()

    assert trainer._best_selection_metric == pytest.approx(0.5)
    assert trainer._selection_metric_key == "val/loss_total"


def test_every_fresh_pass_reaches_the_validation_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop hands the trace the pass's metrics and both selection values."""
    calls: list[dict[str, object]] = []

    def spy(self: Trainer, config: object, **kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(Trainer, "_append_validation_trace", spy)
    _train_one_epoch()

    (call,) = calls
    assert call["epoch_step"] == 0
    assert call["val_metrics"] == {"val/loss_total": 0.5}
    assert call["selection"] == ("val/loss_total", 0.5, 0.5)


def test_the_reported_loss_is_the_epoch_mean() -> None:
    last_loss, _ = _run_one_epoch()

    assert last_loss == pytest.approx(sum(BATCH_LOSSES) / len(BATCH_LOSSES))


def test_it_is_not_the_final_mini_batch() -> None:
    last_loss, _ = _run_one_epoch()

    assert last_loss != pytest.approx(BATCH_LOSSES[-1])


def test_it_agrees_with_the_recorded_epoch_history() -> None:
    """The same number the phase.<name>.final_epoch_loss tag publishes."""
    last_loss, epoch_losses = _run_one_epoch()

    assert epoch_losses == [pytest.approx(last_loss)]
