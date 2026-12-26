"""training_log_service: training loss read back from job logs."""

from __future__ import annotations

import pandas as pd
import pytest

from spectro_ui.services import (
    training_log_service,
)


def test_extract_training_loss_standard_epoch() -> None:
    log = (
        "2026-08-21 14:02:15 [info     ] [train] epoch 1/500  "
        "train_loss=0.045231  pvc_loss_l1_body=0.0321\n"
        "2026-08-21 14:03:15 [info     ] [train] epoch 2/500  "
        "train_loss=0.039812  pvc_loss_l1_body=0.0280\n"
        "2026-08-21 14:03:30 [info     ] Saved checkpoint to checkpoints/latest.pt\n"
    )
    info = training_log_service.extract_training_loss(log)
    assert info is not None
    assert info.loss == pytest.approx(0.039812)
    assert info.epoch == 2
    assert info.total_epochs == 500
    assert info.phase == "train"


def test_extract_training_loss_variants() -> None:
    # Phase with spaces/parens
    info_long = training_log_service.extract_training_loss(
        "[train (long)] epoch 42/1000  train_loss=0.001234\n"
    )
    assert info_long is not None
    assert info_long.loss == pytest.approx(0.001234)
    assert info_long.epoch == 42
    assert info_long.total_epochs == 1000
    assert info_long.phase == "train (long)"

    # Scientific notation
    info_sci = training_log_service.extract_training_loss(
        "epoch 10/100  train_loss=1.5e-4\n"
    )
    assert info_sci is not None
    assert info_sci.loss == pytest.approx(0.00015)
    assert info_sci.epoch == 10
    assert info_sci.total_epochs == 100

    # HPO trial completion
    info_trial = training_log_service.extract_training_loss(
        "2026-08-21 14:05:00 [info     ] [trial 3] completed  "
        "train_loss=0.045231  val_vaa=0.85231\n"
    )
    assert info_trial is not None
    assert info_trial.loss == pytest.approx(0.045231)
    assert info_trial.trial == 3

    # Final training complete
    info_final = training_log_service.extract_training_loss(
        "2026-08-21 14:10:00 [info     ] Training complete  final_loss=0.008912\n"
    )
    assert info_final is not None
    assert info_final.loss == pytest.approx(0.008912)

    # Empty / non-matching
    assert training_log_service.extract_training_loss("") is None
    assert training_log_service.extract_training_loss("Some other log output\n") is None


def test_build_loss_chart() -> None:

    df = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.1, 0.05, 0.02]})
    chart_log = training_log_service.build_loss_chart(df, scale_type="Log")
    assert chart_log is not None
    chart_lin = training_log_service.build_loss_chart(df, scale_type="Linear")
    assert chart_lin is not None
