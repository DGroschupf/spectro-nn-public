"""Call-order contract of ``Trainer.run``.

The dataset precheck is call 0, ahead of ``_guard_against_overwrite``, which
precedes ``tracking_port.start_run`` — so a broken dataset or a refused run
never leaves a half-created tracking run or clobbered artifacts behind.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from spectro_nn.application.trainer import Trainer


@pytest.fixture(autouse=True)
def _no_checkpoint_io() -> Iterator[None]:
    with patch("spectro_nn.application.trainer_checkpoints.save_state_dict"):
        yield


def _config(output_dir: Path) -> MagicMock:
    config = MagicMock()
    # A MagicMock output_dir makes `output_dir / "checkpoints"` a MagicMock
    # too, and the artifact writers then mkdir a literal
    # "MagicMock/mock.data.output_dir.__truediv__()/<id>" tree in the CWD.
    config.data.output_dir = output_dir
    config.runtime.device = "cpu"
    config.data.train_path = Path("/train")
    config.training.batch_size = 1
    config.training.num_epochs = 1
    config.training.patch_size = 16
    config.training.learning_rate = 1e-3
    config.model.name = "unet"
    config.model.in_channels = 1
    config.data.model_input_keys = ["input"]
    config.losses.pvc_weight = 1.0
    config.losses.dice_weight = 1.0
    config.evaluation.val_after_training = False
    config.evaluation.final_test_after_training = False
    return config


def _run_with_call_log(output_dir: Path) -> list[str]:
    data_port = MagicMock()
    data_port.load_validation.return_value = [MagicMock()]
    dataset = MagicMock()
    dataset.__iter__ = lambda self: iter([])
    dataset.__len__ = lambda self: 0
    data_port.load_train.return_value = dataset

    parent = MagicMock()
    tracking_port = MagicMock()
    parent.attach_mock(tracking_port, "tracking")

    check_port = MagicMock()
    trainer = Trainer(
        data_port=data_port, tracking_port=tracking_port, dataset_check_port=check_port
    )
    with (
        patch("spectro_nn.application.trainer.build_model") as build,
        patch("spectro_nn.application.trainer.CompositeLoss"),
        patch.object(Trainer, "_guard_against_overwrite") as guard,
        patch(
            "spectro_nn.application.trainer_artifacts.run_dataset_precheck",
            return_value=None,
        ) as precheck,
    ):
        model = MagicMock()
        model.parameters.return_value = iter([])
        build.return_value = model
        parent.attach_mock(guard, "guard")
        parent.attach_mock(precheck, "precheck")
        trainer.run(_config(output_dir))
    precheck.assert_called_once()
    assert precheck.call_args.args[1] is check_port
    return [c[0] for c in parent.mock_calls]


def test_overwrite_guard_precedes_start_run(tmp_path: Path) -> None:
    calls = _run_with_call_log(tmp_path)
    assert calls.index("guard") < calls.index("tracking.start_run")


def test_dataset_precheck_is_the_first_call(tmp_path: Path) -> None:
    calls = _run_with_call_log(tmp_path)
    assert calls[0] == "precheck"
    assert calls.index("precheck") < calls.index("guard")


def test_failing_precheck_touches_neither_guard_nor_tracking(tmp_path: Path) -> None:
    from spectro_nn.application.data_precheck import DatasetCheckError

    data_port = MagicMock()
    tracking_port = MagicMock()
    trainer = Trainer(
        data_port=data_port, tracking_port=tracking_port, dataset_check_port=MagicMock()
    )
    report = MagicMock()
    report.errors = (MagicMock(code="missing_key"),)
    report.render.return_value = "broken"
    with (
        patch.object(Trainer, "_guard_against_overwrite") as guard,
        patch(
            "spectro_nn.application.trainer_artifacts.run_dataset_precheck",
            side_effect=DatasetCheckError(report),
        ),
        pytest.raises(DatasetCheckError),
    ):
        trainer.run(_config(tmp_path))
    guard.assert_not_called()
    tracking_port.start_run.assert_not_called()
    data_port.load_train.assert_not_called()
