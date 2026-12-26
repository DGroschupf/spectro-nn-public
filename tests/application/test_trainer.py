"""Unit tests for the training use-case."""

import itertools
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from spectro_nn.application import trainer as trainer_module
from spectro_nn.application import trainer_artifacts
from spectro_nn.application.trainer import (
    StepTimeBudgetError,
    Trainer,
    _step_time_budget,
)
from spectro_nn.config.experiment import LossConfig, PVCLossConfig
from spectro_nn.core.losses.composite import CompositeLoss


@pytest.fixture(autouse=True)
def _mock_save_checkpoint() -> Generator[MagicMock]:
    from unittest.mock import patch

    with patch("spectro_nn.application.trainer_checkpoints.save_state_dict") as mock:
        yield mock


@pytest.fixture(autouse=True)
def _skip_dataset_precheck() -> Generator[MagicMock]:
    """The MagicMock configs here have no real ``data.check``; bypass the
    start-of-run dataset check (its wiring is covered by
    ``test_trainer_run_ordering.py``)."""
    from unittest.mock import patch

    with patch(
        "spectro_nn.application.trainer_artifacts.run_dataset_precheck",
        return_value=None,
    ) as mock:
        yield mock


def _make_dummy_batch() -> dict[str, torch.Tensor]:
    """Return a dummy batch matching the expected training dict format."""
    return {
        "input": torch.randn(2, 1, 16, 16, 16),
        "target": torch.randn(2, 1, 16, 16, 16),
        "seg": torch.randint(0, 5, (2, 16, 16, 16), dtype=torch.long),
        "body_mask": torch.ones(2, 16, 16, 16),
    }


class TestTrainer:
    def test_trainer_initialization(self) -> None:
        """Trainer should accept ports and store them."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()

        trainer = Trainer(data_port=data_port, tracking_port=tracking_port)
        assert trainer._data_port is data_port
        assert trainer._tracking_port is tracking_port
        assert trainer._evaluator is None

    def test_trainer_stores_evaluator_when_provided(self) -> None:
        """Trainer should store injected evaluator."""
        evaluator = MagicMock()
        trainer = Trainer(
            data_port=MagicMock(),
            tracking_port=MagicMock(),
            evaluator=evaluator,
        )
        assert trainer._evaluator is evaluator

    def test_trainer_calls_data_port_load_train(self, tmp_path: Path) -> None:
        """Trainer.run should call data_port.load_train."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([_make_dummy_batch()])
        mock_dataset.__len__ = lambda self: 1
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(data_port=data_port, tracking_port=tracking_port)

        # Create a minimal valid config
        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
        config.runtime.device = "cpu"
        config.data.train_path = Path("/train")
        config.training.batch_size = 2
        config.training.num_epochs = 1
        config.training.patch_size = 16
        config.training.learning_rate = 1e-3
        config.model.name = "unet"
        config.model.in_channels = 1
        config.data.model_input_keys = ["input"]
        config.losses.pvc_weight = 1.0
        config.losses.dice_weight = 1.0

        # Since this would fail without a real model, we mock the build_model
        with pytest.raises(RuntimeError):
            # This will fail when trying to build a real model,
            # but we can verify data_port was called
            trainer.run(config)

        data_port.load_train.assert_called_once()

    def test_trainer_calls_tracking_port_start_run(self, tmp_path: Path) -> None:
        """Trainer should start a tracking run."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(data_port=data_port, tracking_port=tracking_port)

        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
        config.runtime.device = "cpu"
        config.data.train_path = Path("/train")
        config.training.batch_size = 2
        config.training.num_epochs = 1
        config.training.patch_size = 16
        config.training.learning_rate = 1e-3
        config.model.name = "unet"
        config.model.in_channels = 1
        config.data.model_input_keys = ["input"]
        config.losses.pvc_weight = 1.0
        config.losses.dice_weight = 1.0

        with pytest.raises(RuntimeError):
            trainer.run(config)

        # Verify tracking port has called start_run
        assert tracking_port.start_run.called

    def test_trainer_raises_on_input_channel_mismatch(self) -> None:
        """Trainer should fail loudly when in_channels mismatches input key count."""
        trainer = Trainer(data_port=MagicMock(), tracking_port=MagicMock())

        config = MagicMock()
        config.data.model_input_keys = ["input", "seg"]
        config.model.in_channels = 1

        with pytest.raises(ValueError, match=r"model\.in_channels"):
            trainer.run(config)

    def test_trainer_calls_evaluator_on_val_split_after_training(
        self, monkeypatch: object, tmp_path: Path
    ) -> None:
        """Trainer should invoke evaluator with split='val' when flag is enabled."""
        from unittest.mock import patch

        from spectro_nn.core.results import EvaluationResult

        evaluator = MagicMock()
        evaluator.run.return_value = EvaluationResult(
            ssim=0.9,
            dice=0.85,
            vaa=92.0,
            output_metrics_mean={"dice": 0.85},
            output_metrics_std={"dice": 0.02},
            input_metrics_mean={"dice": 0.70},
            input_metrics_std={"dice": 0.05},
            delta_metrics_mean={"dice": 0.15},
            delta_metrics_std={"dice": 0.03},
        )

        data_port = MagicMock()

        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(
            data_port=data_port,
            tracking_port=tracking_port,
            evaluator=evaluator,
        )

        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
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
        config.evaluation.val_after_training = True
        config.evaluation.final_test_after_training = False

        with patch("spectro_nn.application.trainer.build_model") as mock_build:
            mock_model = MagicMock()
            mock_model.parameters.return_value = iter([])
            mock_build.return_value = mock_model
            with patch("spectro_nn.application.trainer.CompositeLoss"):
                trainer.run(config)

        evaluator.run.assert_called_once()
        call_kwargs = evaluator.run.call_args.kwargs
        assert call_kwargs["split"] == "val"
        assert "model" in call_kwargs
        assert "loss_fn" in call_kwargs
        assert call_kwargs["save_inference"] is False

        logged_metrics = tracking_port.log_metrics.call_args.args[0]
        assert logged_metrics["val_output_mean_dice"] == pytest.approx(0.85)
        assert logged_metrics["val_input_mean_dice"] == pytest.approx(0.70)
        assert logged_metrics["val_delta_mean_dice"] == pytest.approx(0.15)

    def test_trainer_skips_test_eval_when_flag_disabled(
        self, monkeypatch: object, tmp_path: Path
    ) -> None:
        """Trainer should not run test eval when final_test_after_training is False."""
        from unittest.mock import patch

        from spectro_nn.core.results import EvaluationResult

        evaluator = MagicMock()
        evaluator.run.return_value = EvaluationResult(ssim=0.9, dice=0.85, vaa=92.0)

        data_port = MagicMock()

        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(
            data_port=data_port,
            tracking_port=tracking_port,
            evaluator=evaluator,
        )

        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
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

        with patch("spectro_nn.application.trainer.build_model") as mock_build:
            mock_model = MagicMock()
            mock_model.parameters.return_value = iter([])
            mock_build.return_value = mock_model
            with patch("spectro_nn.application.trainer.CompositeLoss"):
                result = trainer.run(config)

        evaluator.run.assert_not_called()
        assert result.val_metrics is None
        assert result.test_metrics is None

    @staticmethod
    def _identity_predict(**kwargs: object) -> torch.Tensor:
        """Stand-in for predict_volume: the first input channel, unchanged."""
        model_input = kwargs["model_input"]
        assert isinstance(model_input, torch.Tensor)
        return model_input[:, :1]

    @staticmethod
    def _validation_config() -> MagicMock:
        config = MagicMock()
        config.data.val_path = Path("/val")
        config.training.batch_size = 1
        config.training.patch_size = 8
        config.cropping.enabled = False
        config.evaluation.inference_overlap = 0.25
        config.evaluation.validate_every_n_epochs = 1
        config.optimization.prune_reference_loss = None
        config.optimization.prune_metric = "reference_loss"
        return config

    def test_validation_is_full_volume_inference_on_the_val_split(self) -> None:
        """Validation loads the deterministic split and predicts whole volumes."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._validation_config()
        data_port.load_validation.return_value = [_make_dummy_batch()]

        class FakeLoss(torch.nn.Module):
            def forward(
                self,
                prediction: torch.Tensor,
                target: torch.Tensor,
                seg: torch.Tensor,
                body_mask: torch.Tensor,
                lesion_map: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, dict[str, float]]:
                del prediction, target, seg, body_mask, lesion_map
                return torch.tensor(0.0), {"loss_total": 2.0}

        with patch(
            "spectro_nn.application.trainer_validation.predict_volume",
            side_effect=self._identity_predict,
        ) as predict:
            metrics = trainer._compute_validation_epoch(
                config=config,
                model=torch.nn.Identity(),
                loss_fn=FakeLoss(),
                device=torch.device("cpu"),
            )

        data_port.load_validation.assert_called_once_with(Path("/val"))
        # Never the training loader: no random crop, no augmentation.
        assert not hasattr(data_port, "load_fast_validation") or (
            not data_port.load_fast_validation.called
        )
        kwargs = predict.call_args.kwargs
        assert kwargs["full_volume"] is True
        assert kwargs["shifted_enabled"] is False
        assert metrics["val/loss_total"] == pytest.approx(2.0)
        assert "val/objective/body_nmae" in metrics

    def test_validation_is_deterministic_for_identical_weights(self) -> None:
        """Two passes on the same weights agree exactly — no crop lottery."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._validation_config()
        torch.manual_seed(0)
        data_port.load_validation.return_value = [
            _make_dummy_batch(),
            _make_dummy_batch(),
        ]
        loss_fn = CompositeLoss(
            LossConfig(pvc_weight=1.0, dice_weight=0.0, pvc=PVCLossConfig())
        )
        with patch(
            "spectro_nn.application.trainer_validation.predict_volume",
            side_effect=self._identity_predict,
        ):
            first = trainer._compute_validation_epoch(
                config, torch.nn.Identity(), loss_fn, torch.device("cpu")
            )
            second = trainer._compute_validation_epoch(
                config, torch.nn.Identity(), loss_fn, torch.device("cpu")
            )
        assert first == second
        assert first["val/loss_total"] > 0.0

    def test_validation_adds_fixed_weight_reference_loss(self) -> None:
        """A configured reference loss is evaluated alongside the sampled one.

        The reference number is what the Optuna pruner sees, so it must not vary
        with the trial's own loss weights — here the sampled loss reports a
        constant 2.0 while the reference reports its own, independent value.
        """
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._validation_config()
        config.optimization.prune_reference_loss = LossConfig(
            pvc_weight=1.0,
            dice_weight=0.0,
            pvc=PVCLossConfig(weight_l1_body=1.0, weight_l1_other=0.0),
        )
        data_port.load_validation.return_value = [_make_dummy_batch()]

        class FakeLoss(torch.nn.Module):
            def forward(
                self,
                prediction: torch.Tensor,
                target: torch.Tensor,
                seg: torch.Tensor,
                body_mask: torch.Tensor,
                lesion_map: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, dict[str, float]]:
                del prediction, target, seg, body_mask, lesion_map
                return torch.tensor(0.0), {"loss_total": 2.0}

        with patch(
            "spectro_nn.application.trainer_validation.predict_volume",
            side_effect=self._identity_predict,
        ):
            metrics = trainer._compute_validation_epoch(
                config=config,
                model=torch.nn.Identity(),
                loss_fn=FakeLoss(),
                device=torch.device("cpu"),
            )

        assert metrics["val/loss_total"] == pytest.approx(2.0)
        assert metrics["val/ref/loss_total"] > 0.0
        assert metrics["val/ref/loss_total"] != pytest.approx(2.0)

    def test_missing_validation_split_fails_before_training(self) -> None:
        """No validation data is a hard error at run start, never a fallback."""
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        data_port.load_validation.side_effect = FileNotFoundError("/val")
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._validation_config()
        with pytest.raises(RuntimeError, match="Validation split could not be loaded"):
            trainer._precheck_validation(config)

    def test_empty_validation_split_fails_before_training(self) -> None:
        data_port = MagicMock()
        data_port.load_validation.return_value = [_make_dummy_batch()]
        data_port.load_validation.return_value = []
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._validation_config()
        with pytest.raises(RuntimeError, match="is empty"):
            trainer._precheck_validation(config)

    def test_prune_metric_prefers_reference_loss(self) -> None:
        """Reference loss wins over the sampled composite as the prune signal."""
        selected = Trainer._select_prune_metric(
            val_metrics={"val/ref/loss_total": 0.25, "val/loss_total": 9.0},
        )
        assert selected == pytest.approx(0.25)

    def test_prune_metric_falls_back_without_reference_loss(self) -> None:
        """Plain training keeps the old signal: no reference loss configured."""
        selected = Trainer._select_prune_metric(val_metrics={"val/loss_total": 9.0})
        assert selected == pytest.approx(9.0)

    def test_prune_metric_never_falls_back_to_train_loss(self) -> None:
        """Without validation metrics selection is an error, not the train loss."""
        with pytest.raises(RuntimeError, match="No validation metric"):
            Trainer._select_prune_metric(val_metrics={})

    def test_selection_item_names_the_series_it_picked(self) -> None:
        """The optimizer scores a trial on the smoothed series only when that
        series is the objective, so it has to know which key selection used."""
        assert Trainer._select_prune_metric_item(
            {"val/objective": 0.5, "val/ref/loss_total": 0.25}
        ) == ("val/objective", 0.5)
        assert Trainer._select_prune_metric_item({"val/loss_total": 9.0}) == (
            "val/loss_total",
            9.0,
        )

    def test_prune_metric_prefers_recovery_over_reference_loss(self) -> None:
        """Recovery outranks the L1 ruler: it measures the study's own axis.

        Organ L1 is minimised by predicting toward the local mean, which
        undershoots activity and drives RC away from 1 — the opposite of what
        an |1 - RC| objective rewards, so the L1 ruler mis-ranks trials no
        matter how its weights are set.
        """
        selected = Trainer._select_prune_metric(
            val_metrics={
                "val/objective": 0.5,
                "val/ref/loss_total": 0.25,
                "val/loss_total": 9.0,
            },
        )
        assert selected == pytest.approx(0.5)


class TestObjectiveSelectionMetric:
    """The per-epoch selection metric IS the study objective.

    Its predecessor was a recovery-only sub-sum; on search-loss-v8 the terms it
    left out (contrast recovery, false hotspots, leakage) decided about half of
    the final ranking, so no checkpoint had been selected on the axis it was
    scored on. Now the trainer runs the same terms, aggregation and weighted
    sum as ``Optimizer._compute_penalties``.
    """

    @staticmethod
    def _config(prune_metric: str = "objective") -> MagicMock:
        from spectro_nn.config.experiment import ObjectiveWeightsConfig

        config = MagicMock()
        config.optimization.prune_metric = prune_metric
        config.optimization.objective_weights = ObjectiveWeightsConfig(
            kidney_rc=1.0,
            lesion_rc=1.0,
            lesion_each_rc=1.5,
            body_nmae=2.0,
            false_positive=1.0,
            lesion_min_voxels=1,
        )
        return config

    @staticmethod
    def _volumes() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        target = torch.rand(1, 1, 8, 8, 8) + 0.5
        body = torch.ones(1, 8, 8, 8)
        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        lesion_map[:, :2] = 1
        lesion_map[:, 4:6, :4, :4] = 3
        return target, body, lesion_map

    def _cases(self, scale: float) -> list[object]:
        from spectro_nn.core.metrics.objective import compute_objective_terms

        target, body, lesion_map = self._volumes()
        return compute_objective_terms(
            target * scale, target, body, lesion_map, min_lesion_voxels=1
        )

    def test_metrics_carry_every_term_and_the_selection_key(self) -> None:
        from spectro_nn.application.trainer_validation import (
            _objective_validation_metrics,
        )

        metrics = _objective_validation_metrics(self._config(), self._cases(0.6))

        assert metrics["val/objective"] == pytest.approx(metrics["val/objective/total"])
        assert metrics["val/objective/total"] == pytest.approx(
            metrics["val/objective/recovery"] + metrics["val/objective/denoise"]
        )
        for term in ("kidney_rc", "lesion_rc", "lesion_each_rc", "body_nmae"):
            assert f"val/objective/{term}" in metrics
        assert "val/objective/lesion_each_n" in metrics
        assert "val/objective/kidney_rc_n_valid" not in metrics

    def test_selection_key_only_when_the_prune_metric_asks(self) -> None:
        """Plain runs keep their curves but select on the loss as before."""
        from spectro_nn.application.trainer_validation import (
            _objective_validation_metrics,
        )

        metrics = _objective_validation_metrics(
            self._config("reference_loss"), self._cases(0.6)
        )
        assert "val/objective" not in metrics
        assert "val/objective/total" in metrics

    @pytest.mark.parametrize("name", ["recovery", "recovery_full_volume"])
    def test_the_old_recovery_names_select_the_objective(self, name: str) -> None:
        from spectro_nn.application.trainer_validation import (
            _objective_validation_metrics,
        )

        metrics = _objective_validation_metrics(self._config(name), self._cases(0.6))
        assert "val/objective" in metrics

    def test_matches_the_optimizer_formula_exactly(self) -> None:
        from spectro_nn.application.trainer_validation import (
            _objective_validation_metrics,
        )
        from spectro_nn.core.metrics.objective import (
            aggregate_objective_terms,
            objective_penalties,
            weights_mapping,
        )

        config = self._config()
        cases = self._cases(0.6)
        weights = weights_mapping(config.optimization.objective_weights)
        expected = sum(
            objective_penalties(
                aggregate_objective_terms(
                    cases,
                    size_weight_exponent=weights["lesion_size_weight_exponent"],
                    min_volume_ml=weights["lesion_min_volume_ml"],
                    degenerate_case_penalty=weights["degenerate_case_penalty"],
                ),
                weights,
            )
        )
        metrics = _objective_validation_metrics(config, cases)
        assert metrics["val/objective"] == pytest.approx(expected)

    def test_undershoot_is_penalised_where_l1_would_reward_it(self) -> None:
        """A constant fraction of the truth has a small L1 and a bad objective."""
        from spectro_nn.application.trainer_validation import (
            _objective_validation_metrics,
        )

        config = self._config()
        totals = [
            _objective_validation_metrics(config, self._cases(scale))["val/objective"]
            for scale in (1.0, 0.8, 0.6)
        ]
        assert totals[0] == pytest.approx(0.0, abs=1e-5)
        assert totals[0] < totals[1] < totals[2]

    def test_a_full_validation_pass_reports_the_objective(self) -> None:
        target, body, lesion_map = self._volumes()
        batch = {
            "input": target * 0.7,
            "target": target,
            "seg": torch.zeros(1, 8, 8, 8, dtype=torch.long),
            "body_mask": body,
            "lesion_map": lesion_map,
        }
        data_port = MagicMock()
        data_port.load_validation.return_value = [batch]
        trainer = Trainer(data_port=data_port, tracking_port=MagicMock())
        config = self._config()
        config.data.val_path = Path("/val")
        config.training.batch_size = 1
        config.training.patch_size = 8
        config.cropping.enabled = False
        config.evaluation.inference_overlap = 0.25
        config.evaluation.validate_every_n_epochs = 1
        config.optimization.prune_reference_loss = None

        class FakeLoss(torch.nn.Module):
            def forward(self, *args: object, **kwargs: object) -> tuple:
                del args, kwargs
                return torch.tensor(0.0), {"loss_total": 1.0}

        def identity(**kwargs: object) -> torch.Tensor:
            model_input = kwargs["model_input"]
            assert isinstance(model_input, torch.Tensor)
            return model_input[:, :1]

        with patch(
            "spectro_nn.application.trainer_validation.predict_volume",
            side_effect=identity,
        ):
            metrics = trainer._compute_validation_epoch(
                config=config,
                model=torch.nn.Identity(),
                loss_fn=FakeLoss(),
                device=torch.device("cpu"),
            )

        assert metrics["val/objective/kidney_rc"] == pytest.approx(0.3, abs=1e-3)
        assert metrics["val/objective/lesion_each_rc"] == pytest.approx(0.3, abs=1e-3)
        assert metrics["val/objective"] == pytest.approx(metrics["val/objective/total"])
        assert Trainer._select_prune_metric(metrics) == pytest.approx(
            metrics["val/objective"]
        )


class TestStepTimeBudget:
    """The wall-clock guard against corners whose backward pass is pathological.

    Measured motivation: on B200 / torch 2.11.0+cu130, 160 filters at patch 192
    takes 164 s for one forward+backward while 224 filters at patch 160 — more
    conv FLOPs — takes 0.79 s for a full step. The memory guard cannot see it
    because it prices bytes.
    """

    @staticmethod
    def _config(max_step_seconds: float, warmup: int = 1) -> MagicMock:
        config = MagicMock()
        config.optimization.max_step_seconds = max_step_seconds
        config.optimization.step_time_warmup_steps = warmup
        return config

    def test_disabled_by_default_budget(self) -> None:
        """A budget of 0.0 means no limit, which is the shipped default."""
        assert _step_time_budget(self._config(0.0)) == (0.0, 0)

    def test_budget_and_warmup_are_read_from_the_config(self) -> None:
        assert _step_time_budget(self._config(30.0, warmup=2)) == (30.0, 2)

    def test_distributed_runs_are_never_guarded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Raising on one rank while the others sit in a collective is a hang.

        The search gives each array task a single GPU, so the guard still
        covers the case it exists for.
        """
        monkeypatch.setattr(
            trainer_module.dist,
            "get_context",
            lambda: SimpleNamespace(enabled=True),
        )

        assert _step_time_budget(self._config(30.0)) == (0.0, 0)

    def test_the_batch_loop_trips_the_budget_after_the_warmup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A slow step aborts the epoch instead of running it to the end.

        Asserted through the real batch loop, because the point of the guard is
        that it fires after a couple of steps rather than after a full epoch.
        """
        # Every perf_counter() call advances 100 s, so each step measures
        # 100 s against the 30 s budget.
        clock = itertools.count(0.0, 100.0)
        monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: next(clock))

        model = torch.nn.Conv3d(1, 1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = MagicMock(
            return_value=(torch.zeros((), requires_grad=True), {"l1": 0.0})
        )
        batch = {
            "input": torch.zeros(1, 1, 2, 2, 2),
            "target": torch.zeros(1, 1, 2, 2, 2),
            "seg": torch.zeros(1, 1, 2, 2, 2),
            "body_mask": torch.zeros(1, 1, 2, 2, 2),
        }

        with pytest.raises(StepTimeBudgetError) as caught:
            Trainer._train_phase_epoch(
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                train_batches=[batch, batch, batch],
                device=torch.device("cpu"),
                step_budget_s=30.0,
                step_warmup=1,
            )

        # Step 0 is excused as warmup, so the guard fires on step 1 — not on
        # the very first step, which pays cuDNN algorithm selection.
        assert caught.value.step == 1
        assert caught.value.overshoot_s == pytest.approx(70.0)

    def test_slow_step_raises_with_the_overshoot(self) -> None:
        """The exception carries what the caller publishes as a constraint."""
        exc = StepTimeBudgetError(step=3, elapsed_s=164.0, budget_s=30.0)

        assert exc.step == 3
        assert exc.elapsed_s == pytest.approx(164.0)
        assert exc.budget_s == pytest.approx(30.0)
        assert exc.overshoot_s == pytest.approx(134.0)


class TestResumeState:
    def _trainer(self) -> Trainer:
        return Trainer(data_port=MagicMock(), tracking_port=MagicMock())

    def test_save_and_restore_roundtrips_model_and_counters(
        self, tmp_path: Path
    ) -> None:
        """A saved bundle restores weights, counters, and the next epoch."""
        trainer = self._trainer()
        config = MagicMock()
        config.data.output_dir = tmp_path

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        scaler = torch.amp.GradScaler(device="cpu", enabled=False)

        trainer._save_training_state(
            config,
            model,
            optimizer,
            None,
            scaler,
            epoch=2,
            best_prune_metric=0.42,
            patience_counter=1,
            epoch_losses=[1.0, 0.5, 0.25],
        )
        assert (tmp_path / "checkpoints" / "latest.pt").exists()

        fresh_model = torch.nn.Linear(4, 4)
        fresh_optimizer = torch.optim.Adam(fresh_model.parameters())
        fresh_scaler = torch.amp.GradScaler(device="cpu", enabled=False)

        start_epoch, best_prune_metric, patience_counter, epoch_losses = (
            trainer._restore_training_state(
                config, fresh_model, fresh_optimizer, None, fresh_scaler
            )
        )

        assert start_epoch == 3
        assert best_prune_metric == pytest.approx(0.42)
        assert patience_counter == 1
        assert epoch_losses == [1.0, 0.5, 0.25]
        for key, value in model.state_dict().items():
            assert torch.equal(fresh_model.state_dict()[key], value)

    @pytest.mark.parametrize(
        ("every", "epoch", "num_epochs", "expected"),
        [
            (1, 0, 10, True),  # every epoch, the default
            (1, 7, 10, True),
            (5, 0, 10, False),  # 0-based: epoch 0 is the 1st, not the 5th
            (5, 4, 10, True),
            (5, 5, 10, False),
            (5, 9, 10, True),  # last epoch of the phase always writes
            (5, 6, 7, True),
            (0, 3, 10, False),  # disabled outright (HPO trials)
            (0, 9, 10, False),  # ...including the last epoch
        ],
    )
    def test_resume_interval_gates_the_bundle_write(
        self, every: int, epoch: int, num_epochs: int, expected: bool
    ) -> None:
        """``resume_checkpoint_every`` decides which epochs write latest.pt."""
        config = MagicMock()
        config.training.resume_checkpoint_every = every

        assert (
            Trainer._should_save_resume_state(config, epoch, num_epochs, False)
            is expected
        )

    @pytest.mark.parametrize("every", [0, 1, 5])
    def test_preemption_forces_a_bundle_at_any_interval(self, every: int) -> None:
        """A shutdown signal writes latest.pt even on a skipped epoch.

        The interval trades crash-recovery granularity for I/O; it must never
        cost a graceful shutdown the state it needs to resume from.
        """
        config = MagicMock()
        config.training.resume_checkpoint_every = every

        assert Trainer._should_save_resume_state(config, 3, 10, True) is True

    def test_restore_without_saved_bundle_starts_fresh(self, tmp_path: Path) -> None:
        """--resume with no latest.pt present falls back to a fresh start."""
        trainer = self._trainer()
        config = MagicMock()
        config.data.output_dir = tmp_path

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.Adam(model.parameters())
        scaler = torch.amp.GradScaler(device="cpu", enabled=False)

        start_epoch, best_prune_metric, patience_counter, epoch_losses = (
            trainer._restore_training_state(config, model, optimizer, None, scaler)
        )

        assert start_epoch == 0
        assert best_prune_metric == float("inf")
        assert patience_counter == 0
        assert epoch_losses == []

    def test_run_with_resume_skips_overwrite_guard(self, tmp_path: Path) -> None:
        """--resume must bypass the guard even if output_dir already has artifacts."""
        from unittest.mock import patch

        data_port = MagicMock()

        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(data_port=data_port, tracking_port=tracking_port)

        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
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

        with patch("spectro_nn.application.trainer.build_model") as mock_build:
            mock_model = MagicMock()
            mock_model.parameters.return_value = iter([])
            mock_build.return_value = mock_model
            with (
                patch("spectro_nn.application.trainer.CompositeLoss"),
                patch.object(Trainer, "_guard_against_overwrite") as mock_guard,
            ):
                trainer.run(config, resume=True)

        mock_guard.assert_not_called()

    def test_run_without_resume_calls_overwrite_guard(self, tmp_path: Path) -> None:
        """The default (non-resume) path still refuses to clobber a prior run."""
        from unittest.mock import patch

        data_port = MagicMock()

        data_port.load_validation.return_value = [_make_dummy_batch()]
        tracking_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_train.return_value = mock_dataset

        trainer = Trainer(data_port=data_port, tracking_port=tracking_port)

        config = MagicMock()
        # Without a real path the artifact writers mkdir a literal
        # "MagicMock/..." tree in the CWD (tests/conftest.py guards this).
        config.data.output_dir = tmp_path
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

        with patch("spectro_nn.application.trainer.build_model") as mock_build:
            mock_model = MagicMock()
            mock_model.parameters.return_value = iter([])
            mock_build.return_value = mock_model
            with (
                patch("spectro_nn.application.trainer.CompositeLoss"),
                patch.object(Trainer, "_guard_against_overwrite") as mock_guard,
            ):
                trainer.run(config)

        mock_guard.assert_called_once_with(config)


class TestValidationSchedule:
    """evaluation.validate_every_n_epochs: refresh cadence and re-reporting."""

    @staticmethod
    def _trainer_with(values: list[dict[str, float]]) -> tuple[Trainer, dict]:
        trainer = Trainer(data_port=MagicMock(), tracking_port=MagicMock())
        calls = {"n": 0}

        def fake_compute(*_a: object, **_k: object) -> dict[str, float]:
            value = values[min(calls["n"], len(values) - 1)]
            calls["n"] += 1
            return value

        trainer._compute_validation_epoch = fake_compute  # type: ignore[method-assign]
        return trainer, calls

    @staticmethod
    def _config(every: int) -> object:
        config = MagicMock()
        config.evaluation.validate_every_n_epochs = every
        return config

    def test_refreshes_only_on_schedule(self) -> None:
        """The full-volume pass runs every N epochs, not every epoch."""
        trainer, calls = self._trainer_with(
            [{"val/loss_total": 1.0}, {"val/loss_total": 2.0}, {"val/loss_total": 3.0}]
        )
        config = self._config(every=5)

        seen = [
            trainer._maybe_validate(
                config, MagicMock(), MagicMock(), MagicMock(), global_epoch=epoch
            )["val/loss_total"]
            for epoch in range(10)
        ]

        assert calls["n"] == 2  # epochs 0 and 5 only
        # In between, the most recent metrics are re-reported unchanged.
        assert seen[:5] == [1.0] * 5
        assert seen[5:] == [2.0] * 5

    def test_every_one_refreshes_each_epoch(self) -> None:
        trainer, calls = self._trainer_with([{"val/loss_total": 1.0}])
        config = self._config(every=1)

        for epoch in range(3):
            trainer._maybe_validate(
                config, MagicMock(), MagicMock(), MagicMock(), global_epoch=epoch
            )

        assert calls["n"] == 3

    def test_re_reported_metrics_are_a_copy(self) -> None:
        """Mutating the returned dict must not corrupt the cached metrics."""
        trainer, _ = self._trainer_with([{"val/loss_total": 1.0}])
        config = self._config(every=5)
        first = trainer._maybe_validate(
            config, MagicMock(), MagicMock(), MagicMock(), global_epoch=0
        )
        first["val/loss_total"] = 99.0
        second = trainer._maybe_validate(
            config, MagicMock(), MagicMock(), MagicMock(), global_epoch=1
        )
        assert second["val/loss_total"] == pytest.approx(1.0)

    def test_roi_size_prefers_cropping_patch_size(self) -> None:
        """The sliding-window fallback ROI follows the cropping config."""
        from unittest.mock import MagicMock

        from spectro_nn.application.trainer_validation import _inference_roi_size

        config = MagicMock()
        config.cropping.enabled = True
        config.cropping.strategy = "smart"
        config.cropping.patch_size = (192, 192, 192)
        assert _inference_roi_size(config) == (192, 192, 192)

        config.cropping.enabled = False
        config.training.patch_size = 128
        assert _inference_roi_size(config) == (128, 128, 128)


class TestSelectionSmoothing:
    """The median window that ranks checkpoints, early stopping and trials."""

    @staticmethod
    def _trainer_and_config(window: int) -> tuple[Trainer, MagicMock]:
        trainer = Trainer(data_port=MagicMock(), tracking_port=MagicMock())
        config = MagicMock()
        config.evaluation.selection_smoothing_window = window
        return trainer, config

    def test_window_of_one_is_the_raw_value(self) -> None:
        trainer, config = self._trainer_and_config(window=1)
        trainer._val_fresh = True
        assert trainer._smooth_selection_metric(config, 2.0) == pytest.approx(2.0)
        assert trainer._smooth_selection_metric(config, 0.5) == pytest.approx(0.5)

    def test_median_of_last_fresh_passes_damps_one_outlier(self) -> None:
        """One bad pass (3.5 in v7b's #22 at epoch 55) must not rank the trial."""
        trainer, config = self._trainer_and_config(window=3)
        trainer._val_fresh = True
        out = [
            trainer._smooth_selection_metric(config, v) for v in (1.2, 1.3, 3.5, 1.1)
        ]
        assert out[0] == pytest.approx(1.2)  # single value: itself
        assert out[1] == pytest.approx(1.25)  # two values: their mean
        assert out[2] == pytest.approx(1.3)  # median(1.2, 1.3, 3.5)
        assert out[3] == pytest.approx(1.3)  # median(1.3, 3.5, 1.1)

    def test_re_reported_epochs_do_not_extend_the_window(self) -> None:
        """Between validations the metric is repeated; the window must not grow."""
        trainer, config = self._trainer_and_config(window=3)
        trainer._val_fresh = True
        trainer._smooth_selection_metric(config, 2.0)
        trainer._val_fresh = False
        for _ in range(4):
            assert trainer._smooth_selection_metric(config, 2.0) == pytest.approx(2.0)
        assert trainer._selection_history == [2.0]
        trainer._val_fresh = True
        assert trainer._smooth_selection_metric(config, 1.0) == pytest.approx(1.5)

    def test_maybe_validate_marks_fresh_passes_only(self) -> None:
        trainer, config = self._trainer_and_config(window=3)
        config.evaluation.validate_every_n_epochs = 2
        with patch.object(
            trainer, "_compute_validation_epoch", return_value={"val/loss_total": 1.0}
        ) as compute:
            flags = []
            for epoch in range(4):
                trainer._maybe_validate(
                    config, MagicMock(), MagicMock(), MagicMock(), global_epoch=epoch
                )
                flags.append(trainer._val_fresh)
        assert flags == [True, False, True, False]
        assert compute.call_count == 2


class TestSplitOverlapDetection:
    """Nothing compared the splits to each other, so a patient in two of them
    leaked training data straight into the reported recovery coefficients."""

    def test_distinct_patients_are_not_flagged(self) -> None:
        trainer_artifacts._report_split_overlap(
            {"train": ["patient_000", "patient_001"], "val": ["patient_002"]},
            strict=True,
        )

    def test_the_same_patient_at_two_timepoints_is_caught(self) -> None:
        """The per-scan split is how the leak happens with no name repeating."""
        with pytest.raises(RuntimeError, match="splits overlap"):
            trainer_artifacts._report_split_overlap(
                {"train": ["patient_007_t48h"], "val": ["patient_007_t168h"]},
                strict=True,
            )

    def test_a_trailing_patient_number_is_not_a_timepoint(self) -> None:
        """``patient_007`` must not reduce to ``patient`` — that would flag
        every cohort as overlapping."""
        assert trainer_artifacts._patient_stem("patient_007") == "patient_007"
        assert trainer_artifacts._patient_stem("patient_007_t96h") == "patient_007"
        assert trainer_artifacts._patient_stem("patient_007_96h") == "patient_007"

    def test_non_strict_mode_logs_instead_of_raising(self) -> None:
        """Split dirs that restart their numbering must not block every run."""
        trainer_artifacts._report_split_overlap(
            {"train": ["patient_000"], "val": ["patient_000"]}, strict=False
        )


class TestRegulariserBundleFingerprint:
    """A resume must not swap the regulariser without saying so.

    ``Adam`` and ``AdamW`` accept each other's state dicts, so a config edit
    between a crash and the resume is otherwise invisible in the log.
    """

    def _config(self, optimizer_type: str, weight_decay: float) -> SimpleNamespace:
        return SimpleNamespace(
            training=SimpleNamespace(
                optimizer_type=optimizer_type, weight_decay=weight_decay
            )
        )

    def test_fingerprint_coerces_to_picklable_scalars(self) -> None:
        name, decay = Trainer._regulariser_fingerprint(self._config("adamw", 0.01))

        assert (name, decay) == ("adamw", 0.01)
        assert isinstance(name, str)
        assert isinstance(decay, float)

    def test_unrecognised_optimizer_degrades_to_the_old_defaults(self) -> None:
        """An unbuildable name must never be recorded as the regulariser."""
        assert Trainer._regulariser_fingerprint(self._config("sgd", 0.3)) == (
            "adam",
            0.0,
        )

    @pytest.mark.parametrize("decay", [-1.0, float("nan"), float("inf")])
    def test_implausible_decay_degrades_to_the_old_defaults(self, decay: float) -> None:
        assert Trainer._regulariser_fingerprint(self._config("adamw", decay)) == (
            "adam",
            0.0,
        )

    def test_a_mock_config_still_yields_picklable_scalars(self) -> None:
        """The bundle is pickled; nothing non-primitive may reach it.

        A ``MagicMock`` config is what the resume round-trip test above hands
        in, and it coerces without raising (``__float__`` returns 1.0), so the
        guard that matters is the name check, not the try/except.
        """
        name, decay = Trainer._regulariser_fingerprint(MagicMock())

        assert isinstance(name, str)
        assert isinstance(decay, float)
        assert (name, decay) == ("adam", 0.0)

    def test_changed_regulariser_is_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        state = {"optimizer_type": "adam", "weight_decay": 0.0}

        with caplog.at_level("WARNING"):
            Trainer._warn_on_optimizer_mismatch(self._config("adamw", 0.05), state)

        assert "Resume changes the regulariser" in caplog.text

    def test_unchanged_regulariser_is_silent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        state = {"optimizer_type": "adamw", "weight_decay": 0.05}

        with caplog.at_level("WARNING"):
            Trainer._warn_on_optimizer_mismatch(self._config("adamw", 0.05), state)

        assert "Resume changes the regulariser" not in caplog.text

    def test_a_bundle_predating_the_keys_reads_as_the_old_default(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Old bundles carry no keys — they did run plain Adam with no decay."""
        with caplog.at_level("WARNING"):
            Trainer._warn_on_optimizer_mismatch(self._config("adam", 0.0), {})

        assert "Resume changes the regulariser" not in caplog.text


class TestInitFromCheckpoint:
    """Pretrained weights load, or the run stops — never silently neither.

    Training from a random init when the config asked for pretrained weights
    produces a plausible-looking run whose whole premise is wrong, and nothing
    downstream would ever reveal it.
    """

    def _config(self, path: object, *, strict: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            training=SimpleNamespace(init_from_checkpoint=path, init_from_strict=strict)
        )

    def test_no_checkpoint_configured_leaves_the_model_alone(self) -> None:
        model = torch.nn.Linear(4, 4)
        before = model.weight.detach().clone()

        Trainer._load_initial_weights(model, self._config(None))

        assert torch.equal(model.weight.detach(), before)

    def test_weights_are_actually_transferred(self, tmp_path: Path) -> None:
        source = torch.nn.Linear(4, 4)
        with torch.no_grad():
            source.weight.fill_(0.25)
        path = tmp_path / "best_model.pt"
        torch.save(source.state_dict(), path)

        target = torch.nn.Linear(4, 4)
        Trainer._load_initial_weights(target, self._config(path))

        assert torch.equal(target.weight.detach(), source.weight.detach())

    def test_a_missing_file_is_an_error_not_a_warning(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="is not a file"):
            Trainer._load_initial_weights(
                torch.nn.Linear(4, 4), self._config(tmp_path / "gone.pt")
            )

    def test_a_run_directory_is_rejected_with_a_usable_message(
        self, tmp_path: Path
    ) -> None:
        """Pointing at the directory instead of the file is the obvious slip."""
        with pytest.raises(RuntimeError, match=r"best_model\.pt"):
            Trainer._load_initial_weights(torch.nn.Linear(4, 4), self._config(tmp_path))

    def test_a_shape_mismatch_is_refused_under_strict(self, tmp_path: Path) -> None:
        path = tmp_path / "best_model.pt"
        torch.save(torch.nn.Linear(8, 8).state_dict(), path)

        with pytest.raises(RuntimeError, match="do not fit this model"):
            Trainer._load_initial_weights(torch.nn.Linear(4, 4), self._config(path))

    def test_partial_transfer_is_allowed_but_warned_about(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = torch.nn.Linear(4, 4)
        state = source.state_dict()
        del state["bias"]
        path = tmp_path / "best_model.pt"
        torch.save(state, path)

        with caplog.at_level("WARNING"):
            Trainer._load_initial_weights(
                torch.nn.Linear(4, 4), self._config(path, strict=False)
            )

        assert "Partial transfer" in caplog.text
