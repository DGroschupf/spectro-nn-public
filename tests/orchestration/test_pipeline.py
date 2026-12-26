"""Unit tests for training pipeline orchestration."""

from unittest.mock import MagicMock

import pytest

from spectro_nn.orchestration.pipeline import TrainingPipeline


class TestTrainingPipeline:
    def test_run_training_calls_trainer(self) -> None:
        """run_training should delegate to trainer and return its result."""
        trainer = MagicMock()
        expected_result = MagicMock()
        trainer.run.return_value = expected_result
        evaluator = MagicMock()

        pipeline = TrainingPipeline(trainer=trainer, evaluator=evaluator)
        config = MagicMock()

        result = pipeline.run_training(config)

        trainer.run.assert_called_once_with(config, resume=False)
        assert result is expected_result

    def test_run_training_forwards_resume_flag(self) -> None:
        """run_training should pass resume=True through to the trainer."""
        trainer = MagicMock()
        evaluator = MagicMock()
        pipeline = TrainingPipeline(trainer=trainer, evaluator=evaluator)
        config = MagicMock()

        pipeline.run_training(config, resume=True)

        trainer.run.assert_called_once_with(config, resume=True)

    def test_run_evaluation_calls_evaluator(self) -> None:
        """run_evaluation should delegate to evaluator and return its result."""
        trainer = MagicMock()
        evaluator = MagicMock()
        expected_result = MagicMock()
        evaluator.run.return_value = expected_result

        pipeline = TrainingPipeline(trainer=trainer, evaluator=evaluator)
        config = MagicMock()

        result = pipeline.run_evaluation(config)

        evaluator.run.assert_called_once_with(config, split="test")
        assert result is expected_result

    def test_run_optimization_calls_optimizer(self) -> None:
        """run_optimization should delegate to optimizer when configured."""
        trainer = MagicMock()
        evaluator = MagicMock()
        optimizer = MagicMock()
        expected_params = {"learning_rate": 1e-3}
        optimizer.run.return_value = expected_params

        pipeline = TrainingPipeline(
            trainer=trainer,
            evaluator=evaluator,
            optimizer=optimizer,
        )
        config = MagicMock()

        result = pipeline.run_optimization(config)

        optimizer.run.assert_called_once_with(config)
        assert result == expected_params

    def test_run_optimization_raises_without_optimizer(self) -> None:
        """run_optimization should fail loudly when optimizer is not configured."""
        trainer = MagicMock()
        evaluator = MagicMock()
        pipeline = TrainingPipeline(trainer=trainer, evaluator=evaluator)

        with pytest.raises(RuntimeError, match="Optimizer is not configured"):
            pipeline.run_optimization(MagicMock())
