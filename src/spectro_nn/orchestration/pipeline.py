"""``TrainingPipeline``: train, then evaluate, then optionally optimize."""

from __future__ import annotations

from spectro_nn.application.evaluator import Evaluator
from spectro_nn.application.optimizer import Optimizer
from spectro_nn.application.trainer import Trainer
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.results import EvaluationResult, TrainingResult


class TrainingPipeline:
    """Coordinates training, evaluation, and optional optimization phases."""

    def __init__(
        self,
        trainer: Trainer,
        evaluator: Evaluator,
        optimizer: Optimizer | None = None,
    ) -> None:
        self._trainer = trainer
        self._evaluator = evaluator
        self._optimizer = optimizer

    def run_training(
        self, config: ExperimentConfig, resume: bool = False
    ) -> TrainingResult:
        """Run a training pass."""
        return self._trainer.run(config, resume=resume)

    def run_evaluation(self, config: ExperimentConfig) -> EvaluationResult:
        """Run an evaluation pass."""
        return self._evaluator.run(config, split="test")

    def run_optimization(self, config: ExperimentConfig) -> dict[str, float]:
        """Run hyperparameter optimization through the optimizer use-case."""
        if self._optimizer is None:
            raise RuntimeError("Optimizer is not configured in training pipeline")
        return self._optimizer.run(config)
