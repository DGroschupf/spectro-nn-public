"""``ApplicationRunner``: the use-case entry the composition roots call."""

from __future__ import annotations

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.results import EvaluationResult, TrainingResult
from spectro_nn.ports.training import TrainingPort


class ApplicationRunner:
    """Use-case orchestrator for training and evaluation workflows."""

    def __init__(self, training_service: TrainingPort) -> None:
        self._training_service = training_service

    def run_training(
        self, config: ExperimentConfig, resume: bool = False
    ) -> TrainingResult:
        """Execute one full training workflow based on validated configuration."""
        return self._training_service.train(config, resume=resume)

    def run_evaluation(self, config: ExperimentConfig) -> EvaluationResult:
        """Execute one full evaluation workflow based on validated configuration."""
        return self._training_service.evaluate(config)

    def run_optimization(self, config: ExperimentConfig) -> dict[str, float]:
        """Execute one full optimization workflow based on validated configuration."""
        return self._training_service.optimize(config)
