"""Port for the training and evaluation stack the runner drives."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.results import EvaluationResult, TrainingResult


@runtime_checkable
class TrainingPort(Protocol):
    """Abstract interface for training and evaluation implementations."""

    def train(self, config: ExperimentConfig, resume: bool = False) -> TrainingResult:
        """Run training with validated experiment configuration.

        ``resume=True`` continues an interrupted run from its own
        ``output_dir`` (``config.data.output_dir`` unchanged) instead of
        starting fresh.
        """
        ...

    def evaluate(self, config: ExperimentConfig) -> EvaluationResult:
        """Run evaluation with validated experiment configuration."""
        ...

    def optimize(self, config: ExperimentConfig) -> dict[str, float]:
        """Run hyperparameter optimization with validated configuration."""
        ...
