"""Torch-free result DTOs exchanged across every layer.

These live in ``core`` (not ``application``) so that ``ports.training`` can
type its protocol without importing the layer that implements it — the port
must stay implementable from the outside in.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EvaluationResult:
    """Structured evaluation output used for reporting and tracking.

    Legacy top-level metric fields (``ssim``, ``dice``, ``vaa``)
    represent output-vs-target means and are kept for backwards compatibility.
    Comparison summaries expose mean/std statistics across the full evaluation set.
    """

    ssim: float
    dice: float
    vaa: float
    output_metrics_mean: dict[str, float] | None = None
    output_metrics_std: dict[str, float] | None = None
    input_metrics_mean: dict[str, float] | None = None
    input_metrics_std: dict[str, float] | None = None
    delta_metrics_mean: dict[str, float] | None = None
    delta_metrics_std: dict[str, float] | None = None
    loss_metrics: dict[str, float] | None = None
    organ_metrics_mean: dict[str, dict[str, float]] | None = None
    organ_metrics_std: dict[str, dict[str, float]] | None = None
    input_organ_metrics_mean: dict[str, dict[str, float]] | None = None
    input_organ_metrics_std: dict[str, dict[str, float]] | None = None
    delta_organ_metrics_mean: dict[str, dict[str, float]] | None = None
    objective_terms: dict[str, float] | None = None
    """Cohort objective terms (``core.metrics.objective.aggregate_objective_terms``)
    of the prediction — what the optimizer scores a trial on."""
    input_objective_terms: dict[str, float] | None = None
    """The same terms for the uncorrected input, the baseline the model must beat."""
    per_sample_metrics_path: str | None = None
    inference_output_dir: str | None = None
    metrics_json_path: str | None = None
    n_samples: int | None = None
    """Cases evaluated. Every organ metric additionally carries ``<metric>_n_valid``
    (cases with a number), ``<metric>_n_absent`` (VOI missing in the input as
    well — nothing to score) and ``<metric>_n_degenerate`` (the input scored but
    the prediction produced NaN), so a missing value can never pass as a good one."""


@dataclass(slots=True)
class TrainingResult:
    """Structured training output used across orchestration layers."""

    train_loss: float
    val_metrics: EvaluationResult | None = None
    test_metrics: EvaluationResult | None = None
    preempted: bool = False
    best_selection_metric: float | None = None
    """The smoothed selection value (``val/selection_metric``) at which
    ``best_model.pt`` was written — the number the pruner and early stopping
    ranked this run on. ``None`` when no validation pass produced one."""
    selection_metric_key: str | None = None
    """Which validation series that value came from: ``val/objective``,
    ``val/ref/loss_total`` or ``val/loss_total``."""
