"""Flatten an :class:`EvaluationResult` into scalar tracking metrics.

Lives beside ``core.results`` because it only reshapes those DTOs: no torch,
no I/O, no tracking backend. Both ``application.trainer`` (val/test) and
``adapters.training_service`` (standalone eval) serialise through here, so a
metric carries the same key regardless of which entry point produced it.

Key shapes
----------
``{prefix}_{group}_{metric}``           summary means/stds
``{prefix}/{organ}/{metric}{variant}``  per-organ, variant in "", /input, /delta
"""

from __future__ import annotations

from spectro_nn.core.results import EvaluationResult


def serialize_comparison_metrics(
    prefix: str,
    result: EvaluationResult,
) -> dict[str, float]:
    """Flatten the output/input/delta summary means and stds."""
    summary_groups = [
        ("output_mean", result.output_metrics_mean),
        ("output_std", result.output_metrics_std),
        ("input_mean", result.input_metrics_mean),
        ("input_std", result.input_metrics_std),
        ("delta_mean", result.delta_metrics_mean),
        ("delta_std", result.delta_metrics_std),
    ]
    metrics: dict[str, float] = {}
    for group_name, values in summary_groups:
        if values is None:
            continue
        for metric_name, value in values.items():
            metrics[f"{prefix}_{group_name}_{metric_name}"] = value
    return metrics


def serialize_organ_metrics(
    prefix: str,
    result: EvaluationResult,
) -> dict[str, float]:
    """Flatten organ metric dicts into ``prefix/organ/metric`` tracking keys.

    Emits three variants per metric: output (no suffix), /input, /delta.
    """
    groups: list[tuple[str, dict[str, dict[str, float]] | None]] = [
        ("", result.organ_metrics_mean),
        ("/input", result.input_organ_metrics_mean),
        ("/delta", result.delta_organ_metrics_mean),
    ]
    out: dict[str, float] = {}
    for suffix, organ_dict in groups:
        if not organ_dict:
            continue
        for organ, metrics in organ_dict.items():
            for metric, value in metrics.items():
                out[f"{prefix}/{organ}/{metric}{suffix}"] = value
    return out


def serialize_evaluation_metrics(
    prefix: str,
    result: EvaluationResult,
) -> dict[str, float]:
    """Summary + per-organ metrics, the full set a tracking run records."""
    return {
        **serialize_comparison_metrics(prefix, result),
        **serialize_organ_metrics(prefix, result),
    }
