"""Cohort aggregation of the Evaluator's per-case metrics, and the metrics files."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from spectro_nn.core.metrics.objective import (
    DEGENERATE_PENALTY_KEY,
    LESION_MIN_VOLUME_KEY,
    LESION_SIZE_EXPONENT_KEY,
    PatientObjectiveTerms,
    aggregate_objective_terms,
    lesion_each_organ_block,
)
from spectro_nn.core.results import EvaluationResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _EvaluationRunState:
    """Mutable state accumulated across an evaluation run."""

    output_metric_values: dict[str, list[float]]
    input_metric_values: dict[str, list[float]]
    delta_metric_values: dict[str, list[float]]
    loss_sums: dict[str, float]
    organ_metric_values: dict[str, dict[str, list[float]]]
    input_organ_metric_values: dict[str, dict[str, list[float]]]
    per_sample_organ_metrics: list[dict[str, object]]
    loss_count: int = 0
    # Where metrics.json / per_sample_metrics.json go. Always set: recording
    # what a run measured must not depend on whether it also exported volumes.
    metrics_root: Path | None = None
    # Split directory the samples came from. Needed to tell the two dataset
    # layouts apart when deriving a patient id — see volume_roles
    # .patient_id_from_path.
    split_root: Path | None = None
    inference_root: Path | None = None
    inference_output_dir: str | None = None
    metrics_json_path: str | None = None
    per_sample_metrics_path: str | None = None
    #: Per-case objective terms of the prediction and of the uncorrected
    #: input, scored by ``core.metrics.objective`` — the trainer's validation
    #: pass runs the same function, which is what makes the final score the
    #: axis the checkpoints were selected on.
    objective_cases: list[PatientObjectiveTerms] = field(default_factory=list)
    input_objective_cases: list[PatientObjectiveTerms] = field(default_factory=list)
    #: ``objective_weights`` as a plain mapping (weights and the per-lesion
    #: parameters), resolved once per run.
    objective_params: dict[str, float] = field(default_factory=dict)


# Metrics whose ideal value is exactly 1.0 (recovery / contrast-recovery
# ratios). ``_aggregate_organ_metrics`` emits a ``<name>_absdev`` companion for
# each, holding the mean per-patient ``|1 - value|`` so cohort aggregation
# cannot cancel an overshoot against an undershoot.
_UNIT_RATIO_METRICS: frozenset[str] = frozenset(
    {
        "rc",
        "rc_voxel",
        "rc_hotcore",
        "rc_lesionmap",
        "rc_lesionmap_voxel",
        "rc_lesionmap_hotcore",
        "contrast_recovery",
    }
)


def _aggregate_metric_series(
    metric_name: str,
    values: list[float],
    input_values: list[float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Mean and std of one metric's per-patient values, plus its deviation twin.

    A ratio-to-1 metric (see ``_UNIT_RATIO_METRICS``) also yields a
    ``<name>_absdev`` entry holding ``mean_p(|1 - value_p|)`` — the deviation
    taken per patient, before averaging, so an overshooting patient cannot
    cancel an undershooting one. Patients whose value is NaN drop out of both
    aggregates; an all-NaN series yields NaN rather than a score.

    A NaN is never silently "no data": the means carry three counts so the
    objective can tell them apart —

    * ``<name>_n_valid``: patients that produced a number;
    * ``<name>_n_absent``: patients whose *input* metric is NaN as well (the
      VOI is empty, nothing to score);
    * ``<name>_n_degenerate``: patients whose input scored but whose
      prediction did not (a constant or broken output) — these must count
      against a trial, not for it.

    Without *input_values* (the input's own aggregation) every NaN is absent.
    """
    arr = np.asarray(values, dtype=np.float64)
    names = [metric_name]
    series = [arr]
    if metric_name in _UNIT_RATIO_METRICS:
        names.append(f"{metric_name}_absdev")
        series.append(np.abs(1.0 - arr))

    valid = ~np.isnan(arr)
    has_valid = bool(np.any(valid))
    means = {
        name: float(np.nanmean(col)) if has_valid else float("nan")
        for name, col in zip(names, series, strict=True)
    }
    stds = {
        name: float(np.nanstd(col)) if has_valid else float("nan")
        for name, col in zip(names, series, strict=True)
    }
    missing = ~valid
    if input_values is not None and len(input_values) == len(values):
        input_valid = ~np.isnan(np.asarray(input_values, dtype=np.float64))
        degenerate = missing & input_valid
    else:
        degenerate = np.zeros_like(missing)
    means[f"{metric_name}_n_valid"] = float(valid.sum())
    means[f"{metric_name}_n_degenerate"] = float(degenerate.sum())
    means[f"{metric_name}_n_absent"] = float((missing & ~degenerate).sum())
    return means, stds


def _paired_organ_deltas(
    output_values: dict[str, dict[str, list[float]]],
    input_values: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, float]] | None:
    """Mean per-patient (output - input), over patients where BOTH are finite.

    The delta used to subtract two cohort means that ``np.nanmean`` had formed
    independently, so a patient whose *prediction* was NaN dropped out of the
    output mean but stayed in the input mean — and failing on a patient
    therefore reported a LARGER improvement. On a four-patient example the
    reported delta was 0.245 where the honest paired value is 0.120, a 2.04x
    overstatement. A metric the input never produced also came out as
    ``delta == the raw output value``, because the missing operand defaulted
    to 0.0.

    Pairing per patient also drops the ``<metric>_n_valid`` / ``_n_absent``
    counters, whose "delta" was a difference of counts.
    """
    deltas: dict[str, dict[str, float]] = {}
    for organ, metrics in output_values.items():
        organ_inputs = input_values.get(organ) or {}
        organ_deltas = {
            metric: delta
            for metric, out_series in metrics.items()
            if (delta := _paired_delta(out_series, organ_inputs.get(metric)))
            is not None
        }
        if organ_deltas:
            deltas[organ] = organ_deltas
    return deltas or None


def _paired_delta(
    out_series: list[float], in_series: list[float] | None
) -> float | None:
    """Mean paired (output - input) of one metric; ``None`` when not pairable."""
    if in_series is None or not out_series:
        return None
    out_arr = np.asarray(out_series, dtype=np.float64)
    in_arr = np.asarray(in_series, dtype=np.float64)
    if out_arr.shape != in_arr.shape:
        return None
    paired = ~np.isnan(out_arr) & ~np.isnan(in_arr)
    if not bool(paired.any()):
        return float("nan")
    return float(np.mean(out_arr[paired] - in_arr[paired]))


def _series_length(metric_values: dict[str, list[float]]) -> int:
    """Number of evaluated cases, from the longest per-sample series."""
    return max((len(v) for v in metric_values.values()), default=0)


class AggregationMixin:
    """Fold per-case values into cohort metrics and write them out."""

    @staticmethod
    def _split_organ_subset(
        metric_subset: list[str] | None,
    ) -> set[tuple[str, str]] | None:
        """Parse 'organ.metric' entries from a subset whitelist."""
        if metric_subset is None:
            return None
        pairs: set[tuple[str, str]] = set()
        for path in metric_subset:
            if "." in path:
                organ, metric = path.split(".", 1)
                pairs.add((organ, metric))
        return pairs

    def _summarize_metric_values(
        self,
        metric_values: dict[str, list[float]],
        metric_names: tuple[str, ...],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute mean and std for each configured metric across all samples."""
        means: dict[str, float] = {}
        stds: dict[str, float] = {}

        for metric_name in metric_names:
            values = metric_values.get(metric_name, [])
            if values:
                values_np = np.asarray(values, dtype=np.float64)
                valid_mask = ~np.isnan(values_np)
                if np.any(valid_mask):
                    means[metric_name] = float(np.nanmean(values_np))
                    stds[metric_name] = float(np.nanstd(values_np))
                else:
                    means[metric_name] = float("nan")
                    stds[metric_name] = float("nan")
            else:
                means[metric_name] = 0.0
                stds[metric_name] = 0.0

        return means, stds

    def _aggregate_organ_metrics(
        self,
        organ_metric_values: dict[str, dict[str, list[float]]],
        input_organ_metric_values: dict[str, dict[str, list[float]]] | None = None,
    ) -> tuple[dict[str, dict[str, float]] | None, dict[str, dict[str, float]] | None]:
        """Aggregate organ metric lists into mean and std across patients.

        Every ratio-to-1 metric (see ``_UNIT_RATIO_METRICS``) additionally gets
        a ``<metric>_absdev`` entry holding ``mean_p(|1 - value_p|)``. Reporting
        only the cohort mean loses the distinction the search cares about:
        ``|1 - mean_p(RC_p)|`` lets an overshooting patient cancel an
        undershooting one, so a model that recovers RC 0.5 on half the cohort
        and 1.5 on the other half scores a *perfect* zero deviation. The
        per-patient aggregate cannot be gamed that way, and it is what a
        quantitative-accuracy claim actually needs. The plain mean is kept
        alongside it: mean-vs-absdev is exactly the bias-vs-accuracy split, and
        both belong in a results table.

        Args:
            organ_metric_values: ``{organ: {metric: [per-patient values]}}``
                of the prediction.
            input_organ_metric_values: The same for the input, if scored.

        Returns:
            Tuple of (means_dict, stds_dict), each {organ: {metric: value}}.
            Both are None if no organ metrics were computed.
        """
        means: dict[str, dict[str, float]] = {}
        stds: dict[str, dict[str, float]] = {}
        for organ_name, metrics_dict in organ_metric_values.items():
            organ_means: dict[str, float] = {}
            organ_stds: dict[str, float] = {}
            input_metrics = (input_organ_metric_values or {}).get(organ_name, {})
            for metric_name, values in metrics_dict.items():
                if values:
                    metric_means, metric_stds = _aggregate_metric_series(
                        metric_name, values, input_metrics.get(metric_name)
                    )
                    organ_means.update(metric_means)
                    organ_stds.update(metric_stds)
            if organ_means:
                means[organ_name] = organ_means
                stds[organ_name] = organ_stds
        if means:
            return means, stds
        return None, None

    @staticmethod
    def _inject_region_dice(
        output_mean: dict[str, float],
        output_std: dict[str, float],
        input_mean: dict[str, float],
        input_std: dict[str, float],
        delta_mean: dict[str, float],
        organ_metrics_mean: dict[str, dict[str, float]] | None,
        organ_metrics_std: dict[str, dict[str, float]] | None,
        input_organ_metrics_mean: dict[str, dict[str, float]] | None,
        input_organ_metrics_std: dict[str, dict[str, float]] | None,
        compute_dice_enabled: bool,
    ) -> None:
        """Mirror the lesion-based ``region.dice`` into the flat ``dice`` key.

        Both then hold the same ``compute_dice_map`` value — no separate
        body-threshold proxy, no recomputation of the lesion mask.

        ``dice`` stays absent from the flat dicts, exactly like ``region`` is
        absent from the organ dicts, when no lesion map was seen this run.
        """
        if not compute_dice_enabled:
            return
        if organ_metrics_mean and "dice" in organ_metrics_mean.get("region", {}):
            output_mean["dice"] = organ_metrics_mean["region"]["dice"]
            output_std["dice"] = (
                (organ_metrics_std or {}).get("region", {}).get("dice", 0.0)
            )
        if input_organ_metrics_mean and "dice" in input_organ_metrics_mean.get(
            "region", {}
        ):
            input_mean["dice"] = input_organ_metrics_mean["region"]["dice"]
            input_std["dice"] = (
                (input_organ_metrics_std or {}).get("region", {}).get("dice", 0.0)
            )
        if "dice" in output_mean and "dice" in input_mean:
            delta_mean["dice"] = output_mean["dice"] - input_mean["dice"]

    def _aggregate_metrics(
        self,
        output_metric_values: dict[str, list[float]],
        input_metric_values: dict[str, list[float]],
        delta_metric_values: dict[str, list[float]],
        metric_names: tuple[str, ...],
        loss_sums: dict[str, float],
        loss_count: int,
        organ_metric_values: dict[str, dict[str, list[float]]],
        input_organ_metric_values: dict[str, dict[str, list[float]]],
        inference_output_dir: str | None,
        metrics_json_path: str | None,
        compute_dice_enabled: bool = True,
    ) -> EvaluationResult:
        """Aggregate per-batch metric values into result object."""
        output_mean, output_std = self._summarize_metric_values(
            output_metric_values,
            metric_names,
        )
        input_mean, input_std = self._summarize_metric_values(
            input_metric_values,
            metric_names,
        )
        delta_mean, delta_std = self._summarize_metric_values(
            delta_metric_values,
            metric_names,
        )

        vaa_avg = output_mean.get("vaa", output_mean.get("vaa5", 0.0))

        organ_metrics_mean, organ_metrics_std = self._aggregate_organ_metrics(
            organ_metric_values, input_organ_metric_values
        )
        input_organ_metrics_mean, input_organ_metrics_std = (
            self._aggregate_organ_metrics(input_organ_metric_values)
        )
        self._warn_degenerate_metrics(organ_metrics_mean)
        self._inject_region_dice(
            output_mean,
            output_std,
            input_mean,
            input_std,
            delta_mean,
            organ_metrics_mean,
            organ_metrics_std,
            input_organ_metrics_mean,
            input_organ_metrics_std,
            compute_dice_enabled,
        )

        delta_organ_metrics_mean = _paired_organ_deltas(
            organ_metric_values, input_organ_metric_values
        )

        return EvaluationResult(
            ssim=output_mean.get("ssim", 0.0),
            dice=output_mean.get("dice", 0.0),
            vaa=vaa_avg,
            output_metrics_mean=output_mean,
            output_metrics_std=output_std,
            input_metrics_mean=input_mean,
            input_metrics_std=input_std,
            delta_metrics_mean=delta_mean,
            delta_metrics_std=delta_std,
            loss_metrics=(
                {key: value / loss_count for key, value in loss_sums.items()}
                if loss_count > 0
                else None
            ),
            organ_metrics_mean=organ_metrics_mean,
            organ_metrics_std=organ_metrics_std,
            input_organ_metrics_mean=input_organ_metrics_mean,
            input_organ_metrics_std=input_organ_metrics_std,
            delta_organ_metrics_mean=delta_organ_metrics_mean,
            inference_output_dir=inference_output_dir,
            metrics_json_path=metrics_json_path,
            n_samples=loss_count or _series_length(output_metric_values),
        )

    @staticmethod
    def _warn_degenerate_metrics(
        organ_metrics_mean: dict[str, dict[str, float]] | None,
    ) -> None:
        """Say out loud which metrics the prediction failed to produce."""
        if not organ_metrics_mean:
            return
        degenerate = [
            f"{organ}.{key.removesuffix('_n_degenerate')}={int(value)}"
            for organ, metrics in organ_metrics_mean.items()
            for key, value in metrics.items()
            if key.endswith("_n_degenerate") and value > 0
        ]
        if degenerate:
            logger.warning(
                "Prediction produced NaN where the input scored (degenerate "
                "cases per metric): %s",
                ", ".join(degenerate),
            )

    @staticmethod
    def _organ_metric_keys(
        organ: str,
        sources: list[tuple[str, dict[str, dict[str, float]] | None]],
    ) -> set[str]:
        result: set[str] = set()
        for _, d in sources:
            if d and organ in d:
                result.update(d[organ].keys())
        return result

    @staticmethod
    def _merge_organ(
        out_mean: dict[str, dict[str, float]] | None,
        out_std: dict[str, dict[str, float]] | None,
        inp_mean: dict[str, dict[str, float]] | None,
        inp_std: dict[str, dict[str, float]] | None,
        dlt_mean: dict[str, dict[str, float]] | None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        sources: list[tuple[str, dict[str, dict[str, float]] | None]] = [
            ("output", out_mean),
            ("output_std", out_std),
            ("input", inp_mean),
            ("input_std", inp_std),
            ("delta", dlt_mean),
        ]
        organs: set[str] = set()
        for _, d in sources:
            if d:
                organs.update(d.keys())
        return {
            organ: {
                metric: {
                    label: d[organ][metric]
                    for label, d in sources
                    if d and organ in d and metric in d[organ]
                }
                for metric in sorted(
                    AggregationMixin._organ_metric_keys(organ, sources)
                )
            }
            for organ in sorted(organs)
        }

    def _write_metrics_json(
        self,
        output_root: Path,
        split: str,
        result: EvaluationResult,
    ) -> Path:
        """Persist aggregated evaluation metrics beside inference exports."""
        metrics_path = output_root / "metrics.json"
        payload: dict[str, object] = {
            "split": split,
            "ssim": result.ssim,
            "dice": result.dice,
            "vaa": result.vaa,
            "output_metrics_mean": result.output_metrics_mean,
            "output_metrics_std": result.output_metrics_std,
            "input_metrics_mean": result.input_metrics_mean,
            "input_metrics_std": result.input_metrics_std,
            "delta_metrics_mean": result.delta_metrics_mean,
            "delta_metrics_std": result.delta_metrics_std,
            "organ_metrics": self._merge_organ(
                result.organ_metrics_mean,
                result.organ_metrics_std,
                result.input_organ_metrics_mean,
                result.input_organ_metrics_std,
                result.delta_organ_metrics_mean,
            ),
            "loss_metrics": result.loss_metrics,
            "objective_terms": result.objective_terms,
            "input_objective_terms": result.input_objective_terms,
            "paths": {
                "inference_output_dir": result.inference_output_dir,
                "per_sample_metrics_path": result.per_sample_metrics_path,
            },
        }
        metrics_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        logger.info("Metrics written to %s", metrics_path)
        return metrics_path

    def _write_per_sample_metrics_json(
        self,
        output_root: Path,
        per_sample_organ_metrics: list[dict[str, object]],
    ) -> Path:
        """Persist per-patient organ metrics beside aggregated metrics."""
        per_sample_path = output_root / "per_sample_metrics.json"
        per_sample_path.write_text(
            json.dumps(per_sample_organ_metrics, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        logger.info("Per-sample metrics written to %s", per_sample_path)
        return per_sample_path

    def _attach_objective_terms(
        self, result: EvaluationResult, state: _EvaluationRunState
    ) -> None:
        """Aggregate the per-case objective terms onto the result.

        ``organ_metrics_mean["lesion_each"]`` (and the input/delta twins) is
        REPLACED by the cohort block: the generic per-metric mean of the
        per-case sums would be a mean of numerators, not the ratio of sums
        the objective uses.
        """
        params = state.objective_params
        aggregate = {
            "size_weight_exponent": params[LESION_SIZE_EXPONENT_KEY],
            "min_volume_ml": params[LESION_MIN_VOLUME_KEY],
            "degenerate_case_penalty": params[DEGENERATE_PENALTY_KEY],
        }
        result.objective_terms = aggregate_objective_terms(
            state.objective_cases, **aggregate
        )
        result.input_objective_terms = aggregate_objective_terms(
            state.input_objective_cases, **aggregate
        )
        output_block = lesion_each_organ_block(result.objective_terms)
        input_block = lesion_each_organ_block(result.input_objective_terms)
        if result.organ_metrics_mean is not None and output_block:
            result.organ_metrics_mean["lesion_each"] = output_block
        if result.input_organ_metrics_mean is not None and input_block:
            result.input_organ_metrics_mean["lesion_each"] = input_block
        if result.delta_organ_metrics_mean is not None and output_block:
            result.delta_organ_metrics_mean["lesion_each"] = {
                key: value - input_block[key]
                for key, value in output_block.items()
                if key in input_block
            }

    def _finalize_result(
        self,
        state: _EvaluationRunState,
        metric_names: tuple[str, ...],
        split: Literal["val", "test"],
        compute_dice_enabled: bool = True,
    ) -> EvaluationResult:
        """Aggregate all collected state and write metrics metadata if configured."""
        result = self._aggregate_metrics(
            state.output_metric_values,
            state.input_metric_values,
            state.delta_metric_values,
            metric_names,
            state.loss_sums,
            state.loss_count,
            state.organ_metric_values,
            state.input_organ_metric_values,
            state.inference_output_dir,
            state.metrics_json_path,
            compute_dice_enabled,
        )
        self._attach_objective_terms(result, state)

        if state.metrics_root is not None:
            state.metrics_json_path = str(
                self._write_metrics_json(state.metrics_root, split=split, result=result)
            )
            result.metrics_json_path = state.metrics_json_path

            if state.per_sample_organ_metrics:
                state.per_sample_metrics_path = str(
                    self._write_per_sample_metrics_json(
                        state.metrics_root, state.per_sample_organ_metrics
                    )
                )
                result.per_sample_metrics_path = state.per_sample_metrics_path

        metric_parts = "  ".join(
            f"{name}={result.output_metrics_mean.get(name, 0.0):.4f}"
            for name in ("vaa5",)
            if result.output_metrics_mean and name in result.output_metrics_mean
        )
        logger.info("[%s] %s", split, metric_parts or "no metrics computed")
        if result.loss_metrics:
            loss_parts = "  ".join(
                f"{name}={value:.6f}"
                for name, value in sorted(result.loss_metrics.items())
            )
            logger.info("[%s] loss_components  %s", split, loss_parts)
        if result.organ_metrics_mean:
            for organ_name, organ_means in result.organ_metrics_mean.items():
                organ_stds = (result.organ_metrics_std or {}).get(organ_name, {})
                organ_parts = "  ".join(
                    f"{name}={organ_means[name]:.4f}±{organ_stds.get(name, 0.0):.4f}"
                    for name in sorted(organ_means)
                )
                logger.info("[%s] %s_metrics  %s", split, organ_name, organ_parts)

        return result
