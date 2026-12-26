"""Convert the flat ``eval-preds`` payload into the evaluator's metrics layout.

Pure dict reshaping between two JSON schemas: the flat per-sample records
``application.eval_preds`` produces, and the nested
``organ_metrics.{organ}.{metric}.{output,input,delta}`` layout the evaluator
writes and the frontend Compare page reads.

This used to live in ``frontend/services/eval_preds_service.py``, which meant
``cli/_evalpreds.py`` imported *frontend* code — the dependency ran backwards
through the whole architecture. The frontend now imports it from here.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from spectro_nn.core.volume_roles import patient_id_from_path

# Mapping flat eval-preds metric keys -> evaluator's nested organ layout
# ({organ: {metric: value}}).  Mirrors Evaluator._compute_organ_metrics.
_ORGAN_MAP: dict[str, tuple[str, str]] = {
    "rc_global": ("global", "rc"),
    "nmae_global": ("global", "nmae"),
    "nmae_body": ("body", "nmae"),
    "rc_body": ("body", "rc"),
    "rc_body_voxel": ("body", "rc_voxel"),
    "rc_body_hotcore": ("body", "rc_hotcore"),
    "background_leakage": ("background", "leakage"),
    "background_cov": ("background", "cov"),
    "gaussblurred_gradient": ("body", "gaussblurred_gradient"),
    "pearson_body": ("body", "pearson"),
    "ccc_body": ("body", "ccc"),
    "wasserstein_body": ("body", "wasserstein"),
    # The evaluator writes kidney.rc_seg / bone.rc_seg (evaluator.py:431,439);
    # mapping these to a bare "rc" invented a key it never emits, so the two
    # paths' metrics.json for the same model shared no recovery-coefficient row.
    "rc_kidney": ("kidney", "rc_seg"),
    "cnr_kidney_seg": ("kidney", "cnr_seg"),
    "cnr_match_kidney": ("kidney", "cnr_match"),
    "contrast_kidney": ("kidney", "contrast"),
    "contrast_recovery_kidney": ("kidney", "contrast_recovery"),
    # The objective's first two terms (objective_service.py) and the frontend's
    # top two headline pairs (metric_catalog.py) are kidney/lesion
    # rc_lesionmap. _map_organ_key returned None for them, so they were
    # silently dropped from metrics.json and per_sample_metrics.json — and the
    # Compare page fell back to a different metric under the same chart title.
    "rc_map_kidney": ("kidney", "rc_lesionmap"),
    "nmae_map_kidney": ("kidney", "nmae_map"),
    "cnr_map_kidney": ("kidney", "cnr_map"),
    "cnr_map_kidney_dilation": ("kidney", "cnr_map_dilation"),
    "rc_map_kidney_voxel": ("kidney", "rc_lesionmap_voxel"),
    "rc_map_kidney_hotcore": ("kidney", "rc_lesionmap_hotcore"),
    "cnr_smi_kidney": ("kidney", "cnr_smi"),
    "cnr_smi_kidney_dilation": ("kidney", "cnr_smi_dilation"),
    "rc_smi_kidney": ("kidney", "rc_smi"),
    "nmae_smi_kidney": ("kidney", "nmae_smi"),
    "rc_bone": ("bone", "rc_seg"),
    "cnr_match_lesion": ("lesion", "cnr_match"),
    "contrast_lesion": ("lesion", "contrast"),
    "contrast_recovery_lesion": ("lesion", "contrast_recovery"),
    "false_hotspot": ("lesion", "false_hotspot"),
    "rc_map_lesion": ("lesion", "rc_lesionmap"),
    "nmae_map_lesion": ("lesion", "nmae_map"),
    "cnr_map_lesion": ("lesion", "cnr_map"),
    "cnr_map_lesion_dilation": ("lesion", "cnr_map_dilation"),
    "rc_map_lesion_voxel": ("lesion", "rc_lesionmap_voxel"),
    "rc_map_lesion_hotcore": ("lesion", "rc_lesionmap_hotcore"),
    "cnr_smi_lesion": ("lesion", "cnr_smi"),
    "cnr_smi_lesion_dilation": ("lesion", "cnr_smi_dilation"),
    "rc_smi_lesion": ("lesion", "rc_smi"),
    "nmae_smi_lesion": ("lesion", "nmae_smi"),
    "cnr_map_combined": ("combined", "cnr_map"),
    "dice_map": ("region", "dice"),
    "cnr_smi_combined": ("combined", "cnr_smi"),
    "dice_kidney": ("kidney", "dice"),
    "dice_lesion": ("lesion", "dice"),
    "dice_smi": ("smi", "dice"),
    # The objective's two per-case blocks (Evaluator._record_objective_terms):
    # other.overshoot is the false_positive term. Without this entry it was
    # computed and then dropped, so a re-scored cohort had no spill-out term.
    "overshoot_other": ("other", "overshoot"),
    # The objective's ring_rc term (Evaluator._record_objective_terms).
    "rc_lesion_ring": ("lesion_ring", "rc"),
    # lesion_each: numerator/denominator of the size-weighted per-lesion
    # deviation, so a subset can be re-scored as sum(wsum) / sum(weight_sum).
    "lesion_each_rc_absdev_wsum": ("lesion_each", "rc_absdev_wsum"),
    "lesion_each_weight_sum": ("lesion_each", "weight_sum"),
    "lesion_each_n": ("lesion_each", "n"),
    "lesion_each_n_degenerate": ("lesion_each", "n_degenerate"),
    "lesion_each_n_excluded": ("lesion_each", "n_excluded"),
}

#: Cohort objective terms the flat payload carries and ``metrics.json`` copies,
#: under the evaluator's names.
_OBJECTIVE_TERM_KEYS = ("objective_terms", "input_objective_terms")

# Flat eval-preds scalar keys -> evaluator scalar metric names.
_SCALAR_MAP: dict[str, str] = {
    "ssim": "ssim",
    "ssim_body": "ssim_body",
    "dice": "dice",
    "vaa": "vaa",
}


def _map_organ_key(base: str) -> tuple[str, str] | None:
    if base in _ORGAN_MAP:
        return _ORGAN_MAP[base]
    if base.startswith("kidney_left_"):
        return ("kidney_left", base[len("kidney_left_") :])
    if base.startswith("kidney_right_"):
        return ("kidney_right", base[len("kidney_right_") :])
    if base.startswith("lesion_"):
        parts = base.split("_", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return (f"lesion_{parts[1]}", parts[2])
    return None


def _nan_mean_std(values: list[float]) -> tuple[float, float]:
    """Population mean/std over non-NaN values (matches evaluator aggregation)."""
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid))


def _split_sample(sample: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Split one flat per-sample dict into (output, input) scalar maps."""
    out_s: dict[str, float] = {}
    in_s: dict[str, float] = {}
    for key, value in sample.items():
        if key == "file" or not isinstance(value, (int, float)):
            continue
        if key.startswith("input_"):
            in_s[key[len("input_") :]] = float(value)
        else:
            out_s[key] = float(value)
    return out_s, in_s


def _aggregate_flat(
    per_sample: list[dict[str, Any]],
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, tuple[float, float]],
    dict[str, tuple[float, float]],
]:
    """Aggregate flat per-sample dicts into (output, input, delta) mean/std maps."""
    out_vals: dict[str, list[float]] = defaultdict(list)
    in_vals: dict[str, list[float]] = defaultdict(list)
    delta_vals: dict[str, list[float]] = defaultdict(list)
    for sample in per_sample:
        out_s, in_s = _split_sample(sample)
        for key, value in out_s.items():
            out_vals[key].append(value)
            if key in in_s:
                delta_vals[key].append(value - in_s[key])
        for key, value in in_s.items():
            in_vals[key].append(value)
    return (
        {k: _nan_mean_std(v) for k, v in out_vals.items()},
        {k: _nan_mean_std(v) for k, v in in_vals.items()},
        {k: _nan_mean_std(v) for k, v in delta_vals.items()},
    )


def _organ_record(scalars: dict[str, float]) -> dict[str, dict[str, float]]:
    """Group a flat scalar map into evaluator's {organ: {metric: value}} layout."""
    organ: dict[str, dict[str, float]] = {}
    for base, value in scalars.items():
        mapped = _map_organ_key(base)
        if mapped is not None:
            organ.setdefault(mapped[0], {})[mapped[1]] = value
    return organ


Agg = dict[str, tuple[float, float]]


def _summary_metrics(out_agg: Agg, in_agg: Agg, dlt_agg: Agg) -> dict[str, Agg]:
    """Split the flat aggregates into the six output/input/delta mean+std dicts."""
    groups: dict[str, Agg] = {
        "output": {},
        "input": {},
        "delta": {},
    }
    for source, agg in (("output", out_agg), ("input", in_agg), ("delta", dlt_agg)):
        for flat, name in _SCALAR_MAP.items():
            if flat in agg:
                groups[source][name] = agg[flat]
    return groups


def _organ_metrics(out_agg: Agg, in_agg: Agg, dlt_agg: Agg) -> dict[str, Any]:
    """Regroup the flat aggregates into ``{organ: {metric: {variant: value}}}``."""
    organ_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for flat in set(out_agg) | set(in_agg) | set(dlt_agg):
        mapped = _map_organ_key(flat)
        if not mapped:
            continue
        organ, metric = mapped
        entry: dict[str, float] = {}
        if flat in out_agg:
            entry["output"], entry["output_std"] = out_agg[flat]
        if flat in in_agg:
            entry["input"], entry["input_std"] = in_agg[flat]
        if flat in dlt_agg:
            entry["delta"] = dlt_agg[flat][0]
        if entry:
            organ_metrics.setdefault(organ, {})[metric] = entry
    return organ_metrics


def _cohort_lesion_each(
    organ_metrics: dict[str, Any], flat_payload: dict[str, Any]
) -> None:
    """Put the cohort ``lesion_each`` block where the per-case means went.

    What ``Evaluator._attach_objective_terms`` does: the generic per-metric
    mean of the per-case sums is a mean of numerators, not the ratio of sums
    the objective uses, so the means are replaced by the block derived from
    ``objective_terms`` (the per-case spreads stay). Imported here, not at
    module level: the rest of this module is torch-free dict reshaping.
    """
    terms = flat_payload.get("objective_terms")
    if not isinstance(terms, dict):
        return
    from spectro_nn.core.metrics.objective import lesion_each_organ_block

    output = lesion_each_organ_block(terms)
    inputs = lesion_each_organ_block(flat_payload.get("input_objective_terms") or {})
    block: dict[str, dict[str, float]] = {
        name: {k: v for k, v in entry.items() if k.endswith("_std")}
        for name, entry in organ_metrics.get("lesion_each", {}).items()
    }
    for name, value in output.items():
        block.setdefault(name, {})["output"] = value
        if name in inputs:
            block[name]["delta"] = value - inputs[name]
    for name, value in inputs.items():
        block.setdefault(name, {})["input"] = value
    organ_metrics["lesion_each"] = {k: v for k, v in sorted(block.items()) if v}


def _archive_root(per_sample: list[dict[str, Any]]) -> Path | None:
    """The folder the archives were found under: their deepest common directory."""
    parents = [
        str(Path(s["file"]).parent)
        for s in per_sample
        if isinstance(s.get("file"), str)
    ]
    try:
        return Path(os.path.commonpath(parents)) if parents else None
    except ValueError:  # mixed absolute/relative paths: no common root
        return None


def _case_id(path: Path, root: Path | None) -> str:
    """The case an archive scores, named as the evaluator names it.

    ``root`` is the common folder of all scored archives. In the flat layout
    ``spectro infer`` writes, every archive sits directly in it and the case is
    the stem; in per-patient subfolders it is the folder
    (:func:`patient_id_from_path`). The ``_pred`` suffix ``spectro infer`` and
    the evaluator's export append is dropped, so the id joins the evaluator's
    own per-sample records of the same case.
    """
    return patient_id_from_path(path, root).removesuffix("_pred")


def _per_sample_records(per_sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One ``{sample_idx, patient_id, output, input}`` record per sample."""
    records: list[dict[str, Any]] = []
    # Passing each file's grandparent as the split root (the previous fix)
    # never matched the flat layout, so every case was still named after the
    # folder ("test") — and the frontend pivots per-patient tables with
    # aggfunc="mean", collapsing the cohort into one averaged row.
    root = _archive_root(per_sample)
    for idx, sample in enumerate(per_sample):
        out_s, in_s = _split_sample(sample)
        file_obj = sample.get("file")
        patient_id = (
            _case_id(Path(file_obj), root) if isinstance(file_obj, str) else None
        )
        records.append(
            {
                "sample_idx": idx,
                "patient_id": patient_id,
                "output": _organ_record(out_s),
                "input": _organ_record(in_s),
            }
        )
    return records


def convert_to_evaluator_format(
    flat_payload: dict[str, Any],
    split: str = "test",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert a flat eval-preds payload into evaluator's metrics.json layout.

    Returns ``(metrics_dict, per_sample_records)`` matching the structures the
    frontend ``metric_service`` reads (``output_metrics_mean``,
    ``organ_metrics.{organ}.{metric}.{output,output_std,input,...}`` and the
    per-sample ``{sample_idx, patient_id, output, input}`` records). A payload
    that carries the search objective's cohort terms passes them on as
    ``objective_terms`` / ``input_objective_terms``, as the evaluator writes.
    """
    per_sample = flat_payload.get("per_sample") or []
    aggregates = _aggregate_flat(per_sample)
    summary = _summary_metrics(*aggregates)
    organ_metrics = _organ_metrics(*aggregates)
    _cohort_lesion_each(organ_metrics, flat_payload)

    def means(source: str) -> dict[str, float]:
        return {name: pair[0] for name, pair in summary[source].items()}

    def stds(source: str) -> dict[str, float]:
        return {name: pair[1] for name, pair in summary[source].items()}

    output_mean = means("output")
    metrics: dict[str, Any] = {
        "split": split,
        "ssim": output_mean.get("ssim", 0.0),
        "dice": output_mean.get("dice", 0.0),
        "vaa": output_mean.get("vaa", 0.0),
        "output_metrics_mean": output_mean,
        "output_metrics_std": stds("output"),
        "input_metrics_mean": means("input"),
        "input_metrics_std": stds("input"),
        "delta_metrics_mean": means("delta"),
        "delta_metrics_std": stds("delta"),
        "organ_metrics": organ_metrics,
        "loss_metrics": None,
        "paths": {
            "inference_output_dir": None,
            "per_sample_metrics_path": None,
        },
    }
    for key in _OBJECTIVE_TERM_KEYS:
        if isinstance(flat_payload.get(key), dict):
            metrics[key] = flat_payload[key]
    return metrics, _per_sample_records(per_sample)


def write_evaluator_format(
    flat_output: Path,
    out_dir: Path | None = None,
    split: str = "test",
) -> tuple[Path, Path]:
    """Read a flat eval-preds JSON and emit evaluator-format JSONs beside it.

    Writes ``metrics.json`` and ``per_sample_metrics.json`` into ``out_dir``
    (defaults to the flat file's directory) so the frontend Compare page can
    load them via ``metric_service``.  Returns the two written paths.
    """
    out_dir = out_dir or flat_output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(flat_output.read_text(encoding="utf-8"))
    metrics, records = convert_to_evaluator_format(payload, split=split)

    metrics_path = out_dir / "metrics.json"
    per_sample_path = out_dir / "per_sample_metrics.json"
    metrics["paths"]["per_sample_metrics_path"] = str(per_sample_path)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    per_sample_path.write_text(
        json.dumps(records, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metrics_path, per_sample_path
