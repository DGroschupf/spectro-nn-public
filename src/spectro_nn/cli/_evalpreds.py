"""``spectro eval-preds`` — progress reporting and the printed summary.

No model load and no inference: a fast post-hoc metric pass over a folder of
NPZ files that already contain ``inference`` plus the ground-truth keys.

Everything below is presentation. The workflow lives in
``application.eval_preds``, the metrics in
``core.metrics.prediction_metrics``, and the NPZ reading in
``io.eval_preds_npz``.
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from spectro_nn.application.eval_preds import (
    ProgressFn,
    discover_prediction_files,
    evaluate_prediction_folder,
    resolve_workers,
    write_evaluator_outputs,
)
from spectro_nn.io.eval_preds_cache import InputBaselineCache

logger = logging.getLogger(__name__)

# Printed in this order when present; the flat payload may hold more.
_SUMMARY_METRICS = (
    "ssim",
    "ssim_body",
    "dice",
    "vaa",
    "nmae_body",
    "nmae_global",
    "background_leakage",
    "background_cov",
    "gaussblurred_gradient",
    "pearson_body",
    "ccc_body",
    "wasserstein_body",
    "rc_global",
    "rc_body",
    "rc_body_voxel",
    "rc_body_hotcore",
    "rc_kidney",
    "rc_bone",
    "cnr_kidney_seg",
    "cnr_map_kidney",
    "cnr_match_kidney",
    "contrast_kidney",
    "contrast_recovery_kidney",
    "rc_map_kidney_voxel",
    "rc_map_kidney_hotcore",
    "cnr_map_lesion",
    "cnr_match_lesion",
    "contrast_lesion",
    "contrast_recovery_lesion",
    "false_hotspot",
    "overshoot_other",
    "rc_map_lesion_voxel",
    "rc_map_lesion_hotcore",
    "dice_kidney",
    "dice_lesion",
    "dice_map",
)


def _progress_reporter(
    npz_files: list[Path],
) -> tuple[ProgressFn, Iterable[Path]]:
    """A ``(report, iterable)`` pair that writes through tqdm when available.

    Plain ``print`` would be overwritten by an active tqdm bar, so progress
    lines go through ``tqdm.write``; without tqdm installed both fall back to
    the ordinary streams.
    """
    try:
        from tqdm import tqdm
    except ImportError:

        def report(msg: str, err: bool = False) -> None:
            print(msg, file=sys.stderr if err else sys.stdout)

        return report, npz_files

    def report(msg: str, err: bool = False) -> None:
        tqdm.write(msg, file=sys.stderr if err else sys.stdout)

    bar = tqdm(npz_files, desc="eval-preds", unit="npz", file=sys.stderr)
    return report, bar


def _print_summary(aggregated: dict[str, dict[str, float]]) -> None:
    """Print mean ± std (n) for every known metric the payload carries."""
    print("\nAggregate summary:")
    for metric_name in _SUMMARY_METRICS:
        agg = aggregated.get(metric_name)
        if agg is None:
            continue
        print(
            f"  {metric_name:<24s} {agg['mean']:.4f} ± {agg['std']:.4f}  (n={agg['n']})"
        )


# Cohort objective terms printed after the metric summary, when present.
_SUMMARY_TERMS = (
    "lesion_each_rc",
    "lesion_rc",
    "kidney_rc",
    "body_rc",
    "body_nmae",
    "false_positive",
    "ring_rc",
    "background",
)


def _print_objective(payload: Mapping[str, object]) -> None:
    """Print the objective's cohort penalties, prediction beside input."""
    terms = payload.get("objective_terms")
    if not isinstance(terms, Mapping):
        return
    inputs = payload.get("input_objective_terms")
    inputs = inputs if isinstance(inputs, Mapping) else {}
    print("\nObjective terms (cohort penalty, 0 is perfect):  prediction  input")
    for name in _SUMMARY_TERMS:
        value = terms.get(name)
        if value is None:
            continue
        baseline = inputs.get(name, math.nan)
        print(f"  {name:<24s} {float(value):.4f}  {float(baseline):.4f}")  # type: ignore[arg-type]


def run_eval_preds(
    folder_preds: Path,
    output: Path,
    cnr_dilation_radius: int,
    *,
    input_key: str | None = None,
    target_key: str | None = None,
    workers: int = 1,
    input_cache_dir: Path | None = None,
    objective_params: Mapping[str, float] | None = None,
) -> None:
    """Evaluate a folder of prediction NPZs and write a metrics JSON.

    ``input_key`` / ``target_key`` come from the composed config's
    ``data.volumes`` when the command is given one; ``None`` means alias
    fallback. ``workers`` is the process count (``0`` = auto);
    ``input_cache_dir`` holds the reusable ``input_*`` baseline, ``None``
    recomputes it. ``objective_params`` are the composed config's
    ``optimization.objective_weights`` (``None``: schema defaults).

    Raises ``FileNotFoundError`` for a missing/empty folder and ``RuntimeError``
    when no sample evaluates successfully; the CLI maps these to exit codes.
    """
    npz_files = discover_prediction_files(folder_preds)
    print(f"Evaluating {len(npz_files)} NPZ file(s) in {folder_preds} ...")
    print(
        f"  target key: {target_key or 'auto (alias fallback)'}  "
        f"input key: {input_key or 'auto (alias fallback)'}"
    )
    n_workers = resolve_workers(workers, len(npz_files))
    cache_note = f"input baseline cache: {input_cache_dir}" if input_cache_dir else ""
    print(f"  workers: {n_workers}  {cache_note}".rstrip())

    report, iterator = _progress_reporter(npz_files)
    payload = evaluate_prediction_folder(
        npz_files,
        cnr_dilation_radius,
        on_progress=report,
        progress_iter=iterator,
        input_key=input_key,
        target_key=target_key,
        workers=n_workers,
        input_cache=(
            InputBaselineCache(input_cache_dir) if input_cache_dir is not None else None
        ),
        objective_params=objective_params,
    )

    payload_path, metrics_path, records_path = write_evaluator_outputs(payload, output)
    print(f"\nMetrics written to {payload_path}")
    print(f"Evaluator-format metrics written to {metrics_path}")
    print(f"Evaluator-format per-sample metrics written to {records_path}")

    _print_summary(payload["aggregated"])  # type: ignore[arg-type]
    _print_objective(payload)

    # A partial cohort must not look like a complete one.
    # ``evaluate_prediction_folder`` catches every per-archive exception and
    # records it, but the flat payload carrying that list was never written and
    # the process still exited 0 — so a cohort mean over 150 of 200 patients
    # was indistinguishable from one over 200. The numbers above are still
    # written and printed; only the exit code changes, so automation notices.
    n_errors = int(payload.get("n_errors", 0) or 0)
    if n_errors:
        n_samples = int(payload.get("n_samples", 0) or 0)
        msg = (
            f"{n_errors} of {n_samples + n_errors} archives failed and are NOT "
            f"in these aggregates; see 'errors' in {payload_path}"
        )
        raise RuntimeError(msg)
