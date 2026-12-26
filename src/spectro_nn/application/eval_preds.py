"""``eval-preds`` workflow: a folder of prediction NPZs -> a metrics payload.

Sequences the layers. Arrays come from ``io.eval_preds_npz``, metrics
from ``core.metrics.prediction_metrics``, the search objective's terms from
``core.metrics.objective`` (the functions the evaluator scores with), and the
evaluator-format conversion from ``application.eval_preds_format``. Reporting
progress is the caller's job — pass ``on_line``; the CLI prints, a service
could log.

Raises ``FileNotFoundError`` for a missing or empty folder and ``RuntimeError``
when no sample evaluates, so the CLI can map them to exit codes.
"""

from __future__ import annotations

import functools
import json
import logging
import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import psutil

from spectro_nn.application.eval_preds_format import convert_to_evaluator_format
from spectro_nn.core.metrics.objective import (
    DEGENERATE_PENALTY_KEY,
    LESION_MIN_VOLUME_KEY,
    LESION_MIN_VOXELS_KEY,
    LESION_SIZE_EXPONENT_KEY,
    PatientObjectiveTerms,
    aggregate_objective_terms,
    compute_objective_terms,
    lesion_each_case_sums,
    weights_mapping,
)
from spectro_nn.core.metrics.prediction_metrics import (
    SampleRegions,
    _to_5d,
    sample_regions,
    volume_metrics,
)
from spectro_nn.core.preprocessing_version import observed_version
from spectro_nn.io.eval_preds_cache import InputBaselineCache
from spectro_nn.io.eval_preds_npz import (
    _BODY_MASK_KEYS,
    _LESION_MAP_KEYS,
    _PREDICTION_KEYS,
    _SEG_KEYS,
    _TARGET_KEYS,
    _load_preds_npz,
    _npz_get,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

#: Per-sample key under which a scored archive hands its ``(prediction,
#: input)`` objective terms to :func:`evaluate_prediction_folder`, which pops
#: it to aggregate the cohort — the flat payload stays plain JSON.
_OBJECTIVE_CASES = "_objective_cases"

_ObjectivePair = tuple[PatientObjectiveTerms, PatientObjectiveTerms | None]


def default_objective_params() -> dict[str, float]:
    """Objective parameters when no preset pins them: the schema defaults.

    Only the lesion parameters (``lesion_min_voxels``, the size weight and the
    degenerate penalty) change a term; the weights are carried along so the
    payload records the full set, as the evaluator reads it.
    """
    from spectro_nn.config.experiment import ObjectiveWeightsConfig

    return weights_mapping(ObjectiveWeightsConfig())


def _params_or_default(params: Mapping[str, float] | None) -> dict[str, float]:
    """``params`` as a plain dict, or :func:`default_objective_params`."""
    return dict(params) if params is not None else default_objective_params()


def _objective_case(
    volume: torch.Tensor,
    tgt: torch.Tensor,
    body_5d: torch.Tensor,
    lesion_t: torch.Tensor | None,
    params: Mapping[str, float],
) -> PatientObjectiveTerms:
    """The search objective's per-case terms, as the evaluator scores them.

    The same call as ``Evaluator._record_objective_terms`` — on the same
    physical-unit volumes — so ``other.overshoot``, ``lesion_each`` and the
    cohort ``objective_terms`` agree between the two paths.
    """
    (case,) = compute_objective_terms(
        volume,
        tgt,
        body_5d,
        lesion_t,
        min_lesion_voxels=max(1, int(params[LESION_MIN_VOXELS_KEY])),
    )
    return case


def _lesion_each_sums(
    case: PatientObjectiveTerms, params: Mapping[str, float], prefix: str = ""
) -> dict[str, float]:
    """The per-case ``lesion_each`` block as flat ``<prefix>lesion_each_*`` keys."""
    sums = lesion_each_case_sums(
        case,
        size_weight_exponent=params[LESION_SIZE_EXPONENT_KEY],
        min_volume_ml=params[LESION_MIN_VOLUME_KEY],
        degenerate_case_penalty=params[DEGENERATE_PENALTY_KEY],
    )
    return {f"{prefix}lesion_each_{name}": value for name, value in sums.items()}


def _compute_preds_sample_metrics(
    npz_path: Path,
    cnr_dilation_radius: int,
    input_key: str | None = None,
    target_key: str | None = None,
    input_cache: InputBaselineCache | None = None,
    objective_params: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Score one prediction NPZ against its ground truth.

    Args:
        npz_path: Archive holding ``inference`` plus the copied source arrays.
        cnr_dilation_radius: Dilation radius (voxels) for the CNR metrics.
        input_key: Disk key of the model input, for the ``input_*`` baseline
            metrics. ``None`` tries ``recon_noisy_act_conc`` then ``input``.
        target_key: Disk key of the ground truth — the run's
            ``data.volumes.target``. ``None`` falls back to the alias list,
            which cannot tell a ``smi_map``-trained run from a
            ``true_act_conc``-trained one when an archive carries both.
        input_cache: Where the ``input_*`` baseline is looked up and stored;
            ``None`` always recomputes it.
        objective_params: The run's ``optimization.objective_weights`` as
            :func:`weights_mapping` returns them; ``None`` takes
            :func:`default_objective_params`.

    Returns:
        The flat per-sample metric dict, plus the ``(prediction, input)``
        objective terms under ``_OBJECTIVE_CASES`` for the cohort aggregation.

    Raises:
        ValueError: A required array is missing.
    """
    import torch

    data = _load_preds_npz(npz_path)
    # Recorded per sample so a re-score over a mixed folder shows WHICH
    # archives were stale, not just a warning that scrolled past.
    preprocessing_version = observed_version(data)

    pred_np = _npz_get(data, *_PREDICTION_KEYS)
    target_keys = (target_key,) if target_key is not None else _TARGET_KEYS
    target_np = _npz_get(data, *target_keys)
    seg_np = _npz_get(data, *_SEG_KEYS)
    body_np = _npz_get(data, *_BODY_MASK_KEYS)
    lesion_np = _npz_get(data, *_LESION_MAP_KEYS)
    input_keys = (
        (input_key,) if input_key is not None else ("recon_noisy_act_conc", "input")
    )
    input_np = _npz_get(data, *input_keys)

    if pred_np is None or target_np is None or seg_np is None or body_np is None:
        missing = [
            k
            for k, v in [
                ("inference|pred", pred_np),
                ("|".join(target_keys), target_np),
                ("seg", seg_np),
                ("body", body_np),
            ]
            if v is None
        ]
        msg = f"Missing required NPZ keys {missing} in {npz_path}"
        raise ValueError(msg)

    scale_arr = _npz_get(data, "inference_target_scale")
    denorm_flag = _npz_get(data, "inference_denormalized")
    already_denormed = bool(denorm_flag) if denorm_flag is not None else False
    scale = (
        float(scale_arr) if (not already_denormed and scale_arr is not None) else None
    )

    def _apply_scale(arr: np.ndarray) -> np.ndarray:
        return (
            arr.astype(np.float32) * scale
            if scale is not None
            else arr.astype(np.float32)
        )

    # Zero outside the body, as predict_volume does since the prediction is
    # masked at inference: archives exported before that are scored the same.
    pred_np = _apply_scale(pred_np).squeeze() * (body_np.squeeze() > 0)
    target_np = _apply_scale(target_np)

    pred = torch.from_numpy(_to_5d(pred_np.squeeze()[np.newaxis, np.newaxis]))
    tgt = torch.from_numpy(_to_5d(target_np.squeeze()[np.newaxis, np.newaxis]))
    seg = torch.from_numpy(np.ascontiguousarray(seg_np.squeeze())).unsqueeze(0)
    body = torch.from_numpy(np.ascontiguousarray(body_np.squeeze())).unsqueeze(0)
    body_5d = body.unsqueeze(1).float()
    seg_5d = seg.unsqueeze(1)
    body_np_sq = body_np.squeeze()
    lesion_t = (
        torch.from_numpy(_to_5d(lesion_np.squeeze()[np.newaxis, np.newaxis]))
        if lesion_np is not None
        else None
    )
    # Every mask depends on the ground truth alone: built once, shared by the
    # prediction and the input baseline.
    regions = sample_regions(
        tgt, body_5d, body_np_sq, seg_5d, seg, lesion_t, cnr_dilation_radius
    )

    params = _params_or_default(objective_params)
    pred_case = _objective_case(pred, tgt, body_5d, lesion_t, params)
    metrics: dict[str, object] = {
        "file": str(npz_path),
        "preprocessing_version": preprocessing_version,
        **volume_metrics(pred, tgt, regions),
        **_lesion_each_sums(pred_case, params),
        "rc_lesion_ring": pred_case.values.get("ring_rc", float("nan")),
    }

    input_case: PatientObjectiveTerms | None = None
    if input_np is not None:
        inp_np = _apply_scale(input_np[:1] if input_np.ndim == 4 else input_np)
        # Everything the baseline reads: the input plus what `regions` and
        # `tgt` were built from.
        key_arrays = [inp_np, target_np, seg_np, body_np, lesion_np]
        baseline = _input_baseline(
            inp_np, tgt, regions, input_cache, key_arrays, cnr_dilation_radius
        )
        for k, v in baseline.items():
            metrics[f"input_{k}"] = v
        # Not cached: the per-lesion records do not fit the cache's flat
        # float map, and the objective terms are cheap next to the suite.
        inp = torch.from_numpy(_to_5d(inp_np.squeeze()[np.newaxis, np.newaxis]))
        input_case = _objective_case(inp, tgt, body_5d, lesion_t, params)
        metrics.update(_lesion_each_sums(input_case, params, prefix="input_"))
        metrics["input_rc_lesion_ring"] = input_case.values.get("ring_rc", float("nan"))

    pair: _ObjectivePair = (pred_case, input_case)
    metrics[_OBJECTIVE_CASES] = pair
    return metrics


def _input_baseline(
    inp_np: np.ndarray,
    tgt: torch.Tensor,
    regions: SampleRegions,
    cache: InputBaselineCache | None,
    key_arrays: list[np.ndarray | None],
    cnr_dilation_radius: int,
) -> dict[str, float]:
    """The input scored like a prediction — from ``cache`` when seen before.

    Model-independent, so every model evaluated on the same test files would
    otherwise recompute the identical numbers.
    """
    import torch

    key = None
    if cache is not None:
        key = cache.key(key_arrays, cnr_dilation_radius)
        cached = cache.get(key)
        if cached is not None:
            return cached
    inp = torch.from_numpy(_to_5d(inp_np.squeeze()[np.newaxis, np.newaxis]))
    baseline = volume_metrics(inp, tgt, regions)
    if cache is not None and key is not None:
        cache.put(key, baseline)
    return baseline


def _aggregate_preds_metrics(
    samples: list[dict[str, object]],
) -> dict[str, dict[str, float]]:
    """Compute mean ± std for every scalar metric across all samples."""
    scalar_keys = [
        k for k in samples[0] if k != "file" and isinstance(samples[0][k], float)
    ]
    result: dict[str, dict[str, float]] = {}
    for key in scalar_keys:
        vals = np.array([float(s[key]) for s in samples if key in s], dtype=np.float64)  # type: ignore[arg-type]
        valid = vals[~np.isnan(vals)]
        result[key] = {
            "mean": float(np.mean(valid)) if valid.size else float("nan"),
            "std": float(np.std(valid)) if valid.size else float("nan"),
            "n": int(valid.size),
        }
    return result


#: Progress reporter: ``(message, is_error)``. The CLI prints through tqdm, a
#: service could log — the workflow itself does no I/O to the terminal.
ProgressFn = Callable[[str, bool], None]


def discover_prediction_files(folder_preds: Path) -> list[Path]:
    """Every NPZ under ``folder_preds``, sorted. Raises if there are none."""
    if not folder_preds.exists() or not folder_preds.is_dir():
        msg = f"Prediction folder not found: {folder_preds}"
        raise FileNotFoundError(msg)
    npz_files = sorted(p for p in folder_preds.rglob("*.npz") if p.is_file())
    if not npz_files:
        msg = f"No NPZ files found in: {folder_preds}"
        raise FileNotFoundError(msg)
    return npz_files


def _sample_progress_line(
    idx: int, total: int, name: str, metrics: dict[str, object]
) -> str:
    """One progress line summarising the headline metrics for a sample."""

    def fmt(key: str) -> str:
        value = metrics.get(key, float("nan"))
        return f"{float(value):.4f}"  # type: ignore[arg-type]

    fields = " ".join(
        f"{key}={fmt(key)}"
        for key in (
            "nmae_body",
            "rc_map_kidney",
            "rc_map_lesion",
            "cnr_map_kidney",
            "cnr_map_lesion",
        )
    )
    return f"[{idx}/{total}] {name}  {fields}"


WORKER_MEMORY_BYTES = 3 * 2**30
"""What ``workers=0`` budgets per process: a full-size sample (213 x 204 x 204,
every array loaded, all masks built) peaked at 2.4 GiB, plus headroom."""


def resolve_workers(requested: int, n_files: int) -> int:
    """Worker processes for ``requested`` (``0`` = auto) over ``n_files`` files.

    Auto takes half the cores — torch still runs its own threads inside each
    worker — and no more workers than the available memory holds at
    :data:`WORKER_MEMORY_BYTES` each.
    """
    if requested > 0:
        return max(1, min(requested, n_files))
    cores = max(1, (os.cpu_count() or 1) // 2)
    by_memory = max(1, psutil.virtual_memory().available // WORKER_MEMORY_BYTES)
    return max(1, min(cores, by_memory, n_files))


def worker_threads(workers: int) -> int | None:
    """Torch threads per pool process: the cores split between the workers.

    Left to its default, every process runs a pool as wide as the machine, so
    ``workers`` processes start ``workers x cores`` threads. The per-sample
    suite is a thousand small reductions, each of which synchronises the whole
    thread team; on a many-core host that shares its CPUs with other jobs the
    oversubscribed teams spin against each other and a sample that scores in
    seconds takes minutes. ``None`` when ``OMP_NUM_THREADS`` is set: an explicit
    choice (the SLURM scripts pin 2) wins.
    """
    if os.environ.get("OMP_NUM_THREADS"):
        return None
    return max(1, (os.cpu_count() or 1) // max(1, workers))


def _limit_torch_threads(threads: int | None) -> None:
    """Pool initializer: cap torch's intra-op pool before any work runs."""
    if threads is None:
        return
    import torch

    torch.set_num_threads(threads)


_Outcome = dict[str, object] | BaseException


def _score_file(
    npz_path: Path,
    *,
    cnr_dilation_radius: int,
    input_key: str | None,
    target_key: str | None,
    input_cache: InputBaselineCache | None,
    objective_params: Mapping[str, float],
) -> dict[str, object]:
    """One archive's metrics — module level, so a worker process can unpickle it."""
    return _compute_preds_sample_metrics(
        npz_path,
        cnr_dilation_radius,
        input_key=input_key,
        target_key=target_key,
        input_cache=input_cache,
        objective_params=objective_params,
    )


def _objective_payload(
    pairs: list[_ObjectivePair | None], params: Mapping[str, float]
) -> dict[str, object]:
    """Cohort ``objective_terms`` / ``input_objective_terms`` of the scored archives.

    ``Evaluator._attach_objective_terms`` aggregates its per-case terms with
    the same function and parameters; a side no archive scored is left out.
    """
    aggregate = {
        "size_weight_exponent": params[LESION_SIZE_EXPONENT_KEY],
        "min_volume_ml": params[LESION_MIN_VOLUME_KEY],
        "degenerate_case_penalty": params[DEGENERATE_PENALTY_KEY],
    }
    payload: dict[str, object] = {"objective_params": dict(params)}
    for key, side in (("objective_terms", 0), ("input_objective_terms", 1)):
        cases = [pair[side] for pair in pairs if pair is not None]
        scored = [case for case in cases if case is not None]
        if scored:
            payload[key] = aggregate_objective_terms(scored, **aggregate)
    return payload


def _outcomes(
    npz_files: list[Path], score: Callable[[Path], dict[str, object]], workers: int
) -> Iterator[tuple[int, _Outcome]]:
    """``(file index, metrics or the exception)`` per file, as each finishes.

    One process per worker, started with ``spawn``: a forked child inherits
    torch's thread pool mid-state and can deadlock. Each process gets its
    share of the cores (:func:`worker_threads`); a full-size volume may then
    reduce in a different order than in a single process, which moves float32
    sums in the last bits (~1e-7 relative) and nothing else. Pending files are
    cancelled if the caller stops early (an exception, Ctrl-C).
    """
    if workers <= 1:
        for idx, path in enumerate(npz_files):
            try:
                yield idx, score(path)
            except Exception as exc:  # noqa: BLE001 - one bad archive must not abort
                yield idx, exc
        return
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_limit_torch_threads,
        initargs=(worker_threads(workers),),
    )
    try:
        futures: dict[Future[dict[str, object]], int] = {
            pool.submit(score, path): idx for idx, path in enumerate(npz_files)
        }
        for future in as_completed(futures):
            exc = future.exception()
            yield futures[future], (future.result() if exc is None else exc)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def evaluate_prediction_folder(
    npz_files: list[Path],
    cnr_dilation_radius: int,
    on_progress: ProgressFn | None = None,
    progress_iter: Iterable[Path] | None = None,
    *,
    input_key: str | None = None,
    target_key: str | None = None,
    workers: int = 1,
    input_cache: InputBaselineCache | None = None,
    objective_params: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Evaluate every NPZ and return the flat payload.

    ``progress_iter`` optionally wraps ``npz_files`` (a tqdm bar, say); the
    workflow steps it once per finished file. A sample that raises is recorded
    in ``errors`` and does not abort the run — one unreadable archive should
    not cost the other 200. ``input_key`` / ``target_key`` pin the disk keys
    and ``input_cache`` stores the model-independent baseline (see
    ``_compute_preds_sample_metrics``). ``workers`` scores files in that many
    processes (see :func:`resolve_workers` for ``0``); the payload is the same
    for any count, in file order. ``objective_params`` (default:
    :func:`default_objective_params`) sets the lesion parameters of the
    search objective, whose cohort terms land under ``objective_terms`` and
    ``input_objective_terms`` exactly as in the evaluator's ``metrics.json``.
    """
    report: ProgressFn = on_progress or (lambda _msg, _err=False: None)
    total = len(npz_files)
    params = _params_or_default(objective_params)
    score = functools.partial(
        _score_file,
        cnr_dilation_radius=cnr_dilation_radius,
        input_key=input_key,
        target_key=target_key,
        input_cache=input_cache,
        objective_params=params,
    )
    results: dict[int, dict[str, object]] = {}
    failures: dict[int, str] = {}
    ticks = iter(progress_iter) if progress_iter is not None else None
    if ticks is not None:
        next(ticks, None)

    outcomes = _outcomes(npz_files, score, resolve_workers(workers, total))
    for done, (idx, outcome) in enumerate(outcomes, start=1):
        name = npz_files[idx].name
        if isinstance(outcome, BaseException):
            report(f"[{done}/{total}] ERROR {name}: {outcome}", True)
            failures[idx] = f"{name}: {outcome}"
        else:
            results[idx] = outcome
            report(_sample_progress_line(done, total, name, outcome), False)
        if ticks is not None:
            next(ticks, None)

    if not results:
        msg = "No samples evaluated successfully."
        raise RuntimeError(msg)

    per_sample = [results[i] for i in sorted(results)]
    pairs = [sample.pop(_OBJECTIVE_CASES, None) for sample in per_sample]
    return {
        "n_samples": len(per_sample),
        "n_errors": len(failures),
        "errors": [failures[i] for i in sorted(failures)],
        "aggregated": _aggregate_preds_metrics(per_sample),
        "per_sample": per_sample,
        **_objective_payload(pairs, params),  # type: ignore[arg-type]
    }


def write_evaluator_outputs(
    payload: dict[str, object], output: Path
) -> tuple[Path, Path, Path]:
    """Write the flat payload plus the evaluator-format pair; return all three.

    ``output`` is honoured as the path of the FLAT payload — the schema
    README.md documents (``n_samples``, ``n_errors``, ``errors``,
    ``aggregated``, ``per_sample``) and the one ``metric_service
    .is_evalpreds_payload`` is written to read. It used to be silently
    discarded unless its basename happened to be ``metrics.json``, so
    ``--output rescore_metrics.json`` produced no such file, and the
    per-archive failure list never reached disk at all: a cohort mean over 150
    of 200 patients was indistinguishable from one over 200, with exit code 0.

    The evaluator-format pair keeps the fixed names ``metric_service`` looks
    for, but is written under a directory derived from ``output``'s stem
    rather than dropped beside it, so pointing ``--output`` into a directory
    that already holds an Evaluator's own ``metrics.json`` cannot overwrite it.
    """
    metrics, records = convert_to_evaluator_format(payload)

    payload_path = output
    evaluator_dir = (
        output.parent
        if output.name == "metrics.json"
        else output.parent / f"{output.stem}_evaluator_format"
    )
    metrics_path = evaluator_dir / "metrics.json"
    records_path = evaluator_dir / "per_sample_metrics.json"

    metrics["paths"]["inference_output_dir"] = str(metrics_path.parent)
    metrics["paths"]["per_sample_metrics_path"] = str(records_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    records_path.write_text(
        json.dumps(records, indent=2, sort_keys=True), encoding="utf-8"
    )
    if payload_path != metrics_path:
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        payload_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
    return payload_path, metrics_path, records_path
