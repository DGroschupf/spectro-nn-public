"""The search objective: one definition for pruning, selection and the trial score.

:func:`compute_objective_terms` computes the per-case terms as masked means on
the GPU, cheap enough for every validation pass. The cohort aggregation and the
weighted sum are plain Python, so the trainer and the optimizer add exactly the
same numbers. An absent region contributes nothing. A present region whose
value is not finite scores ``degenerate_case_penalty``. The two cases are told
apart by scoring the target against itself. ``lesion_each_rc`` weights every
lesion by ``max(V, lesion_min_volume_ml) ** -lesion_size_weight_exponent``.
Rationale: docs/decisions/0004-one-objective.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import Tensor

from spectro_nn.core.dosimetry.grid import VOXEL_VOLUME_ML
from spectro_nn.core.filters import peri_lesion_ring
from spectro_nn.core.labels import LESION_MAP_KIDNEY_LABELS, LESION_MIN_LABEL
from spectro_nn.core.metrics.metrics import (
    compute_background_leakage,
    compute_cnr_region,
    compute_contrast_recovery,
    compute_false_hotspot,
    compute_hotcore_rc,
    compute_nmae_body,
    compute_recovery_coefficient,
    compute_voxelwise_rc,
)

# ---------------------------------------------------------------------------
# Vocabulary. Term names ARE the weight keys of ``ObjectiveWeightsConfig``, so
# the weighted sum is a dictionary product and a term cannot be scored under
# one name and weighted under another.
# ---------------------------------------------------------------------------

#: Ratio-to-1 terms: the penalty is the per-case ``|1 - value|``, averaged.
RATIO_TERMS: tuple[str, ...] = (
    "kidney_rc",
    "kidney_rc_hotcore",
    "kidney_rc_voxel",
    "lesion_rc",
    "lesion_rc_hotcore",
    "lesion_rc_voxel",
    "body_rc",
    "body_rc_voxel",
    "kidney_crc",
    "lesion_crc",
    "ring_rc",
)

#: Already-a-penalty terms (0 is perfect): averaged as they are.
ERROR_TERMS: tuple[str, ...] = (
    "kidney_cnr_match",
    "lesion_cnr_match",
    "body_nmae",
    "global_nmae",
    "background",
    "false_positive",
)

#: Weighted mean of ``|1 - RC|`` over every individual lesion of the cohort.
LESION_EACH_TERM = "lesion_each_rc"

RECOVERY_TERMS: tuple[str, ...] = (
    *RATIO_TERMS,
    "kidney_cnr_match",
    "lesion_cnr_match",
    LESION_EACH_TERM,
)
DENOISE_TERMS: tuple[str, ...] = (
    "body_nmae",
    "global_nmae",
    "background",
    "false_positive",
)
OBJECTIVE_TERMS: tuple[str, ...] = (*RECOVERY_TERMS, *DENOISE_TERMS)

#: Non-weight objective parameters that live beside the weights in the config.
DEGENERATE_PENALTY_KEY = "degenerate_case_penalty"
LESION_SIZE_EXPONENT_KEY = "lesion_size_weight_exponent"
LESION_MIN_VOLUME_KEY = "lesion_min_volume_ml"
LESION_MIN_VOXELS_KEY = "lesion_min_voxels"

#: Reporting buckets for the per-lesion term (``[low, high)`` in ml). Not part
#: of the score — they let a results table show where the recovery error sits
#: and let a study be re-weighted by size class after the fact.
LESION_SIZE_CLASSES: tuple[tuple[str, float, float], ...] = (
    ("lt1ml", 0.0, 1.0),
    ("1to5ml", 1.0, 5.0),
    ("5to10ml", 5.0, 10.0),
    ("ge10ml", 10.0, math.inf),
)


# ---------------------------------------------------------------------------
# Per-case terms
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LesionRecord:
    """One individual lesion of one case."""

    volume_ml: float
    #: Region-mean RC; NaN when the prediction produced no finite number for
    #: this lesion (degenerate — charged, never skipped).
    rc: float


@dataclass(slots=True)
class PatientObjectiveTerms:
    """Every objective term of one validation case, before aggregation."""

    #: Raw value per term; NaN marks a region this case does not have.
    values: dict[str, float] = field(default_factory=dict)
    #: Terms whose region exists but whose prediction came back non-finite.
    degenerate: frozenset[str] = frozenset()
    lesions: tuple[LesionRecord, ...] = ()
    #: Lesion labels dropped for being smaller than ``min_lesion_voxels``.
    n_lesions_excluded: int = 0


_TermFn = Callable[[Tensor, Tensor], Tensor]


def _finite(value: Tensor) -> bool:
    return bool(torch.isfinite(value).all().item())


def _cnr_match(pred: Tensor, target: Tensor, region: Tensor, bg: Tensor) -> Tensor:
    predicted = compute_cnr_region(pred, region, bg)
    reference = compute_cnr_region(target, region, bg)
    return (predicted - reference).abs()


def _as_5d(volume: Tensor, like: Tensor) -> Tensor:
    """Channel-first ``(B, 1, D, H, W)`` view of a ``(B, D, H, W)`` mask."""
    if volume.dim() == like.dim() - 1:
        volume = volume.unsqueeze(1)
    # Masks may extend past a cropped prediction; align them the way the
    # losses do.
    return volume[:, :, : like.shape[2], : like.shape[3], : like.shape[4]]


def _term_functions(
    body: Tensor,
    lesion_map: Tensor | None,
) -> dict[str, _TermFn]:
    """Bind every term to its masks for one case.

    ``body`` is a boolean ``(1, 1, D, H, W)`` mask; ``lesion_map`` the
    integer ``(1, 1, D, H, W)`` label map or ``None``, in which case the
    kidney, lesion and false-positive terms are absent — without the label map
    there is no way to tell organ overshoot from a false hotspot.
    """
    everywhere = torch.ones_like(body)
    fns: dict[str, _TermFn] = {
        "body_rc": lambda p, t: compute_recovery_coefficient(p, t, body),
        "body_rc_hotcore": lambda p, t: compute_hotcore_rc(p, t, body),
        "body_rc_voxel": lambda p, t: compute_voxelwise_rc(p, t, body),
        "body_nmae": lambda p, t: compute_nmae_body(p, t, body),
        "global_nmae": lambda p, t: compute_nmae_body(p, t, everywhere),
        "background": lambda p, t: compute_background_leakage(p, t, body),
    }
    if lesion_map is None:
        return fns

    kidney_labels = torch.tensor(
        LESION_MAP_KIDNEY_LABELS, device=lesion_map.device, dtype=lesion_map.dtype
    )
    kidney = torch.isin(lesion_map, kidney_labels) & body
    lesion = (lesion_map >= LESION_MIN_LABEL) & body
    # Neither kidney nor lesion: the only place a positive residual is a
    # *false* hotspot rather than the organ recovery the RC terms ask for.
    other = body & (lesion_map == 0)
    for name, region in (("kidney", kidney), ("lesion", lesion)):
        bg = body & ~region
        fns[f"{name}_rc"] = lambda p, t, r=region: compute_recovery_coefficient(p, t, r)
        fns[f"{name}_rc_hotcore"] = lambda p, t, r=region: compute_hotcore_rc(p, t, r)
        fns[f"{name}_rc_voxel"] = lambda p, t, r=region: compute_voxelwise_rc(p, t, r)
        fns[f"{name}_crc"] = lambda p, t, r=region, b=bg: compute_contrast_recovery(
            p, t, r, b
        )
        fns[f"{name}_cnr_match"] = lambda p, t, r=region, b=bg: _cnr_match(p, t, r, b)
    fns["false_positive"] = lambda p, t: compute_false_hotspot(p, t, other)
    # Tissue just outside the lesions, reference = background: residual
    # spill-out reads as RC > 1. Empty without lesions, so the term is absent.
    ring = peri_lesion_ring(lesion_map, body)
    fns["ring_rc"] = lambda p, t: compute_recovery_coefficient(p, t, ring)
    return fns


def _lesion_records(
    pred: Tensor,
    target: Tensor,
    lesion_map: Tensor,
    body: Tensor,
    min_lesion_voxels: int,
    voxel_volume_ml: float,
) -> tuple[tuple[LesionRecord, ...], int]:
    """Region-mean RC of every individual lesion label (>= LESION_MIN_LABEL)."""
    labels = torch.unique(lesion_map[lesion_map >= LESION_MIN_LABEL])
    records: list[LesionRecord] = []
    excluded = 0
    for label in labels.tolist():
        region = (lesion_map == label) & body
        n_voxels = int(region.sum().item())
        if n_voxels < min_lesion_voxels:
            excluded += 1
            continue
        if not _finite(compute_recovery_coefficient(target, target, region)):
            continue  # no target activity in the label: nothing to recover
        rc = compute_recovery_coefficient(pred, target, region)
        records.append(
            LesionRecord(
                volume_ml=n_voxels * voxel_volume_ml,
                rc=float(rc.item()) if _finite(rc) else float("nan"),
            )
        )
    return tuple(records), excluded


def compute_objective_terms(
    prediction: Tensor,
    target: Tensor,
    body_mask: Tensor,
    lesion_map: Tensor | None = None,
    *,
    min_lesion_voxels: int = 8,
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> list[PatientObjectiveTerms]:
    """Every objective term for each case of a batch.

    Args:
        prediction: Predicted volume ``(B, C, D, H, W)``.
        target:     Ground truth with the same shape.
        body_mask:  Binary body mask ``(B, D, H, W)`` or ``(B, 1, D, H, W)``.
        lesion_map: Multi-label map (same layouts), label 1/2 = kidneys and
            >= 3 = one individual lesion each; ``None`` leaves the organ terms
            absent.
        min_lesion_voxels: Smallest lesion label scored by ``lesion_each_rc``.
        voxel_volume_ml:   Grid voxel volume, for the per-lesion size weight.

    Returns:
        One :class:`PatientObjectiveTerms` per batch element, in order.
    """
    body_5d = _as_5d(body_mask, prediction) > 0
    lesion_5d = _as_5d(lesion_map, prediction) if lesion_map is not None else None
    results: list[PatientObjectiveTerms] = []
    for index in range(prediction.shape[0]):
        pred_i = prediction[index : index + 1]
        target_i = target[index : index + 1]
        body_i = body_5d[index : index + 1].expand_as(pred_i)
        lesion_i = lesion_5d[index : index + 1] if lesion_5d is not None else None
        values: dict[str, float] = {}
        degenerate: set[str] = set()
        for name, fn in _term_functions(body_i, lesion_i).items():
            # Identity probe: a term the target cannot define for this case is
            # absent, and absent is not a penalty.
            if not _finite(fn(target_i, target_i)):
                values[name] = float("nan")
                continue
            value = fn(pred_i, target_i)
            if _finite(value):
                values[name] = float(value.item())
            else:
                values[name] = float("nan")
                degenerate.add(name)
        lesions: tuple[LesionRecord, ...] = ()
        excluded = 0
        if lesion_i is not None:
            lesions, excluded = _lesion_records(
                pred_i, target_i, lesion_i, body_i, min_lesion_voxels, voxel_volume_ml
            )
        results.append(
            PatientObjectiveTerms(
                values=values,
                degenerate=frozenset(degenerate),
                lesions=lesions,
                n_lesions_excluded=excluded,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Cohort aggregation
# ---------------------------------------------------------------------------


def lesion_weight(volume_ml: float, exponent: float, min_volume_ml: float) -> float:
    """Size weight of one lesion: ``max(V, V_min) ** -exponent``."""
    return max(float(volume_ml), float(min_volume_ml)) ** (-float(exponent))


def _fold_degenerate(
    penalties: Sequence[float], n_degenerate: int, degenerate_penalty: float
) -> float | None:
    """Cohort penalty with degenerate cases charged at ``degenerate_penalty``."""
    scored = len(penalties) + n_degenerate
    if scored == 0:
        return None
    return (sum(penalties) + degenerate_penalty * n_degenerate) / scored


def lesion_each_case_sums(
    case: PatientObjectiveTerms,
    *,
    size_weight_exponent: float,
    min_volume_ml: float,
    degenerate_case_penalty: float,
) -> dict[str, float]:
    """Per-case numerator/denominator of ``lesion_each_rc``.

    Stored per patient (catalog, per-sample JSON) so a cohort or a subset can
    be re-scored as ``sum(rc_absdev_wsum) / sum(weight_sum)`` without the
    per-lesion records — the same ratio :func:`aggregate_objective_terms`
    forms over the whole cohort.
    """
    weights = [
        lesion_weight(r.volume_ml, size_weight_exponent, min_volume_ml)
        for r in case.lesions
    ]
    deviations = [
        abs(1.0 - r.rc) if math.isfinite(r.rc) else degenerate_case_penalty
        for r in case.lesions
    ]
    return {
        "rc_absdev_wsum": sum(w * d for w, d in zip(weights, deviations, strict=True)),
        "weight_sum": sum(weights),
        "n": float(len(case.lesions)),
        "n_degenerate": float(sum(not math.isfinite(r.rc) for r in case.lesions)),
        "n_excluded": float(case.n_lesions_excluded),
    }


def _aggregate_lesion_each(
    patients: Sequence[PatientObjectiveTerms],
    size_weight_exponent: float,
    min_volume_ml: float,
    degenerate_case_penalty: float,
) -> dict[str, float]:
    records = [record for case in patients for record in case.lesions]
    out: dict[str, float] = {
        "lesion_each_n": float(len(records)),
        "lesion_each_n_degenerate": float(
            sum(not math.isfinite(r.rc) for r in records)
        ),
        "lesion_each_n_excluded": float(sum(c.n_lesions_excluded for c in patients)),
    }
    if not records:
        return out
    weights = [
        lesion_weight(r.volume_ml, size_weight_exponent, min_volume_ml) for r in records
    ]
    deviations = [
        abs(1.0 - r.rc) if math.isfinite(r.rc) else degenerate_case_penalty
        for r in records
    ]
    weight_sum = sum(weights)
    out["lesion_each_weight_sum"] = weight_sum
    out[LESION_EACH_TERM] = (
        sum(w * d for w, d in zip(weights, deviations, strict=True)) / weight_sum
    )
    finite = [
        (w, r.rc) for w, r in zip(weights, records, strict=True) if math.isfinite(r.rc)
    ]
    if finite:
        out["lesion_each_rc_mean"] = sum(w * rc for w, rc in finite) / sum(
            w for w, _ in finite
        )
    for name, low, high in LESION_SIZE_CLASSES:
        members = [r for r in records if low <= r.volume_ml < high]
        out[f"lesion_each_n_{name}"] = float(len(members))
        if not members:
            continue
        # Unweighted within a class: the class *is* the size stratification.
        out[f"lesion_each_rc_{name}"] = sum(
            abs(1.0 - r.rc) if math.isfinite(r.rc) else degenerate_case_penalty
            for r in members
        ) / len(members)
        finite_members = [r.rc for r in members if math.isfinite(r.rc)]
        if finite_members:
            out[f"lesion_each_rc_mean_{name}"] = sum(finite_members) / len(
                finite_members
            )
    return out


def aggregate_objective_terms(
    patients: Sequence[PatientObjectiveTerms],
    *,
    size_weight_exponent: float = 1.0 / 3.0,
    min_volume_ml: float = 1.0,
    degenerate_case_penalty: float = 1.0,
) -> dict[str, float]:
    """Cohort-level objective terms from per-case terms.

    For every term in :data:`OBJECTIVE_TERMS` the returned mapping holds the
    cohort penalty under the term's own name (ratio terms as the mean per-case
    ``|1 - value|``, error terms as the mean value, degenerate cases folded in
    at ``degenerate_case_penalty``), plus ``<term>_mean`` (the signed cohort
    mean of the raw value — bias, next to the accuracy the penalty measures),
    ``<term>_n_valid``, ``<term>_n_degenerate`` and ``<term>_n_absent``. A
    term absent from every case has no penalty entry at all, so
    :func:`objective_penalties` charges nothing for it.

    ``lesion_each_rc`` is the size-weighted mean deviation over all lesions
    of all cases (see the module docstring), with ``lesion_each_n``,
    ``lesion_each_n_degenerate``, ``lesion_each_n_excluded``,
    ``lesion_each_weight_sum``, ``lesion_each_rc_mean`` and, per size class
    ``<cls>`` of :data:`LESION_SIZE_CLASSES`, ``lesion_each_rc_<cls>``,
    ``lesion_each_rc_mean_<cls>`` and ``lesion_each_n_<cls>``.
    """
    out: dict[str, float] = {}
    for term in (*RATIO_TERMS, *ERROR_TERMS):
        valid = [
            case.values[term]
            for case in patients
            if term in case.values and math.isfinite(case.values[term])
        ]
        n_degenerate = sum(term in case.degenerate for case in patients)
        out[f"{term}_n_valid"] = float(len(valid))
        out[f"{term}_n_degenerate"] = float(n_degenerate)
        out[f"{term}_n_absent"] = float(len(patients) - len(valid) - n_degenerate)
        if valid:
            out[f"{term}_mean"] = sum(valid) / len(valid)
        if term in RATIO_TERMS:
            penalties = [abs(1.0 - v) for v in valid]
        else:
            penalties = [max(0.0, v) for v in valid]
        folded = _fold_degenerate(penalties, n_degenerate, degenerate_case_penalty)
        if folded is not None:
            out[term] = folded
    out.update(
        _aggregate_lesion_each(
            patients, size_weight_exponent, min_volume_ml, degenerate_case_penalty
        )
    )
    return out


def lesion_each_organ_block(terms: Mapping[str, float]) -> dict[str, float]:
    """The cohort ``lesion_each`` organ block from aggregated objective terms.

    ``terms`` is the output of :func:`aggregate_objective_terms`.
    ``lesion_each_rc`` becomes ``rc_absdev`` (it is a deviation, and that is
    the name :data:`LEGACY_TERM_SOURCES` reads), the size-class deviations
    ``rc_absdev_<cls>``; means and counts keep their names. Shared by the
    evaluator and ``eval-preds``, so the block has one layout on both paths.
    """
    block: dict[str, float] = {}
    for key, value in terms.items():
        if not key.startswith("lesion_each_"):
            continue
        name = key.removeprefix("lesion_each_")
        if name == "rc":
            name = "rc_absdev"
        elif name.startswith("rc_") and not name.startswith("rc_mean"):
            name = "rc_absdev_" + name.removeprefix("rc_")
        block[name] = value
    return block


# ---------------------------------------------------------------------------
# The weighted sum
# ---------------------------------------------------------------------------


def weights_mapping(weights: object) -> dict[str, float]:
    """``ObjectiveWeightsConfig`` (or any object with its attributes) as a dict.

    Every term of :data:`OBJECTIVE_TERMS` plus the non-weight parameters;
    attributes that are missing or not numbers read as 0 (a term nobody
    weighted). Duck-typed so the core never imports the config layer.
    """
    keys = (
        *OBJECTIVE_TERMS,
        DEGENERATE_PENALTY_KEY,
        LESION_SIZE_EXPONENT_KEY,
        LESION_MIN_VOLUME_KEY,
        LESION_MIN_VOXELS_KEY,
    )
    if isinstance(weights, Mapping):
        source = {k: weights.get(k, 0.0) for k in keys}
    else:
        source = {k: getattr(weights, k, 0.0) for k in keys}
    return {
        k: float(v) if isinstance(v, Real) and math.isfinite(float(v)) else 0.0
        for k, v in source.items()
    }


def objective_penalties(
    terms: Mapping[str, float],
    weights: Mapping[str, float],
) -> tuple[float, float]:
    """``(recovery_penalty, denoise_penalty)`` — each a weighted sum of terms.

    ``terms`` is the output of :func:`aggregate_objective_terms` (or the
    legacy adapter below); ``weights`` maps term names to weights. A term
    missing from ``terms`` contributes nothing — it was absent from the whole
    cohort, and a VOI the cohort does not have is not a penalty.
    """

    def _sum(names: Sequence[str]) -> float:
        total = 0.0
        for name in names:
            value = terms.get(name)
            if value is None or not math.isfinite(float(value)):
                continue
            total += float(weights.get(name, 0.0)) * float(value)
        return total

    return _sum(RECOVERY_TERMS), _sum(DENOISE_TERMS)


# ---------------------------------------------------------------------------
# Legacy adapter: results that predate ``objective_terms``
# ---------------------------------------------------------------------------

#: ``organ_metrics_mean`` address of every term for results written before the
#: evaluator carried ``objective_terms`` — and the contract the frontend's
#: re-scoring of catalog rows follows.
LEGACY_TERM_SOURCES: dict[str, tuple[str, str]] = {
    "kidney_rc": ("kidney", "rc_lesionmap"),
    "lesion_rc": ("lesion", "rc_lesionmap"),
    "kidney_rc_hotcore": ("kidney", "rc_lesionmap_hotcore"),
    "lesion_rc_hotcore": ("lesion", "rc_lesionmap_hotcore"),
    "kidney_rc_voxel": ("kidney", "rc_lesionmap_voxel"),
    "lesion_rc_voxel": ("lesion", "rc_lesionmap_voxel"),
    "body_rc": ("body", "rc"),
    "body_rc_voxel": ("body", "rc_voxel"),
    "kidney_crc": ("kidney", "contrast_recovery"),
    "lesion_crc": ("lesion", "contrast_recovery"),
    "kidney_cnr_match": ("kidney", "cnr_match"),
    "lesion_cnr_match": ("lesion", "cnr_match"),
    "body_nmae": ("body", "nmae"),
    "global_nmae": ("global", "nmae"),
    "background": ("background", "leakage"),
    "false_positive": ("other", "overshoot"),
    "ring_rc": ("lesion_ring", "rc"),
    LESION_EACH_TERM: ("lesion_each", "rc_absdev"),
}

#: What ``false_positive`` read before the ``other`` block existed: overshoot
#: over the body minus lesions, kidneys included.
_LEGACY_FALSE_POSITIVE_SOURCE = ("lesion", "false_hotspot")


def fold_degenerate_cases(
    value: float,
    organ_metrics: Mapping[str, float],
    key: str,
    degenerate_penalty: float,
) -> float:
    """Fold the cases whose prediction produced NaN back into a cohort term.

    ``value`` is the mean over the cases that scored. The evaluator counts
    the cases whose *input* scored but whose prediction did not
    (``<key>_n_degenerate``); those are a failure of the model, not a missing
    VOI, and count at ``degenerate_penalty`` each — otherwise a trial that
    breaks on some patients would be rewarded for the numbers it never
    produced. Results without the counts are returned unchanged.
    """
    n_valid = organ_metrics.get(f"{key}_n_valid", float("nan"))
    n_degenerate = organ_metrics.get(f"{key}_n_degenerate", 0.0)
    if math.isnan(n_valid) or n_degenerate <= 0.0:
        return value
    scored = max(n_valid, 0.0)
    total = scored + n_degenerate
    return (value * scored + degenerate_penalty * n_degenerate) / total


def objective_terms_from_organ_means(
    organ_means: Mapping[str, Mapping[str, float]] | None,
    *,
    degenerate_case_penalty: float = 1.0,
) -> dict[str, float]:
    """Objective terms from an evaluator's cohort organ means.

    The pre-``objective_terms`` scoring rule, kept for results written by
    older code: a ratio term prefers the evaluator's ``<metric>_absdev``
    aggregate and falls back to ``|1 - mean|``; every term folds
    ``<metric>_n_degenerate`` cases in at ``degenerate_case_penalty``;
    ``false_positive`` reads ``other.overshoot`` when present and the older
    ``lesion.false_hotspot`` otherwise. NaN means absent and yields no entry.

    ``global_nmae`` reads ``global.nmae``. Results written before the
    evaluator emitted it carry no global NMAE anywhere: the scalar
    ``output_metrics_mean["nmae"]`` earlier code looked up was never produced,
    so the term was silently 0 in every study scored that way.
    """
    organs = organ_means or {}
    terms: dict[str, float] = {}

    def _get(organ: str, key: str) -> float:
        value = organs.get(organ, {}).get(key, float("nan"))
        return float(value) if isinstance(value, Real) else float("nan")

    for term, source in LEGACY_TERM_SOURCES.items():
        organ, key = _legacy_source(term, source, organs)
        base = _legacy_base(term, _get(organ, key), _get(organ, f"{key}_absdev"))
        if math.isnan(base):
            continue
        terms[term] = fold_degenerate_cases(
            base, organs.get(organ, {}), key, degenerate_case_penalty
        )
    return terms


def _legacy_source(
    term: str, source: tuple[str, str], organs: Mapping[str, object]
) -> tuple[str, str]:
    """Where a legacy term is read from, given which organ blocks exist."""
    if term == "false_positive" and source[0] not in organs:
        return _LEGACY_FALSE_POSITIVE_SOURCE
    return source


def _legacy_base(term: str, raw: float, absdev: float) -> float:
    """A legacy term's penalty before degenerate cases are folded in.

    Ratio terms prefer the per-patient deviation and fall back to the
    deviation of the cohort mean; the per-lesion block already holds a
    deviation; everything else is a non-negative error. NaN stays NaN.
    """
    if term in RATIO_TERMS:
        if not math.isnan(absdev):
            return absdev
        return abs(1.0 - raw) if not math.isnan(raw) else float("nan")
    if term == LESION_EACH_TERM:
        return raw
    return max(0.0, raw) if not math.isnan(raw) else float("nan")
