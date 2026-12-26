"""The Optuna search objective, recomputed in the app so runs can be ranked.

``Optimizer._compute_penalties`` scores a trial as two weighted penalty sums —
recovery (partial-volume correction) and denoise (fidelity) — and minimises
their total.  That number is the project's own definition of "which model is
better", but until now it only existed inside a running study: a finished run
sitting in the catalog could not be placed on the same scale as the trials that
produced it, and two finished runs could only be compared metric by metric.

This module reimplements the same arithmetic over the metrics the Compare page
already loads.  It is deliberately a re-implementation rather than an import:
the optimizer's version (``spectro_nn.core.metrics.objective``) needs
per-case tensors or an ``EvaluationResult``, neither of which exists for a
run read off disk.  The term table below is the contract between the two —
if ``core.metrics.objective`` gains a term, it gains one here, and the row
addresses follow ``LEGACY_TERM_SOURCES`` there.

Two properties make the score worth showing beside the raw metrics:

* it is **absolute**, so a single model can be scored on its own — no second
  run required, which is what "how good is this model" actually asks; and
* the **uncorrected input scores on the same scale**, so the gap between the
  two is the part of the score the model is responsible for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st
import yaml

from spectro_nn.config.install_paths import hydra_config_dir

OPTIMIZATION_CONFIG_DIR = hydra_config_dir() / "optimization"

RECOVERY = "recovery"
DENOISE = "denoise"


#: How a term turns a metric into a penalty.  ``deviation`` is the
#: ``|1 - value|`` of a ratio-to-1 metric, taken per patient *before*
#: averaging so an overshooting patient cannot cancel an undershooting one —
#: the same thing the evaluator's ``<metric>_absdev`` aggregate holds.
#: ``raw`` is a metric that is already a penalty at 0.  ``weighted`` is a
#: ratio of per-patient sums: the numerator metric summed over the cohort,
#: divided by the ``denominator`` metric summed the same way — how the
#: size-weighted per-lesion deviation pools every lesion of every patient.
DEVIATION = "deviation"
RAW = "raw"
WEIGHTED = "weighted"


@dataclass(frozen=True)
class ObjectiveTerm:
    """One weighted line of the objective sum."""

    weight_key: str
    group: str
    organ: str
    metric: str
    kind: str
    label: str
    #: ``weighted`` terms only: the per-patient weight-sum metric.
    denominator: str = ""


#: Mirrors ``Optimizer._compute_penalties`` line for line, in its order.
TERMS: tuple[ObjectiveTerm, ...] = (
    ObjectiveTerm(
        "kidney_rc", RECOVERY, "kidney", "rc_lesionmap", DEVIATION, "Kidney RC"
    ),
    ObjectiveTerm(
        "lesion_rc", RECOVERY, "lesion", "rc_lesionmap", DEVIATION, "Lesion RC"
    ),
    ObjectiveTerm(
        "kidney_rc_hotcore",
        RECOVERY,
        "kidney",
        "rc_lesionmap_hotcore",
        DEVIATION,
        "Kidney RC hot core",
    ),
    ObjectiveTerm(
        "lesion_rc_hotcore",
        RECOVERY,
        "lesion",
        "rc_lesionmap_hotcore",
        DEVIATION,
        "Lesion RC hot core",
    ),
    ObjectiveTerm(
        "kidney_rc_voxel",
        RECOVERY,
        "kidney",
        "rc_lesionmap_voxel",
        DEVIATION,
        "Kidney RC voxelwise",
    ),
    ObjectiveTerm(
        "lesion_rc_voxel",
        RECOVERY,
        "lesion",
        "rc_lesionmap_voxel",
        DEVIATION,
        "Lesion RC voxelwise",
    ),
    ObjectiveTerm("body_rc", RECOVERY, "body", "rc", DEVIATION, "Body RC"),
    ObjectiveTerm(
        "body_rc_voxel", RECOVERY, "body", "rc_voxel", DEVIATION, "Body RC voxelwise"
    ),
    ObjectiveTerm(
        "lesion_each_rc",
        RECOVERY,
        "lesion_each",
        "rc_absdev_wsum",
        WEIGHTED,
        "Per-lesion RC (size-weighted)",
        "weight_sum",
    ),
    ObjectiveTerm(
        "kidney_cnr_match", RECOVERY, "kidney", "cnr_match", RAW, "Kidney CNR match"
    ),
    ObjectiveTerm(
        "lesion_cnr_match", RECOVERY, "lesion", "cnr_match", RAW, "Lesion CNR match"
    ),
    ObjectiveTerm(
        "kidney_crc",
        RECOVERY,
        "kidney",
        "contrast_recovery",
        DEVIATION,
        "Kidney contrast recovery",
    ),
    ObjectiveTerm(
        "lesion_crc",
        RECOVERY,
        "lesion",
        "contrast_recovery",
        DEVIATION,
        "Lesion contrast recovery",
    ),
    # Tissue within three 6-connected steps outside the lesions: residual
    # spill-out. Runs evaluated before the ``lesion_ring`` block existed have
    # no value here, so the term reads as unmeasured for them.
    ObjectiveTerm(
        "ring_rc", RECOVERY, "lesion_ring", "rc", DEVIATION, "Peri-lesion ring RC"
    ),
    ObjectiveTerm("body_nmae", DENOISE, "body", "nmae", RAW, "Body NMAE"),
    ObjectiveTerm("global_nmae", DENOISE, "global", "nmae", RAW, "Global NMAE"),
    ObjectiveTerm(
        "background", DENOISE, "background", "leakage", RAW, "Background leakage"
    ),
    # Overshoot outside kidneys AND lesions. The older ``lesion.false_hotspot``
    # row kept the kidneys inside its mask, so runs evaluated before the
    # ``other`` block existed have no value here and the term reads as
    # unmeasured for them — not silently as the old, wider quantity.
    ObjectiveTerm(
        "false_positive",
        DENOISE,
        "other",
        "overshoot",
        RAW,
        "False hotspots (outside organs)",
    ),
)

TERM_BY_KEY: dict[str, ObjectiveTerm] = {term.weight_key: term for term in TERMS}

#: Not a term: the penalty charged per *degenerate case* -- a patient whose
#: input scored a term but whose prediction produced NaN. The optimizer folds
#: those into the cohort mean at this value (``Optimizer._compute_penalties``),
#: and so does :func:`term_frame`; otherwise a run that breaks on a patient
#: would be rewarded for the number it never produced.
DEGENERATE_KEY = "degenerate_case_penalty"

#: Also not terms: the parameters of the per-lesion term (size-weight
#: exponent, volume floor, voxel floor). They shape how the evaluator forms
#: the per-patient ``lesion_each`` sums; re-scoring stored sums cannot change
#: them, so the app carries no weight for them.
PARAMETER_KEYS: frozenset[str] = frozenset(
    {"lesion_size_weight_exponent", "lesion_min_volume_ml", "lesion_min_voxels"}
)


def default_weights() -> dict[str, float]:
    """Schema defaults from ``ObjectiveWeightsConfig``.

    Read from the Pydantic model rather than copied, so a default that changes
    in the schema cannot leave the app scoring runs with the old one. Includes
    :data:`DEGENERATE_KEY` beside the term weights.
    """
    from spectro_nn.config.experiment import ObjectiveWeightsConfig

    weights = ObjectiveWeightsConfig()
    resolved = {
        term.weight_key: float(getattr(weights, term.weight_key)) for term in TERMS
    }
    resolved[DEGENERATE_KEY] = float(getattr(weights, DEGENERATE_KEY))
    return resolved


@st.cache_data(show_spinner=False, ttl=300)
def weight_presets() -> dict[str, dict[str, float]]:
    """``objective_weights`` blocks of every optimization config, by name.

    These are the weightings actual studies were run under, so ranking a set of
    finished runs under one of them answers "which of these would that search
    have picked", not "which looks better under weights I invented".
    """
    presets: dict[str, dict[str, float]] = {}
    if not OPTIMIZATION_CONFIG_DIR.is_dir():
        return presets
    # rglob: archived studies live in optimization/archived/ and are keyed by
    # their group-relative name ("archived/search_loss_v8b"), as Hydra names them.
    for path in sorted(OPTIMIZATION_CONFIG_DIR.rglob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        block = data.get("objective_weights") if isinstance(data, dict) else None
        if not isinstance(block, dict):
            continue
        name = path.relative_to(OPTIMIZATION_CONFIG_DIR).with_suffix("").as_posix()
        presets[name] = {
            key: float(value)
            for key, value in block.items()
            if (key in TERM_BY_KEY or key == DEGENERATE_KEY)
            and isinstance(value, (int, float))
        }
    return presets


def resolve_weights(overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Schema defaults with *overrides* applied — a preset need not be complete.

    ``search_loss_v8.yaml`` names fourteen of the terms; the ones it omits
    fall back to their schema default exactly as Hydra composition would give
    them to the optimizer.
    """
    weights = default_weights()
    weights.update({k: float(v) for k, v in (overrides or {}).items() if k in weights})
    return weights


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _penalty(
    values: pd.Series,
    kind: str,
    *,
    n_degenerate: int = 0,
    degenerate_penalty: float = 1.0,
) -> float:
    """Cohort penalty for one term. Missing data is 0, matching the optimizer.

    ``core.metrics.objective.objective_penalties`` skips a term without a
    value, so a run that never measured a term is *not* charged for it.  That
    is right for a search (a trial cannot be penalised for a VOI the patient
    does not have) but it flatters a run with missing metrics in a ranking,
    which is why :func:`objective_frame` reports how many terms actually
    carried data.

    *n_degenerate* cases -- patients whose input scored but whose prediction
    did not -- are folded in at *degenerate_penalty* each, exactly like
    ``Optimizer._compute_penalties`` does with the evaluator's
    ``<metric>_n_degenerate`` counts.
    """
    numbers = pd.to_numeric(values, errors="coerce").dropna()
    scored = len(numbers)
    if scored == 0 and n_degenerate <= 0:
        return 0.0
    if kind == DEVIATION:
        numbers = (1.0 - numbers).abs()
    base = max(0.0, float(numbers.mean())) if scored else 0.0
    if n_degenerate <= 0:
        return base
    total = scored + n_degenerate
    return (base * scored + degenerate_penalty * n_degenerate) / total


def degenerate_cases(outputs: pd.DataFrame, inputs: pd.DataFrame) -> int:
    """Patients whose *input* value is finite but whose *output* value is not.

    Both frames are one run's rows for one term (``patient_id`` / ``value``);
    a patient without an output row at all counts as absent, not degenerate,
    mirroring the evaluator, which only sees the patients it evaluated.
    """
    if outputs.empty or "patient_id" not in outputs.columns:
        return 0
    out_values = pd.to_numeric(outputs["value"], errors="coerce")
    broken = set(outputs.loc[out_values.isna(), "patient_id"])
    if not broken or inputs.empty:
        return 0
    in_values = pd.to_numeric(inputs["value"], errors="coerce")
    scored_inputs = set(inputs.loc[in_values.notna(), "patient_id"])
    return len(broken & scored_inputs)


def _term_row(
    run: str,
    source: str,
    term: ObjectiveTerm,
    scope: pd.DataFrame,
    inputs: pd.DataFrame | None,
    weights: dict[str, float],
    degenerate_penalty: float,
) -> dict[str, Any]:
    """One :func:`term_frame` row: *term* scored over *scope*.

    *scope* is one run and source. *inputs* is the run's input rows when
    degenerate cases apply (output source only), else ``None``.
    """
    selected = scope[(scope["organ"] == term.organ) & (scope["metric"] == term.metric)]
    values = selected["value"]
    n_degenerate = 0
    if term.kind == WEIGHTED:
        # Ratio of cohort sums; degenerate lesions are already charged inside
        # the per-patient numerator, so there is nothing to fold in here.
        numerators = pd.to_numeric(values, errors="coerce").dropna()
        denominators = pd.to_numeric(
            scope[
                (scope["organ"] == term.organ) & (scope["metric"] == term.denominator)
            ]["value"],
            errors="coerce",
        ).dropna()
        measured = not numerators.empty
        weight_sum = float(denominators.sum())
        penalty = float(numerators.sum()) / weight_sum if weight_sum > 0 else 0.0
    else:
        if inputs is not None:
            matching = inputs[
                (inputs["organ"] == term.organ) & (inputs["metric"] == term.metric)
            ]
            n_degenerate = degenerate_cases(selected, matching)
        measured = (
            not pd.to_numeric(values, errors="coerce").dropna().empty
            or n_degenerate > 0
        )
        penalty = _penalty(
            values,
            term.kind,
            n_degenerate=n_degenerate,
            degenerate_penalty=degenerate_penalty,
        )
    weight = float(weights.get(term.weight_key, 0.0))
    return {
        "run": run,
        "source": source,
        "term": term.weight_key,
        "label": term.label,
        "group": term.group,
        "weight": weight,
        "penalty": penalty,
        "contribution": weight * penalty,
        "measured": measured,
        "degenerate": n_degenerate,
    }


def term_frame(
    per_df: pd.DataFrame,
    weights: dict[str, float],
    sources: tuple[str, ...] = ("output", "input"),
) -> pd.DataFrame:
    """Per-term penalty and weighted contribution for every run and source.

    Columns: ``run, source, term, label, group, weight, penalty,
    contribution, measured, degenerate``.  ``measured`` is False when the term
    found no numeric values — the score treats it as 0, and the caller should
    say so rather than presenting a flattered total as complete.
    ``degenerate`` counts the output rows charged at ``degenerate_case_penalty``
    because the input scored the patient and the prediction did not.
    """
    columns = [
        "run",
        "source",
        "term",
        "label",
        "group",
        "weight",
        "penalty",
        "contribution",
        "measured",
        "degenerate",
    ]
    needed = {"run", "organ", "metric", "value", "source"}
    if per_df.empty or not needed <= set(per_df.columns):
        return pd.DataFrame(columns=columns)

    degenerate_penalty = float(weights.get(DEGENERATE_KEY, 1.0))
    rows: list[dict[str, Any]] = []
    for run in sorted(per_df["run"].unique()):
        run_rows = per_df[per_df["run"] == run]
        inputs_of_run = run_rows[run_rows["source"] == "input"]
        for source in sources:
            scope = run_rows[run_rows["source"] == source]
            if scope.empty:
                continue
            for term in TERMS:
                inputs = inputs_of_run if source == "output" else None
                rows.append(
                    _term_row(
                        str(run),
                        source,
                        term,
                        scope,
                        inputs,
                        weights,
                        degenerate_penalty,
                    )
                )
    return pd.DataFrame(rows, columns=columns)


def objective_frame(
    per_df: pd.DataFrame,
    weights: dict[str, float],
    sources: tuple[str, ...] = ("output", "input"),
) -> pd.DataFrame:
    """Objective per run and source, ranked best (lowest) first.

    Columns: ``run, source, recovery, denoise, objective, measured_terms,
    weighted_terms``.  Lower is better; a model that recovers every region
    exactly and adds no error scores 0.
    """
    columns = [
        "run",
        "source",
        "recovery",
        "denoise",
        "objective",
        "measured_terms",
        "weighted_terms",
    ]
    terms = term_frame(per_df, weights, sources)
    if terms.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for (run, source), group in terms.groupby(["run", "source"], sort=False):
        weighted = group[group["weight"] > 0]
        recovery = float(group[group["group"] == RECOVERY]["contribution"].sum())
        denoise = float(group[group["group"] == DENOISE]["contribution"].sum())
        rows.append(
            {
                "run": str(run),
                "source": str(source),
                "recovery": recovery,
                "denoise": denoise,
                "objective": recovery + denoise,
                "measured_terms": int(weighted["measured"].sum()),
                "weighted_terms": len(weighted),
            }
        )
    frame = pd.DataFrame(rows, columns=columns)
    return frame.sort_values(["source", "objective"]).reset_index(drop=True)


def common_term_weights(
    per_df: pd.DataFrame,
    weights: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Weights restricted to the terms *every* run actually measured.

    A missing metric contributes 0 penalty, which is right inside a study — a
    trial cannot be charged for a VOI its patients do not have — but across
    runs it is not a like-for-like comparison: a run evaluated before the
    hot-core metrics existed is scored on fewer terms than one evaluated after,
    and silently wins the terms it never sat for.  Dropping a term for
    everybody costs the ranking some resolution and buys it the property that
    makes it a ranking at all: every model scored on the same things.

    Returns ``(weights, dropped)`` where ``dropped`` names the terms zeroed
    out, so the caller can say what the comparison gave up.
    """
    terms = term_frame(per_df, weights, sources=("output",))
    if terms.empty:
        return dict(weights), []

    measured_everywhere = terms[terms["weight"] > 0].groupby("term")["measured"].all()
    dropped = sorted(term for term, ok in measured_everywhere.items() if not bool(ok))
    adjusted = dict(weights)
    for term in dropped:
        adjusted[term] = 0.0
    return adjusted, dropped


def ranking(
    per_df: pd.DataFrame,
    weights: dict[str, float],
) -> pd.DataFrame:
    """Leaderboard: one row per run, prediction score beside its own input's.

    Columns: ``rank, run, objective, recovery, denoise, input_objective,
    improvement, measured_terms, weighted_terms``.  ``improvement`` is how much
    of the input's penalty the model removed — the number that says whether a
    model earned its score or inherited it from an easy baseline.
    """
    columns = [
        "rank",
        "run",
        "objective",
        "recovery",
        "denoise",
        "input_objective",
        "improvement",
        "measured_terms",
        "weighted_terms",
    ]
    scored = objective_frame(per_df, weights)
    if scored.empty:
        return pd.DataFrame(columns=columns)

    predicted = scored[scored["source"] == "output"].set_index("run")
    if predicted.empty:
        return pd.DataFrame(columns=columns)
    baseline = scored[scored["source"] == "input"].set_index("run")["objective"]

    rows: list[dict[str, Any]] = []
    for run, row in predicted.iterrows():
        start = float(baseline.get(run, float("nan")))
        rows.append(
            {
                "run": str(run),
                "objective": float(row["objective"]),
                "recovery": float(row["recovery"]),
                "denoise": float(row["denoise"]),
                "input_objective": start,
                "improvement": start - float(row["objective"]),
                "measured_terms": int(row["measured_terms"]),
                "weighted_terms": int(row["weighted_terms"]),
            }
        )
    frame = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame[columns]
