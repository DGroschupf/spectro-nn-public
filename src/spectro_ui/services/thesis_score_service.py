"""The thesis objective, scored over the runs the Compare page loaded.

The search objective (:mod:`objective_service`) adds every penalty up with
fixed weights. Body NMAE alone is about 40 % of it, and calibration trades
linearly against recovery, so a model can win it while losing lesions. The
thesis asks for lesion and kidney recovery while the SPECT stays
quantitative, so this score ranks on recovery alone and holds calibration and
overshoot to tolerances instead::

    R = (mean_c e_c / e_c,in  +  w_K * e_K / e_K,in) / (1 + w_K)
    B = mean per-case |1 - body RC|                  tolerance tau_B
    W = mean per-case overshoot outside the organs   tolerance tau_W * W_in
    S = R + P * [ (B / tau_B - 1)+  +  (W / (tau_W * W_in) - 1)+ ]

* ``c`` runs over the lesion size classes 1-5, 5-10 and >= 10 ml; ``e_c`` is
  the mean ``|1 - RC|`` over every lesion of that class in the cohort, each
  lesion counting once. A lesion whose RC is not finite is charged 1.0, as the
  search charges a degenerate case.
* ``e_K`` is the mean per-case ``|1 - kidney RC|``.
* ``_in`` is the same quantity on the run's uncorrected input, so the input
  scores R = 1, and R = 0.4 means 60 % of its recovery error is gone.

Inside both tolerances only R ranks; outside them the violation dominates: a
10 % excess over a tolerance costs 1.0, the input's whole recovery error.

The *ring* version adds the peri-lesion ring (tissue within three steps
outside the lesions, where spill-out lands) as one more recovery term,
``w_ring * e_ring / e_ring,in`` with ``e_ring`` the mean per-case
``|1 - ring RC|``, and divides by ``1 + w_K + w_ring``.

The defaults are the ones the configuration searches were re-scored with,
fixed before any ranking was read.

**Reference input.** By default a run is divided by its own input. A run
whose input comes from another reconstruction (the recon arms without blur or
penalty) would then be measured against a different baseline, so it can be
scored against another run's input instead: cases are matched by patient and
time point from the case id (``patient-005_<dataset>-t168``), both sides are
restricted to the shared cases, and the other run's input supplies ``_in``.
The ``<dataset>`` part names the reconstruction, which is how
:func:`default_references` finds the runs that need it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from spectro_ui.services import metric_catalog as mcat


@dataclass(frozen=True)
class LesionClass:
    """One lesion size class of the recovery term."""

    key: str
    label: str
    low_ml: float
    high_ml: float


LESION_CLASSES: tuple[LesionClass, ...] = (
    LesionClass("1to5ml", "Lesions 1–5 ml", 1.0, 5.0),
    LesionClass("5to10ml", "Lesions 5–10 ml", 5.0, 10.0),
    LesionClass("ge10ml", "Lesions ≥ 10 ml", 10.0, math.inf),
)

#: Charged for a lesion whose RC is not finite, like the search's degenerate case.
DEGENERATE_LESION_PENALTY = 1.0

#: ``(organ, metric)`` of the per-case quantities, keyed by term column.
_CASE_TERMS: dict[str, tuple[str, str, bool]] = {
    # column: (organ, metric, taken as |1 - value|)
    "e_kidney": ("kidney", "rc_lesionmap", True),
    "e_ring": ("lesion_ring", "rc", True),
    "body_dev": ("body", "rc", True),
    "overshoot": ("other", "overshoot", False),
}
_LESION_METRICS = ("volume_ml", "rc_lesionmap")
_CASE_KEYS = ("patient_id", "sample_idx")

#: ``patient-005_<dataset>-t168``. The dataset part names the reconstruction
#: (``spectro-nn8-osem10iter-plain-smimaponly``); a ``-coupled`` variant of the
#: same dataset marks coupled patients and is outvoted inside a run.
_CASE_ID = re.compile(r"^(?P<patient>patient-\d+)_(?P<dataset>.+)-(?P<timepoint>t\d+)$")

TERM_COLUMNS = [
    "run",
    "source",
    "reference",
    "note",
    "cases",
    *[f"e_{c.key}" for c in LESION_CLASSES],
    *[f"n_{c.key}" for c in LESION_CLASSES],
    *_CASE_TERMS,
]

RATIO_COLUMNS = [*[f"r_{c.key}" for c in LESION_CLASSES], "r_kidney", "r_ring"]

SCORE_COLUMNS = [
    "rank",
    "run",
    "S",
    "R",
    "penalty",
    "limits",
    "feasible",
    "body_dev",
    "body_excess",
    "overshoot",
    "overshoot_limit",
    "overshoot_excess",
    "body_checked",
    "overshoot_checked",
    *RATIO_COLUMNS,
    "lesion_classes",
    *[f"e_{c.key}" for c in LESION_CLASSES],
    *[f"n_{c.key}" for c in LESION_CLASSES],
    "e_kidney",
    "e_ring",
    "cases",
    "reference",
    "note",
    "scored",
    "reason",
]


@dataclass(frozen=True)
class ThesisParams:
    """Tolerances and weights of the thesis score.

    Attributes:
        tau_body: Largest mean per-case ``|1 - body RC|`` inside the limits.
        tau_overshoot_rel: Largest overshoot outside the organs, as a share of
            the run's uncorrected input.
        kidney_weight: Kidneys against the mean of the lesion classes (1).
        ring_weight: Peri-lesion ring against the same; used with ``with_ring``.
        penalty: Added to S per unit of relative excess over a tolerance.
        with_ring: Score the ring version.
    """

    tau_body: float = 0.10
    tau_overshoot_rel: float = 0.5
    kidney_weight: float = 0.5
    ring_weight: float = 0.5
    penalty: float = 10.0
    with_ring: bool = False


# ---------------------------------------------------------------------------
# Terms: recovery errors and the constrained quantities per run and source
# ---------------------------------------------------------------------------


def terms_frame(
    per_df: pd.DataFrame, references: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Recovery errors and the two constrained quantities per run and source.

    *per_df* is the Compare page's per-patient frame *with* the per-lesion
    blocks (``lesion_<n>``), which the pooled views leave out. ``NaN`` marks a
    quantity the run did not measure.

    *references* maps a run to the run whose input it is scored against. Its
    ``input`` row is then that run's input on the cases both share, and its
    ``output`` row is restricted to the same cases; ``note`` says so. A run
    whose case ids cannot be matched keeps its own input, with a note.
    """
    needed = {"run", "source", "organ", "metric", "value"}
    if per_df.empty or not needed <= set(per_df.columns):
        return pd.DataFrame(columns=TERM_COLUMNS)
    relevant = relevant_rows(per_df)
    mapping = {
        str(run): str(ref) for run, ref in (references or {}).items() if run != ref
    }
    if mapping and "patient_id" in relevant.columns:
        relevant = relevant.assign(case=_case_column(relevant["patient_id"]))
    else:
        mapping = {}
    rows: list[dict[str, Any]] = []
    for run, run_rows in relevant.groupby("run", sort=True):
        reference = mapping.get(str(run))
        ref_rows = relevant[relevant["run"] == reference] if reference else None
        rows.extend(_run_terms(str(run), run_rows, reference, ref_rows))
    return pd.DataFrame(rows, columns=TERM_COLUMNS)


def _run_terms(
    run: str, rows: pd.DataFrame, reference: str | None, ref_rows: pd.DataFrame | None
) -> list[dict[str, Any]]:
    """One run's term rows, against its own input or *reference*'s."""
    outputs = rows[rows["source"] == "output"]
    own_input = rows[rows["source"] == "input"]
    note = ""
    if reference is not None and ref_rows is not None:
        ref_input = ref_rows[ref_rows["source"] == "input"]
        shared = set(outputs["case"].dropna()) & set(ref_input["case"].dropna())
        if shared:
            left_out = outputs["case"].dropna().nunique() - len(shared)
            dataset = _dataset_of(ref_input["patient_id"]) or "dataset unknown"
            note = (
                f"scored against the input of {reference} ({dataset}) on "
                f"{len(shared)} shared cases"
                + (f"; {left_out} of its cases left out" if left_out else "")
            )
            return [
                _term_row(
                    run,
                    "output",
                    reference,
                    note,
                    outputs[outputs["case"].isin(shared)],
                ),
                _term_row(
                    run,
                    "input",
                    reference,
                    note,
                    ref_input[ref_input["case"].isin(shared)],
                ),
            ]
        note = f"case ids do not match {reference}'s; scored against its own input"
    return [
        _term_row(run, source, run, note, scope)
        for source, scope in (("output", outputs), ("input", own_input))
        if not scope.empty
    ]


def _term_row(
    run: str, source: str, reference: str, note: str, scope: pd.DataFrame
) -> dict[str, Any]:
    return {
        "run": run,
        "source": source,
        "reference": reference,
        "note": note,
        **_terms(scope),
    }


def _case_column(patient_ids: pd.Series) -> pd.Series:
    """Case key (``patient-005/t168``) per row, ``None`` for an unmatchable id."""
    keys: dict[object, str | None] = {}
    for pid in patient_ids.unique():
        parsed = parse_case_id(pid)
        keys[pid] = parsed[0] if parsed else None
    return patient_ids.map(keys)


def _dataset_of(patient_ids: pd.Series) -> str | None:
    """The most common dataset among case ids, one vote per case.

    A run's few ``-coupled`` cases are outvoted by the rest of its dataset.
    """
    parsed = [parse_case_id(pid) for pid in patient_ids.unique()]
    datasets = Counter(p[1] for p in parsed if p is not None)
    return datasets.most_common(1)[0][0] if datasets else None


def parse_case_id(patient_id: object) -> tuple[str, str] | None:
    """``(case key, dataset)`` of a case id, or ``None`` when it has no such form.

    ``patient-005_spectro-nn8-osem10iter-plain-smimaponly-t168`` gives
    ``("patient-005/t168", "spectro-nn8-osem10iter-plain-smimaponly")``.
    """
    match = _CASE_ID.match(str(patient_id))
    if match is None:
        return None
    return f"{match['patient']}/{match['timepoint']}", match["dataset"]


def input_datasets(per_df: pd.DataFrame) -> pd.DataFrame:
    """Per run: the dataset its input cases come from, and its case count.

    ``dataset`` is the most common one among the run's cases (a few
    ``-coupled`` cases do not change it), ``None`` when no case id parses.
    """
    columns = ["run", "dataset", "cases"]
    needed = {"run", "source", "patient_id"}
    if per_df.empty or not needed <= set(per_df.columns):
        return pd.DataFrame(columns=columns)
    keys = ["run", *_case_keys(per_df)]
    cases = per_df.loc[per_df["source"] == "input", keys].drop_duplicates()
    rows: list[dict[str, Any]] = []
    for run, group in cases.groupby("run", sort=True):
        rows.append(
            {
                "run": str(run),
                "dataset": _dataset_of(group["patient_id"]),
                "cases": len(group),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def default_references(datasets: pd.DataFrame) -> tuple[str | None, list[str]]:
    """The reference run and the runs to score against its input, by default.

    The reference input is the dataset most runs were evaluated on, taken
    from its run with the most cases. Runs on any other dataset — another
    reconstruction — are scored against it; runs whose ids do not parse keep
    their own input. Without a clear majority (two datasets with as many runs
    each) nothing is remapped: which input is the standard one is then the
    user's call, not a case count's.
    """
    known = datasets.dropna(subset=["dataset"])
    if known.empty:
        return None, []
    per_dataset = (
        known.groupby("dataset")
        .agg(runs=("run", "size"), cases=("cases", "sum"))
        .sort_values(["runs", "cases"], ascending=False)
    )
    majority = per_dataset.index[0]
    candidates = known[known["dataset"] == majority].sort_values(
        ["cases", "run"], ascending=[False, True]
    )
    reference = str(candidates.iloc[0]["run"])
    runs = per_dataset["runs"].tolist()
    if len(runs) > 1 and runs[0] == runs[1]:
        return reference, []
    others = sorted(str(r) for r in known.loc[known["dataset"] != majority, "run"])
    return reference, others


def relevant_rows(per_df: pd.DataFrame) -> pd.DataFrame:
    """The rows the score reads — a small slice of a frame of every metric.

    Slicing is the costly step on a page's worth of runs; pass the slice to
    :func:`terms_frame` and :func:`input_datasets` to do it once.
    """
    organs = per_df["organ"]
    lesion_organs = [o for o in organs.unique() if mcat.is_lesion_instance(str(o))]
    lesion_rows = organs.isin(lesion_organs) & per_df["metric"].isin(_LESION_METRICS)
    case_rows = pd.Series(False, index=per_df.index)
    for organ, metric, _ in _CASE_TERMS.values():
        case_rows |= (organs == organ) & (per_df["metric"] == metric)
    return per_df[lesion_rows | case_rows]


def _terms(scope: pd.DataFrame) -> dict[str, Any]:
    """One run and source: every column of :data:`TERM_COLUMNS` but the keys."""
    terms: dict[str, Any] = {"cases": _case_count(scope)}
    terms.update(_lesion_class_errors(_lesion_table(scope)))
    for column, (organ, metric, deviation) in _CASE_TERMS.items():
        terms[column] = _case_mean(scope, organ, metric, deviation=deviation)
    return terms


def _case_keys(frame: pd.DataFrame) -> list[str]:
    return [key for key in _CASE_KEYS if key in frame.columns]


def _case_count(scope: pd.DataFrame) -> int:
    keys = _case_keys(scope)
    return len(scope[keys].drop_duplicates()) if keys else 0


def _case_mean(
    scope: pd.DataFrame, organ: str, metric: str, *, deviation: bool
) -> float:
    """Mean over the cases of *metric* (as ``|1 - value|`` when *deviation*)."""
    selected = scope[(scope["organ"] == organ) & (scope["metric"] == metric)]
    values = pd.to_numeric(selected["value"], errors="coerce").astype(float)
    values = values[np.isfinite(values)]
    if values.empty:
        return math.nan
    if deviation:
        values = (1.0 - values).abs()
    return float(values.mean())


def _lesion_table(scope: pd.DataFrame) -> pd.DataFrame:
    """One row per lesion: its reference volume and its RC (``NaN`` if missing)."""
    blocks = scope[scope["metric"].isin(_LESION_METRICS)]
    blocks = blocks[blocks["organ"].map(lambda o: mcat.is_lesion_instance(str(o)))]
    if blocks.empty:
        return pd.DataFrame(columns=["volume_ml", "rc"])
    keys = [*_case_keys(blocks), "organ", "metric"]
    values = blocks.assign(value=pd.to_numeric(blocks["value"], errors="coerce"))
    table = values.groupby(keys, dropna=False)["value"].first().unstack("metric")
    if "volume_ml" not in table.columns:
        return pd.DataFrame(columns=["volume_ml", "rc"])
    rc = table["rc_lesionmap"] if "rc_lesionmap" in table.columns else math.nan
    lesions = pd.DataFrame({"volume_ml": table["volume_ml"], "rc": rc}).astype(float)
    # A lesion without a volume has no size class.
    return lesions[np.isfinite(lesions["volume_ml"])]


def _lesion_class_errors(lesions: pd.DataFrame) -> dict[str, float | int]:
    """``e_<class>`` (mean ``|1 - RC|``) and ``n_<class>`` (lesion count)."""
    out: dict[str, float | int] = {}
    for cls in LESION_CLASSES:
        volume = lesions["volume_ml"].astype(float)
        inside = (volume >= cls.low_ml) & (volume < cls.high_ml)
        members = pd.to_numeric(lesions.loc[inside, "rc"], errors="coerce").astype(
            float
        )
        deviation = (
            (1.0 - members).abs().where(np.isfinite(members), DEGENERATE_LESION_PENALTY)
        )
        out[f"e_{cls.key}"] = float(deviation.mean()) if len(members) else math.nan
        out[f"n_{cls.key}"] = len(members)
    return out


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def scores(terms: pd.DataFrame, params: ThesisParams | None = None) -> pd.DataFrame:
    """One row per run, lowest S first; runs that cannot be scored come last.

    Each run is normalised by its *own* input. ``scored`` is False when the
    run lacks input records or a weighted recovery term (``reason`` names
    it); ``feasible`` is True only when both limits were checked and held.
    """
    params = params or ThesisParams()
    if terms.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    predicted = terms[terms["source"] == "output"].set_index("run")
    inputs = terms[terms["source"] == "input"].set_index("run")
    rows = [
        _score_row(
            str(run),
            pred,
            inputs.loc[run] if run in inputs.index else None,
            params,
        )
        for run, pred in predicted.iterrows()
    ]
    if not rows:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    # reindex: a run without input rows carries no ratio or limit columns.
    frame = pd.DataFrame(rows).reindex(columns=SCORE_COLUMNS)
    frame = frame.sort_values(
        ["scored", "S"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)
    scored = frame["scored"].astype(bool)
    frame["rank"] = scored.cumsum().where(scored).astype("Int64")
    return frame


def _score_row(
    run: str, pred: pd.Series, ref: pd.Series | None, params: ThesisParams
) -> dict[str, Any]:
    """R, the limits and S for one run against its input row *ref*.

    *ref* is the run's own input or, with a reference, the other run's input
    on the shared cases (:func:`terms_frame` builds it either way).
    """
    row: dict[str, Any] = {
        "run": run,
        "reference": pred.get("reference", run),
        "note": pred.get("note", "") or "",
        "cases": int(pred["cases"]),
        **{f"e_{c.key}": float(pred[f"e_{c.key}"]) for c in LESION_CLASSES},
        **{f"n_{c.key}": int(pred[f"n_{c.key}"]) for c in LESION_CLASSES},
        "e_kidney": float(pred["e_kidney"]),
        "e_ring": float(pred["e_ring"]),
        "R": math.nan,
        "penalty": math.nan,
        "S": math.nan,
        "scored": False,
        "reason": "",
    }
    if ref is None:
        row["reason"] = "no uncorrected-input records to normalise by"
        return row
    ratios = _ratios(pred, ref)
    limits = _limits(pred, ref, params)
    row.update(ratios)
    row.update(limits)
    recovery, missing = _recovery(ratios, params)
    if missing:
        row["reason"] = "not measured: " + ", ".join(missing)
        return row
    penalty = params.penalty * (limits["body_excess"] + limits["overshoot_excess"])
    row.update(
        {"R": recovery, "penalty": penalty, "S": recovery + penalty, "scored": True}
    )
    return row


def _ratio(value: float, ref: float) -> float:
    """``value / ref``, or ``NaN`` when either is missing or ``ref`` is not positive."""
    if not (math.isfinite(value) and math.isfinite(ref)) or ref <= 0:
        return math.nan
    return value / ref


def _ratios(pred: pd.Series, ref: pd.Series) -> dict[str, float | int]:
    """Each recovery error as a share of the input's, plus the class count."""
    ratios: dict[str, float | int] = {
        f"r_{c.key}": _ratio(float(pred[f"e_{c.key}"]), float(ref[f"e_{c.key}"]))
        for c in LESION_CLASSES
    }
    ratios["r_kidney"] = _ratio(float(pred["e_kidney"]), float(ref["e_kidney"]))
    ratios["r_ring"] = _ratio(float(pred["e_ring"]), float(ref["e_ring"]))
    ratios["lesion_classes"] = sum(
        math.isfinite(ratios[f"r_{c.key}"]) for c in LESION_CLASSES
    )
    return ratios


def _recovery(
    ratios: dict[str, float | int], params: ThesisParams
) -> tuple[float, list[str]]:
    """R, or ``NaN`` and the names of the weighted terms that were not measured.

    A size class without lesions in the cohort drops out of the lesion mean;
    ``lesion_classes`` says how many were left.
    """
    classes = [float(ratios[f"r_{c.key}"]) for c in LESION_CLASSES]
    present = [value for value in classes if math.isfinite(value)]
    parts = [
        ("lesion RC by size", float(np.mean(present)) if present else math.nan, 1.0),
        ("kidney RC", float(ratios["r_kidney"]), params.kidney_weight),
    ]
    if params.with_ring:
        parts.append(
            (
                "peri-lesion ring RC (lesion_ring)",
                float(ratios["r_ring"]),
                params.ring_weight,
            )
        )
    active = [(name, value, weight) for name, value, weight in parts if weight > 0]
    missing = [name for name, value, _ in active if not math.isfinite(value)]
    if missing:
        return math.nan, missing
    total = sum(weight for _, _, weight in active)
    return sum(value * weight for _, value, weight in active) / total, []


def _excess(value: float, limit: float) -> float:
    """Relative excess of *value* over *limit*, 0 inside it."""
    return max(0.0, value / limit - 1.0)


def _limits(pred: pd.Series, ref: pd.Series, params: ThesisParams) -> dict[str, Any]:
    """B and W, their limits, excesses, and whether each could be checked."""
    body = float(pred["body_dev"])
    overshoot = float(pred["overshoot"])
    limit = params.tau_overshoot_rel * float(ref["overshoot"])
    body_checked = math.isfinite(body) and params.tau_body > 0
    overshoot_checked = math.isfinite(overshoot) and math.isfinite(limit) and limit > 0
    body_excess = _excess(body, params.tau_body) if body_checked else 0.0
    overshoot_excess = _excess(overshoot, limit) if overshoot_checked else 0.0
    return {
        "body_dev": body,
        "body_excess": body_excess,
        "overshoot": overshoot,
        "overshoot_limit": limit,
        "overshoot_excess": overshoot_excess,
        "body_checked": body_checked,
        "overshoot_checked": overshoot_checked,
        "feasible": body_checked
        and overshoot_checked
        and body_excess == 0.0
        and overshoot_excess == 0.0,
        "limits": _limits_status(
            (
                ("body RC", body_checked, body_excess),
                ("overshoot", overshoot_checked, overshoot_excess),
            )
        ),
    }


def _limits_status(checks: tuple[tuple[str, bool, float], ...]) -> str:
    """``inside`` / ``outside: body RC`` …, naming limits that could not be checked."""
    broken = [name for name, checked, excess in checks if checked and excess > 0]
    unchecked = [name for name, checked, _ in checks if not checked]
    status = "outside: " + " + ".join(broken) if broken else "inside"
    if unchecked:
        status += f" ({', '.join(unchecked)} not measured)"
    return status


# ---------------------------------------------------------------------------
# What S is made of
# ---------------------------------------------------------------------------

#: ``(part, label)`` in stacking order: the recovery parts of R, then the
#: penalties for leaving a limit.
PARTS: tuple[tuple[str, str], ...] = (
    *((c.key, c.label) for c in LESION_CLASSES),
    ("kidney", "Kidneys"),
    ("ring", "Peri-lesion ring"),
    ("body_limit", "Body RC limit"),
    ("overshoot_limit", "Overshoot limit"),
)
LIMIT_PARTS = frozenset({"body_limit", "overshoot_limit"})


def score_parts(scores_frame: pd.DataFrame, params: ThesisParams) -> pd.DataFrame:
    """S split into what each part adds, one row per scored run and part.

    The recovery parts are weighted as in R — each present size class gets
    its share of the lesion mean — so they sum to R, and the limit parts add
    the penalty on top: the parts of a run sum to its S. Columns: ``run,
    part, label, value``.
    """
    columns = ["run", "part", "label", "value"]
    if scores_frame.empty:
        return pd.DataFrame(columns=columns)
    scored = scores_frame[scores_frame["scored"].astype(bool)]
    ring = params.ring_weight if params.with_ring else 0.0
    denominator = 1.0 + params.kidney_weight + ring
    labels = dict(PARTS)
    rows: list[dict[str, Any]] = []
    for row in scored.to_dict("records"):
        present = [c.key for c in LESION_CLASSES if math.isfinite(row[f"r_{c.key}"])]
        values = {key: row[f"r_{key}"] / len(present) / denominator for key in present}
        values["kidney"] = params.kidney_weight * row["r_kidney"] / denominator
        if ring > 0:
            values["ring"] = ring * row["r_ring"] / denominator
        values["body_limit"] = params.penalty * row["body_excess"]
        values["overshoot_limit"] = params.penalty * row["overshoot_excess"]
        rows.extend(
            {"run": row["run"], "part": key, "label": labels[key], "value": value}
            for key, value in values.items()
            if value > 0 or key not in LIMIT_PARTS
        )
    return pd.DataFrame(rows, columns=columns)
