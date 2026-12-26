"""The thesis objective (version 1, and with the peri-lesion ring) in the app.

The score ranks on recovery only and holds calibration and overshoot to
limits, so the tests pin the things that make it differ from the search
objective: every error is a share of an input's (the run's own, or another
run's matched case by case), a limit is free inside and expensive outside, and
a limit that could not be checked is reported as unchecked rather than passed.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from spectro_ui.services import metric_service
from spectro_ui.services import thesis_score_service as thesis


def _row(
    run: str, patient: str, organ: str, metric: str, value: float, source: str
) -> dict[str, object]:
    return {
        "run": run,
        "patient_id": patient,
        "sample_idx": int(patient[-1]),
        "organ": organ,
        "metric": metric,
        "value": value,
        "source": source,
    }


#: (patient, lesion, volume ml, output RC, input RC). Classes 1-5 ml: pat1/1
#: (|1-RC| 0.2 vs 0.5) and pat2/2, whose prediction has no finite RC (charged
#: 1.0, input 0.6); 5-10 ml: 0.1 vs 0.4; >= 10 ml: 0.1 vs 0.3.
_LESIONS = (
    ("pat1", 1, 2.0, 0.8, 0.5),
    ("pat1", 2, 7.0, 0.9, 0.6),
    ("pat2", 1, 12.0, 1.1, 0.7),
    ("pat2", 2, 3.0, math.nan, 0.4),
)
#: Per patient: (kidney RC, body RC, overshoot) for output, then input.
_CASES = {
    "pat1": ((0.9, 1.05, 0.04), (0.6, 1.2, 0.2)),
    "pat2": ((1.1, 0.95, 0.06), (0.8, 0.8, 0.2)),
}
#: Recovery by hand: class shares (0.6/0.55, 0.1/0.4, 0.1/0.3), kidney 0.1/0.3.
_LESION_MEAN = (0.6 / 0.55 + 0.25 + 1.0 / 3.0) / 3.0
_KIDNEY_SHARE = 1.0 / 3.0
_R = (_LESION_MEAN + 0.5 * _KIDNEY_SHARE) / 1.5


def _lesion_rows(run: str, *, large: bool) -> list[dict[str, object]]:
    """Per-lesion blocks of both sides; ``large=False`` leaves out >= 10 ml."""
    rows: list[dict[str, object]] = []
    for patient, lesion, volume, out_rc, in_rc in _LESIONS:
        if not large and volume >= 10.0:
            continue
        for source, rc in (("output", out_rc), ("input", in_rc)):
            organ = f"lesion_{lesion}"
            rows.append(_row(run, patient, organ, "volume_ml", volume, source))
            rows.append(_row(run, patient, organ, "rc_lesionmap", rc, source))
    return rows


def _case_rows(run: str, *, overshoot: bool) -> list[dict[str, object]]:
    """Kidney, body and (unless ``overshoot=False`` on the output) overshoot."""
    rows: list[dict[str, object]] = []
    for patient, sides in _CASES.items():
        for source, (kidney, body, over) in zip(
            ("output", "input"), sides, strict=True
        ):
            rows.append(_row(run, patient, "kidney", "rc_lesionmap", kidney, source))
            rows.append(_row(run, patient, "body", "rc", body, source))
            if overshoot or source == "input":
                rows.append(_row(run, patient, "other", "overshoot", over, source))
    return rows


def _cohort(
    run: str = "A", *, large: bool = True, overshoot: bool = True, inputs: bool = True
) -> list[dict[str, object]]:
    rows = _lesion_rows(run, large=large) + _case_rows(run, overshoot=overshoot)
    return rows if inputs else [r for r in rows if r["source"] == "output"]


def _with_ring(
    rows: list[dict[str, object]], run: str = "A"
) -> list[dict[str, object]]:
    """Ring RC 3/5 (|1-RC| mean 3) on the prediction, 6/8 (mean 6) on the input."""
    ring = {"pat1": (3.0, 6.0), "pat2": (5.0, 8.0)}
    for patient, (out_rc, in_rc) in ring.items():
        rows.append(_row(run, patient, "lesion_ring", "rc", out_rc, "output"))
        rows.append(_row(run, patient, "lesion_ring", "rc", in_rc, "input"))
    return rows


def _score(rows: list[dict[str, object]], **params: object) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return thesis.scores(thesis.terms_frame(frame), thesis.ThesisParams(**params))


def _only(scored: pd.DataFrame, run: str = "A") -> pd.Series:
    return scored.set_index("run").loc[run]


def test_inside_both_limits_the_score_is_the_recovery_share() -> None:
    row = _only(_score(_cohort()))

    assert row["R"] == pytest.approx(_R)
    assert row["S"] == pytest.approx(_R)
    assert row["penalty"] == 0.0
    assert bool(row["feasible"])
    assert row["limits"] == "inside"
    assert row["rank"] == 1


def test_a_lesion_without_a_finite_rc_is_charged_one() -> None:
    row = _only(_score(_cohort()))

    assert row["e_1to5ml"] == pytest.approx((0.2 + 1.0) / 2)
    assert row["n_1to5ml"] == 2
    assert row["r_1to5ml"] == pytest.approx(0.6 / 0.55)


def test_leaving_the_body_tolerance_costs_the_penalty_per_unit_excess() -> None:
    rows = _cohort()
    for r in rows:
        if r["organ"] == "body" and r["source"] == "output":
            r["value"] = 1.2 if r["patient_id"] == "pat1" else 0.8  # B = 0.2
    row = _only(_score(rows))

    assert row["body_excess"] == pytest.approx(1.0)
    assert row["S"] == pytest.approx(_R + 10.0)
    assert not bool(row["feasible"])
    assert row["limits"] == "outside: body RC"


def test_the_overshoot_limit_is_a_share_of_the_input() -> None:
    rows = _cohort()
    for r in rows:
        if r["organ"] == "other" and r["source"] == "output":
            r["value"] = 0.15  # limit 0.5 x 0.2 = 0.1 -> excess 0.5
    row = _only(_score(rows))

    assert row["overshoot_limit"] == pytest.approx(0.1)
    assert row["S"] == pytest.approx(_R + 5.0)
    assert row["limits"] == "outside: overshoot"


def test_an_unmeasured_overshoot_is_unchecked_not_passed() -> None:
    """An evaluation without the ``other`` block cannot be called feasible."""
    row = _only(_score(_cohort(overshoot=False)))

    assert bool(row["scored"])
    assert not bool(row["overshoot_checked"])
    assert not bool(row["feasible"])
    assert row["S"] == pytest.approx(_R)
    assert row["limits"] == "inside (overshoot not measured)"


def test_the_ring_version_adds_the_ring_share() -> None:
    row = _only(_score(_with_ring(_cohort()), with_ring=True))

    ring_share = 3.0 / 6.0
    assert row["r_ring"] == pytest.approx(ring_share)
    expected = (_LESION_MEAN + 0.5 * _KIDNEY_SHARE + 0.5 * ring_share) / 2.0
    assert row["R"] == pytest.approx(expected)


def test_the_ring_version_does_not_score_a_run_without_the_ring() -> None:
    """Falling back to version 1 would put two scores in one ranking."""
    ring = _only(_score(_cohort(), with_ring=True))
    plain = _only(_score(_cohort()))

    assert not bool(ring["scored"])
    assert pd.isna(ring["rank"])
    assert "peri-lesion ring" in ring["reason"]
    assert bool(plain["scored"])


def test_an_empty_size_class_drops_out_of_the_lesion_mean() -> None:
    row = _only(_score(_cohort(large=False)))

    assert row["lesion_classes"] == 2
    lesion_mean = (0.6 / 0.55 + 0.25) / 2.0
    assert row["R"] == pytest.approx((lesion_mean + 0.5 * _KIDNEY_SHARE) / 1.5)


def test_weights_and_tolerances_come_from_the_params() -> None:
    row = _only(_score(_cohort(), kidney_weight=0.0, tau_body=0.04))

    assert row["R"] == pytest.approx(_LESION_MEAN)
    # B = 0.05 against a 0.04 tolerance: 25 % excess.
    assert row["penalty"] == pytest.approx(10.0 * 0.25)


def test_runs_rank_by_score_and_unscorable_runs_come_last() -> None:
    worse = _cohort("B")
    for r in worse:
        if r["organ"] == "kidney" and r["source"] == "output":
            r["value"] = 0.7  # kidney error 0.3 = the input's
    rows = [*_cohort("A"), *worse, *_cohort("C", inputs=False)]
    ranked = _score(rows)

    assert list(ranked["run"]) == ["A", "B", "C"]
    assert list(ranked["rank"].astype("object")) == [1, 2, pd.NA]
    assert ranked.set_index("run").loc["C", "reason"].startswith("no uncorrected-input")


def test_nothing_to_score_gives_empty_frames() -> None:
    assert thesis.terms_frame(pd.DataFrame()).empty
    assert thesis.scores(thesis.terms_frame(pd.DataFrame())).empty


def test_scores_evaluator_records_as_the_page_loads_them() -> None:
    """Through ``per_sample_dataframe``: a ``null`` RC is dropped on load, and
    the lesion it belonged to is still charged 1.0 by its volume."""
    records = [
        {
            "patient_id": "pat1",
            "sample_idx": 0,
            "output": {
                "kidney": {"rc_lesionmap": 0.9},
                "body": {"rc": 1.0},
                "other": {"overshoot": 0.05},
                "lesion_1": {"volume_ml": 2.0, "rc_lesionmap": None},
                "lesion_2": {"volume_ml": 6.0, "rc_lesionmap": 0.9},
                "lesion_3": {"volume_ml": 20.0, "rc_lesionmap": 1.0},
            },
            "input": {
                "kidney": {"rc_lesionmap": 0.5},
                "body": {"rc": 1.1},
                "other": {"overshoot": 0.2},
                "lesion_1": {"volume_ml": 2.0, "rc_lesionmap": 0.5},
                "lesion_2": {"volume_ml": 6.0, "rc_lesionmap": 0.5},
                "lesion_3": {"volume_ml": 20.0, "rc_lesionmap": 0.8},
            },
        }
    ]
    frame = metric_service.per_sample_dataframe(records)
    frame.insert(0, "run", "evaluated")
    row = _only(thesis.scores(thesis.terms_frame(frame)), "evaluated")

    assert row["e_1to5ml"] == pytest.approx(1.0)
    assert row["r_1to5ml"] == pytest.approx(2.0)
    assert row["r_ge10ml"] == pytest.approx(0.0)
    assert row["cases"] == 1


# ---------------------------------------------------------------------------
# Reference input: a run from another reconstruction scored against the
# standard input, matched by patient and time point
# ---------------------------------------------------------------------------


def _as_dataset(rows: list[dict[str, object]], dataset: str) -> list[dict[str, object]]:
    """Case ids as the evaluator writes them: ``patient-00<n>_<dataset>-t24``."""
    return [
        {**r, "patient_id": f"patient-00{str(r['patient_id'])[-1]}_{dataset}-t24"}
        for r in rows
    ]


def _recon_arm() -> list[dict[str, object]]:
    """The standard prediction on a worse input of its own, plus a case the
    standard dataset does not have."""
    rows = _cohort("arm")
    for r in rows:
        if r["organ"] == "kidney" and r["source"] == "input":
            r["value"] = 0.5  # kidney error 0.5 instead of 0.3
    rows.append(_row("arm", "pat3", "kidney", "rc_lesionmap", 0.9, "output"))
    rows.append(_row("arm", "pat3", "kidney", "rc_lesionmap", 0.5, "input"))
    return _as_dataset(rows, "ds-arm")


def _standard_and_arm() -> pd.DataFrame:
    standard = _as_dataset(_cohort("std"), "ds-std")
    return pd.DataFrame([*standard, *_recon_arm()])


def test_parse_case_id_splits_patient_timepoint_and_dataset() -> None:
    parsed = thesis.parse_case_id(
        "patient-005_spectro-nn8-osem10iter-plain-smimaponly-t168"
    )

    assert parsed == ("patient-005/t168", "spectro-nn8-osem10iter-plain-smimaponly")
    assert thesis.parse_case_id("test") is None


def test_a_recon_arm_is_scored_against_the_reference_input_on_shared_cases() -> None:
    frame = _standard_and_arm()
    own = thesis.scores(thesis.terms_frame(frame)).set_index("run")
    rebased = thesis.scores(thesis.terms_frame(frame, {"arm": "std"})).set_index("run")

    # Same prediction as the standard run on the shared cases, so against the
    # standard input it scores exactly what the standard run scores ...
    assert rebased.loc["arm", "R"] == pytest.approx(rebased.loc["std", "R"])
    assert rebased.loc["std", "R"] == pytest.approx(_R)
    # ... while against its own, worse input it looked better than it is.
    assert own.loc["arm", "R"] < rebased.loc["arm", "R"]
    assert rebased.loc["arm", "reference"] == "std"
    assert rebased.loc["arm", "cases"] == 2
    assert rebased.loc["arm", "note"] == (
        "scored against the input of std (ds-std) on 2 shared cases; "
        "1 of its cases left out"
    )
    assert rebased.loc["std", "note"] == ""


def test_unmatchable_case_ids_keep_their_own_input_with_a_note() -> None:
    frame = pd.DataFrame([*_as_dataset(_cohort("std"), "ds-std"), *_cohort("arm")])
    row = thesis.scores(thesis.terms_frame(frame, {"arm": "std"})).set_index("run")

    assert row.loc["arm", "reference"] == "arm"
    assert "do not match" in row.loc["arm", "note"]
    assert row.loc["arm", "R"] == pytest.approx(_R)


def test_the_majority_dataset_is_the_default_reference() -> None:
    """Coupled cases do not change a run's dataset; a run on another dataset
    is preselected, one whose ids do not parse is left alone."""
    std = _as_dataset(_cohort("std"), "ds-std")
    std[0] = {**std[0], "patient_id": "patient-001_ds-std-coupled-t24"}
    frame = pd.DataFrame(
        [*std, *_as_dataset(_cohort("std2"), "ds-std"), *_recon_arm(), *_cohort("old")]
    )
    datasets = thesis.input_datasets(frame).set_index("run")

    assert datasets.loc["std", "dataset"] == "ds-std"
    assert datasets.loc["arm", "dataset"] == "ds-arm"
    assert pd.isna(datasets.loc["old", "dataset"])
    assert thesis.default_references(datasets.reset_index()) == ("std", ["arm"])


def test_without_a_clear_majority_nothing_is_remapped() -> None:
    """One standard run beside one recon arm: which input is the baseline is
    the user's call, not the case count's (the arm has more cases)."""
    datasets = thesis.input_datasets(_standard_and_arm())

    reference, others = thesis.default_references(datasets)

    assert others == []
    assert reference == "arm"


# ---------------------------------------------------------------------------
# What S is made of
# ---------------------------------------------------------------------------


def test_the_parts_of_a_run_sum_to_its_score() -> None:
    rows = _with_ring(_cohort())
    for r in rows:
        if r["organ"] == "body" and r["source"] == "output":
            r["value"] = 1.2 if r["patient_id"] == "pat1" else 0.8  # B = 0.2
    params = thesis.ThesisParams(with_ring=True)
    ranked = thesis.scores(thesis.terms_frame(pd.DataFrame(rows)), params)

    parts = thesis.score_parts(ranked, params).set_index("part")["value"]

    assert parts.sum() == pytest.approx(ranked.iloc[0]["S"])
    assert parts["body_limit"] == pytest.approx(10.0)
    assert "overshoot_limit" not in parts  # inside its limit: no empty segment
    assert parts["ring"] == pytest.approx(0.5 * 0.5 / 2.0)


def test_the_plain_version_has_no_ring_part() -> None:
    params = thesis.ThesisParams()
    ranked = thesis.scores(thesis.terms_frame(pd.DataFrame(_with_ring(_cohort()))))

    parts = thesis.score_parts(ranked, params)

    assert "ring" not in set(parts["part"])
    assert parts["value"].sum() == pytest.approx(_R)
