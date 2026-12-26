"""The search objective, recomputed in the app.

The point of this module is that a number shown in the UI is the *same* number
the study minimised, so the contract test against
``Optimizer._compute_penalties`` is the one that matters here — the rest pins
the behaviour the optimizer does not have to care about (an input baseline, a
count of terms that were actually measured).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from spectro_ui.services import objective_service as objective


def _row(
    run: str,
    patient: str,
    organ: str,
    metric: str,
    value: float,
    source: str = "output",
) -> dict[str, object]:
    return {
        "run": run,
        "patient_id": patient,
        "organ": organ,
        "metric": metric,
        "value": value,
        "source": source,
    }


#: Two patients whose kidney RC brackets 1.0 — the case a cohort mean hides
#: and ``|1 - RC|`` per patient does not.
_KIDNEY_RC = {"pat001": 0.80, "pat002": 1.20}


@pytest.fixture
def cohort() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for patient, kidney_rc in _KIDNEY_RC.items():
        rows += [
            _row("runA", patient, "kidney", "rc_lesionmap", kidney_rc),
            _row("runA", patient, "lesion", "rc_lesionmap", 0.70),
            _row("runA", patient, "body", "nmae", 0.10),
            _row("runA", patient, "background", "leakage", 0.02),
            _row("runA", patient, "other", "overshoot", 0.04),
            _row("runA", patient, "kidney", "rc_lesionmap", 0.50, "input"),
            _row("runA", patient, "lesion", "rc_lesionmap", 0.40, "input"),
            _row("runA", patient, "body", "nmae", 0.30, "input"),
            _row("runA", patient, "background", "leakage", 0.09, "input"),
            _row("runA", patient, "other", "overshoot", 0.15, "input"),
        ]
    return pd.DataFrame(rows)


#: Per-patient numerator / denominator of the size-weighted per-lesion term,
#: as the evaluator stores them: patient 1 has one 1 ml lesion at deviation
#: 0.3 (weight 1.0), patient 2 an 8 ml lesion at deviation 0.2 (weight 0.5).
_LESION_EACH = {"pat001": (0.30, 1.0), "pat002": (0.10, 0.5)}


@pytest.fixture
def cohort_with_lesions(cohort: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for patient, (wsum, weight) in _LESION_EACH.items():
        rows += [
            _row("runA", patient, "lesion_each", "rc_absdev_wsum", wsum),
            _row("runA", patient, "lesion_each", "weight_sum", weight),
            _row("runA", patient, "lesion_each", "rc_absdev_wsum", 2 * wsum, "input"),
            _row("runA", patient, "lesion_each", "weight_sum", weight, "input"),
        ]
    return pd.concat([cohort, pd.DataFrame(rows)], ignore_index=True)


class TestWeights:
    def test_the_v8_preset_is_readable(self) -> None:
        preset = objective.weight_presets()["archived/search_loss_v8"]

        assert preset["kidney_rc"] == 1.0
        assert preset["body_nmae"] == 2.0
        assert preset["false_positive"] == 1.0

    def test_terms_a_preset_omits_fall_back_to_the_schema_default(self) -> None:
        """Hydra composes them that way, so the app has to as well."""
        preset = objective.weight_presets()["archived/search_loss_v8"]
        resolved = objective.resolve_weights(preset)

        assert "kidney_cnr_match" not in preset
        assert (
            resolved["kidney_cnr_match"]
            == objective.default_weights()["kidney_cnr_match"]
        )

    def test_every_preset_only_names_known_terms(self) -> None:
        for name, preset in objective.weight_presets().items():
            unknown = set(preset) - set(objective.TERM_BY_KEY)
            assert not unknown, f"{name}: {unknown}"

    def test_the_defaults_cover_every_term(self) -> None:
        assert set(objective.default_weights()) == set(objective.TERM_BY_KEY) | {
            objective.DEGENERATE_KEY
        }


class TestPenalties:
    def test_a_ratio_term_deviates_per_patient_before_averaging(
        self, cohort: pd.DataFrame
    ) -> None:
        """0.80 and 1.20 average to exactly 1.0; the penalty must not be 0."""
        terms = objective.term_frame(cohort, objective.default_weights())
        kidney = terms[
            (terms["term"] == "kidney_rc") & (terms["source"] == "output")
        ].iloc[0]

        assert kidney["penalty"] == pytest.approx(0.20)

    def test_a_raw_term_is_averaged_as_is(self, cohort: pd.DataFrame) -> None:
        terms = objective.term_frame(cohort, objective.default_weights())
        body = terms[
            (terms["term"] == "body_nmae") & (terms["source"] == "output")
        ].iloc[0]

        assert body["penalty"] == pytest.approx(0.10)

    def test_a_weighted_term_is_a_ratio_of_cohort_sums(
        self, cohort_with_lesions: pd.DataFrame
    ) -> None:
        """Every lesion of every patient pooled, not a mean of patient means.

        (0.30 + 0.10) / (1.0 + 0.5) = 0.267; a per-patient mean of ratios
        would give (0.30 + 0.20) / 2 = 0.25.
        """
        terms = objective.term_frame(cohort_with_lesions, objective.default_weights())
        row = terms[
            (terms["term"] == "lesion_each_rc") & (terms["source"] == "output")
        ].iloc[0]

        assert row["penalty"] == pytest.approx(0.4 / 1.5)
        assert row["measured"]
        assert row["degenerate"] == 0

    def test_a_weighted_term_without_rows_is_unmeasured(
        self, cohort: pd.DataFrame
    ) -> None:
        terms = objective.term_frame(cohort, objective.default_weights())
        row = terms[
            (terms["term"] == "lesion_each_rc") & (terms["source"] == "output")
        ].iloc[0]
        assert row["penalty"] == 0.0
        assert not row["measured"]

    def test_a_missing_term_scores_zero_and_is_flagged_unmeasured(
        self, cohort: pd.DataFrame
    ) -> None:
        """The optimizer maps a missing metric to 0, which flatters a run in a
        ranking — so the frame has to say the term was never measured."""
        terms = objective.term_frame(cohort, objective.default_weights())
        hotcore = terms[
            (terms["term"] == "kidney_rc_hotcore") & (terms["source"] == "output")
        ].iloc[0]

        assert hotcore["penalty"] == 0.0
        assert not hotcore["measured"]

    def test_contribution_is_weight_times_penalty(self, cohort: pd.DataFrame) -> None:
        weights = objective.resolve_weights({"body_nmae": 2.0})
        terms = objective.term_frame(cohort, weights)
        body = terms[
            (terms["term"] == "body_nmae") & (terms["source"] == "output")
        ].iloc[0]

        assert body["contribution"] == pytest.approx(0.20)


class TestRanking:
    def test_a_single_run_is_still_scored(self, cohort: pd.DataFrame) -> None:
        """ "How good is this model" must have an answer without a second one."""
        ranked = objective.ranking(cohort, objective.default_weights())

        assert len(ranked) == 1
        assert ranked.iloc[0]["objective"] > 0

    def test_the_input_is_scored_on_the_same_scale(self, cohort: pd.DataFrame) -> None:
        ranked = objective.ranking(cohort, objective.default_weights())
        row = ranked.iloc[0]

        assert row["input_objective"] > row["objective"]
        assert row["improvement"] == pytest.approx(
            row["input_objective"] - row["objective"]
        )

    def test_the_lower_objective_ranks_first(self) -> None:
        rows: list[dict[str, object]] = []
        for run, kidney_rc in (("good", 0.98), ("bad", 0.60)):
            rows.append(_row(run, "pat001", "kidney", "rc_lesionmap", kidney_rc))
            rows.append(_row(run, "pat001", "body", "nmae", 0.1))
        ranked = objective.ranking(pd.DataFrame(rows), objective.default_weights())

        assert list(ranked["run"]) == ["good", "bad"]
        assert list(ranked["rank"]) == [1, 2]

    def test_a_run_with_no_input_side_has_no_baseline_not_a_zero(self) -> None:
        """A zero baseline would read as "the model made it worse"."""
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "rc_lesionmap", 0.95)])

        row = objective.ranking(frame, objective.default_weights()).iloc[0]

        assert math.isnan(row["input_objective"])
        assert math.isnan(row["improvement"])

    def test_terms_weighted_to_zero_are_not_counted_as_coverage(
        self, cohort: pd.DataFrame
    ) -> None:
        """Coverage has to describe the score, and a 0-weight term is not in it."""
        weights = dict.fromkeys(objective.default_weights(), 0.0)
        weights["kidney_rc"] = 1.0

        row = objective.ranking(cohort, weights).iloc[0]

        assert row["weighted_terms"] == 1
        assert row["measured_terms"] == 1

    def test_sources_without_the_scored_metrics_give_an_empty_frame(self) -> None:
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "cnr_seg", 3.0)])

        ranked = objective.ranking(frame, objective.default_weights())

        assert not ranked.empty  # the run exists…
        assert ranked.iloc[0]["objective"] == 0.0  # …but nothing scored it
        assert ranked.iloc[0]["measured_terms"] == 0


class TestCommonTerms:
    """Across runs, a term only some of them measured is not a fair term: the
    run that never sat for it pays 0 and wins by absence."""

    def _mixed(self) -> pd.DataFrame:
        """Two runs with identical kidney RC and body NMAE — but only runA
        also measured the hot-core RC, and measured it badly."""
        rows: list[dict[str, object]] = []
        for run in ("runA", "runB"):
            for patient in ("pat001", "pat002"):
                rows += [
                    _row(run, patient, "kidney", "rc_lesionmap", 0.90),
                    _row(run, patient, "body", "nmae", 0.12),
                ]
        for patient in ("pat001", "pat002"):
            rows.append(_row("runA", patient, "kidney", "rc_lesionmap_hotcore", 0.55))
        return pd.DataFrame(rows)

    def test_unscored_terms_let_the_thinner_run_win(self) -> None:
        """The behaviour the toggle exists to fix, pinned so it stays visible."""
        weights = objective.resolve_weights(
            objective.weight_presets()["archived/search_loss_v8"]
        )

        ranked = objective.ranking(self._mixed(), weights)

        assert list(ranked["run"]) == ["runB", "runA"]

    def test_restricting_to_common_terms_makes_identical_runs_tie(self) -> None:
        weights = objective.resolve_weights(
            objective.weight_presets()["archived/search_loss_v8"]
        )

        adjusted, dropped = objective.common_term_weights(self._mixed(), weights)
        ranked = objective.ranking(self._mixed(), adjusted)

        assert "kidney_rc_hotcore" in dropped
        assert ranked["objective"].nunique() == 1
        assert set(ranked["weighted_terms"]) == {2}

    def test_a_term_every_run_measured_survives(self) -> None:
        weights = objective.resolve_weights(
            objective.weight_presets()["archived/search_loss_v8"]
        )

        _, dropped = objective.common_term_weights(self._mixed(), weights)

        assert "kidney_rc" not in dropped
        assert "body_nmae" not in dropped

    def test_a_term_already_weighted_to_zero_is_not_reported_as_dropped(
        self, cohort: pd.DataFrame
    ) -> None:
        """It was never in the score, so naming it would only be noise."""
        weights = dict.fromkeys(objective.default_weights(), 0.0)
        weights["kidney_rc"] = 1.0

        _, dropped = objective.common_term_weights(cohort, weights)

        assert dropped == []

    def test_a_single_run_loses_nothing(self, cohort: pd.DataFrame) -> None:
        """With one run, "measured by every run" is just "measured"."""
        weights = objective.resolve_weights({"kidney_rc": 1.0, "body_nmae": 1.0})

        _, dropped = objective.common_term_weights(cohort, weights)

        assert "kidney_rc" not in dropped
        assert "body_nmae" not in dropped


class TestOptimizerContract:
    """The app's score has to be the study's score, or ranking here means
    nothing. This calls the optimizer's own method on the aggregates the
    evaluator would have written for the same cohort."""

    def _aggregates(self, per_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        """``organ_metrics_mean`` as ``Evaluator._aggregate_organ_metrics``
        builds it: the cohort mean of each metric over the patients that
        scored, the ``_absdev`` companion holding the mean per-patient
        ``|1 - value|``, and the ``_n_valid`` / ``_n_degenerate`` counts (a
        degenerate case is a NaN prediction where the input scored)."""
        organs: dict[str, dict[str, float]] = {}
        predicted = per_df[per_df["source"] == "output"]
        inputs = per_df[per_df["source"] == "input"].set_index(
            ["organ", "metric", "patient_id"]
        )["value"]
        grouped = predicted.groupby(["organ", "metric"])
        for (organ, metric), rows in grouped:
            values = rows["value"]
            valid = values.dropna()
            block = organs.setdefault(str(organ), {})
            block[str(metric)] = float(valid.mean())
            block[f"{metric}_absdev"] = float((1.0 - valid).abs().mean())
            block[f"{metric}_n_valid"] = float(len(valid))
            broken = rows.loc[values.isna(), "patient_id"]
            block[f"{metric}_n_degenerate"] = float(
                sum(
                    1
                    for patient in broken
                    if not math.isnan(
                        float(inputs.get((organ, metric, patient), math.nan))
                    )
                )
            )
        # The evaluator replaces the per-lesion block by the cohort ratio of
        # the per-patient sums (``Evaluator._attach_objective_terms``).
        lesion_each = organs.get("lesion_each")
        if lesion_each and lesion_each.get("weight_sum"):
            n = lesion_each["weight_sum_n_valid"]
            lesion_each["rc_absdev"] = (
                lesion_each["rc_absdev_wsum"] * n / (lesion_each["weight_sum"] * n)
            )
        return organs

    def _optimizer_penalties(
        self, cohort: pd.DataFrame, weights_map: dict[str, float]
    ) -> tuple[float, float]:
        from spectro_nn.application.optimizer import Optimizer

        config = SimpleNamespace(
            optimization=SimpleNamespace(
                objective_weights=SimpleNamespace(**weights_map)
            )
        )
        eval_result = SimpleNamespace(
            organ_metrics_mean=self._aggregates(cohort),
            output_metrics_mean={},
        )
        return Optimizer._compute_penalties(None, eval_result, config)

    def test_the_two_implementations_agree(self, cohort: pd.DataFrame) -> None:
        weights_map = objective.resolve_weights(
            objective.weight_presets()["archived/search_loss_v8"]
        )

        recovery, denoise = self._optimizer_penalties(cohort, weights_map)
        row = objective.ranking(cohort, weights_map).iloc[0]

        assert row["recovery"] == pytest.approx(recovery)
        assert row["denoise"] == pytest.approx(denoise)
        assert row["objective"] == pytest.approx(recovery + denoise)

    def test_they_agree_on_the_per_lesion_term_too(
        self, cohort_with_lesions: pd.DataFrame
    ) -> None:
        weights_map = objective.resolve_weights(
            objective.weight_presets()["archived/search_loss_v8b"]
        )
        assert weights_map["lesion_each_rc"] > 0

        recovery, _ = self._optimizer_penalties(cohort_with_lesions, weights_map)
        row = objective.ranking(cohort_with_lesions, weights_map).iloc[0]

        assert row["recovery"] == pytest.approx(recovery)

    def test_the_global_nmae_term_is_charged_by_both(
        self, cohort: pd.DataFrame
    ) -> None:
        """It used to be charged by neither, whatever weight a config set.

        The optimizer read global NMAE as ``output_metrics_mean["nmae"]``, a
        key Evaluator._enabled_metric_names cannot produce -- it yields only
        ssim / ssim_body / vaa and the SMI set -- so the lookup was NaN,
        _nonneg mapped it to 0.0, and the ``global_nmae: 0.01`` in nine
        shipped search configs bought nothing. The app's TERMS table already
        pointed at organ "global", metric "nmae", which is what the evaluator
        now emits beside rc_global. This pins both to the same place, and
        that the term has a real effect.
        """
        with_global = pd.concat(
            [
                cohort,
                pd.DataFrame(
                    [
                        _row("runA", patient, "global", "nmae", 0.44)
                        for patient in _KIDNEY_RC
                    ]
                ),
            ],
            ignore_index=True,
        )
        # Everything else off, so the assertion is about this term alone.
        weights_map = dict.fromkeys(objective.default_weights(), 0.0)
        weights_map["global_nmae"] = 1.0
        weights_map[objective.DEGENERATE_KEY] = 1.0

        recovery, denoise = self._optimizer_penalties(with_global, weights_map)
        row = objective.ranking(with_global, weights_map).iloc[0]

        assert denoise == pytest.approx(0.44)
        assert row["denoise"] == pytest.approx(denoise)
        assert recovery == pytest.approx(0.0)

    def test_a_degenerate_prediction_is_charged_like_the_optimizer_does(
        self, cohort: pd.DataFrame
    ) -> None:
        """A NaN kidney RC where the input scored costs the penalty, both here
        and in the study, so the ranking cannot reward a run that breaks."""
        broken = cohort.copy()
        mask = (
            (broken["patient_id"] == "pat002")
            & (broken["organ"] == "kidney")
            & (broken["metric"] == "rc_lesionmap")
            & (broken["source"] == "output")
        )
        broken.loc[mask, "value"] = math.nan
        weights_map = objective.resolve_weights({"kidney_rc": 1.0})
        weights_map[objective.DEGENERATE_KEY] = 0.75

        recovery, denoise = self._optimizer_penalties(broken, weights_map)
        row = objective.ranking(broken, weights_map).iloc[0]
        terms = objective.term_frame(broken, weights_map, sources=("output",))
        kidney = terms[terms["term"] == "kidney_rc"].iloc[0]

        assert kidney["degenerate"] == 1
        # pat001 scored |1 - 0.8| = 0.2, pat002 is charged 0.75: mean 0.475.
        assert kidney["penalty"] == pytest.approx((0.2 + 0.75) / 2)
        assert row["recovery"] == pytest.approx(recovery)
        assert row["denoise"] == pytest.approx(denoise)
        assert (
            objective.ranking(cohort, weights_map).iloc[0]["objective"]
            < (row["objective"])
        )

    def test_a_nan_with_a_nan_input_is_absent_not_degenerate(
        self, cohort: pd.DataFrame
    ) -> None:
        """No VOI in that patient at all: nothing to charge."""
        absent = cohort.copy()
        mask = (
            (absent["patient_id"] == "pat002")
            & (absent["organ"] == "kidney")
            & (absent["metric"] == "rc_lesionmap")
        )
        absent.loc[mask, "value"] = math.nan
        weights_map = objective.resolve_weights({"kidney_rc": 1.0})

        terms = objective.term_frame(absent, weights_map, sources=("output",))
        kidney = terms[terms["term"] == "kidney_rc"].iloc[0]

        assert kidney["degenerate"] == 0
        assert kidney["penalty"] == pytest.approx(0.2)

    def test_every_optimizer_weight_has_a_term_here(self) -> None:
        """A term added to the objective must be added to this table too."""
        from spectro_nn.config.experiment import ObjectiveWeightsConfig

        schema_terms = (
            set(ObjectiveWeightsConfig.model_fields) - objective.PARAMETER_KEYS
        )

        assert schema_terms == set(objective.TERM_BY_KEY) | {objective.DEGENERATE_KEY}
        assert set(objective.default_weights()) == schema_terms
