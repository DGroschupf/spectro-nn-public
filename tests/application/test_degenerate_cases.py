"""NaN never reads as "no penalty".

The evaluator reports, per organ metric, how many cases scored, how many had
no VOI at all (the input scored NaN too) and how many are *degenerate* — the
input scored but the prediction did not. The objective folds the degenerate
cases back in at ``degenerate_case_penalty`` each.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from spectro_nn.application.evaluator_aggregation import _aggregate_metric_series
from spectro_nn.application.optimizer import Optimizer
from spectro_nn.core.metrics.objective import fold_degenerate_cases

NAN = float("nan")


class TestAggregateMetricSeriesCounts:
    def test_counts_valid_absent_and_degenerate(self) -> None:
        means, _ = _aggregate_metric_series(
            "rc_lesionmap",
            [1.0, NAN, NAN, 0.5],
            input_values=[0.4, NAN, 0.3, 0.6],
        )
        assert means["rc_lesionmap_n_valid"] == 2
        assert means["rc_lesionmap_n_absent"] == 1  # input NaN too: no VOI
        assert means["rc_lesionmap_n_degenerate"] == 1  # input scored, output not
        assert means["rc_lesionmap"] == pytest.approx(0.75)
        assert means["rc_lesionmap_absdev"] == pytest.approx(0.25)

    def test_without_input_every_nan_is_absent(self) -> None:
        means, _ = _aggregate_metric_series("nmae", [0.1, NAN])
        assert means["nmae_n_valid"] == 1
        assert means["nmae_n_absent"] == 1
        assert means["nmae_n_degenerate"] == 0

    def test_all_nan_series_reports_nan_mean_but_counts(self) -> None:
        means, _ = _aggregate_metric_series("rc", [NAN, NAN], input_values=[1.0, 1.0])
        assert math.isnan(means["rc"])
        assert means["rc_n_degenerate"] == 2
        assert means["rc_n_valid"] == 0


class TestDegenerateCasePenalty:
    def test_degenerate_cases_raise_the_term(self) -> None:
        organ = {"rc_n_valid": 3.0, "rc_n_degenerate": 1.0}
        # Three good cases at deviation 0.1, one broken case at the penalty 1.0.
        assert fold_degenerate_cases(0.1, organ, "rc", 1.0) == pytest.approx(
            (3 * 0.1 + 1.0) / 4
        )

    def test_no_degenerate_cases_leave_the_term_alone(self) -> None:
        organ = {"rc_n_valid": 4.0, "rc_n_degenerate": 0.0}
        assert fold_degenerate_cases(0.1, organ, "rc", 1.0) == pytest.approx(0.1)

    def test_legacy_results_without_counts_are_unchanged(self) -> None:
        assert fold_degenerate_cases(0.1, {}, "rc", 1.0) == pytest.approx(0.1)

    def test_objective_is_worse_for_a_trial_that_breaks_on_a_patient(self) -> None:
        """A NaN on one patient must not beat a finite, mediocre number."""
        optimizer = Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )
        config = MagicMock()
        weights = config.optimization.objective_weights
        for name in (
            "kidney_rc_hotcore",
            "lesion_rc_hotcore",
            "kidney_rc_voxel",
            "lesion_rc_voxel",
            "body_rc",
            "body_rc_voxel",
            "kidney_cnr_match",
            "lesion_cnr_match",
            "kidney_crc",
            "lesion_crc",
            "global_nmae",
            "background",
            "false_positive",
        ):
            setattr(weights, name, 0.0)
        weights.kidney_rc = 1.0
        weights.lesion_rc = 1.0
        weights.body_nmae = 1.0
        weights.degenerate_case_penalty = 1.0

        def result(lesion: dict[str, float]) -> MagicMock:
            r = MagicMock()
            r.organ_metrics_mean = {
                "kidney": {"rc_lesionmap_absdev": 0.1, "rc_lesionmap_n_valid": 4.0},
                "lesion": lesion,
                "body": {"nmae": 0.2, "nmae_n_valid": 4.0},
            }
            r.output_metrics_mean = {"nmae": 0.2}
            return r

        honest = result({"rc_lesionmap_absdev": 0.4, "rc_lesionmap_n_valid": 4.0})
        broken = result(
            {
                "rc_lesionmap_absdev": 0.05,
                "rc_lesionmap_n_valid": 2.0,
                "rc_lesionmap_n_degenerate": 2.0,
            }
        )
        honest_total = sum(optimizer._compute_penalties(honest, config))
        broken_total = sum(optimizer._compute_penalties(broken, config))
        assert broken_total > honest_total
