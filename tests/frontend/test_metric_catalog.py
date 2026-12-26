"""The metric table, and the two directions the old token heuristic got wrong."""

from __future__ import annotations

import pytest

from spectro_ui.services import metric_catalog as mc
from spectro_ui.services import metric_service


class TestDirection:
    """``cnr_match`` and ``*_absdev`` were both classified backwards."""

    def test_cnr_match_is_a_deviation_with_ideal_zero(self) -> None:
        """It is ``|predicted CNR - true CNR|``, not a ratio.

        evaluator.py:618 stores an absolute difference, and both the optimizer
        and objective_service charge it raw (lower is better). This spec used
        to declare CLOSE_TO_1/ideal=1.0, which badged a perfect model — stored
        value 0.0 — as "poor" and inverted every gain arrow that reads it.
        """
        spec = mc.resolve("cnr_match")

        assert spec.direction == mc.LOWER
        assert spec.ideal == 0.0

    def test_plain_cnr_is_still_higher_is_better(self) -> None:
        assert mc.resolve("cnr_seg").direction == mc.HIGHER

    def test_absdev_companion_targets_zero(self) -> None:
        """``rc_absdev`` is mean |1 − RC|; the old ``rc`` token said "close to 1"."""
        spec = mc.resolve("rc_absdev")

        assert spec.direction == mc.LOWER
        assert spec.ideal == 0.0
        assert spec.family == mc.CONSISTENCY

    def test_absdev_of_a_suffixed_metric_also_targets_zero(self) -> None:
        assert mc.resolve("rc_lesionmap_hotcore_absdev").ideal == 0.0

    @pytest.mark.parametrize(
        ("metric", "direction", "ideal"),
        [
            ("nmae", mc.LOWER, 0.0),
            ("leakage", mc.LOWER, 0.0),
            ("cov", mc.LOWER, 0.0),
            ("false_hotspot", mc.LOWER, 0.0),
            ("dice", mc.HIGHER, 1.0),
            ("ssim_body", mc.HIGHER, 1.0),
            ("vaa", mc.HIGHER, 100.0),
            ("rc_lesionmap", mc.CLOSE_TO_1, 1.0),
            ("contrast_recovery", mc.CLOSE_TO_1, 1.0),
            ("contrast", mc.NEUTRAL, None),
            ("volume_ml", mc.NEUTRAL, None),
        ],
    )
    def test_known_metrics(self, metric: str, direction: str, ideal: float) -> None:
        spec = mc.resolve(metric)

        assert (spec.direction, spec.ideal) == (direction, ideal)

    def test_metric_service_delegates_to_the_table(self) -> None:
        """The bug fix has to reach every caller, not just this module."""
        assert metric_service.metric_direction("kidney.cnr_match") == mc.LOWER
        assert metric_service.metric_direction("kidney.rc_lesionmap_absdev") == mc.LOWER


class TestNameResolution:
    def test_unlisted_modifier_inherits_from_its_stem(self) -> None:
        """``rc_lesionmap_smaller_5.0ml`` has no entry but is still a recovery."""
        spec = mc.resolve("rc_lesionmap_smaller_5.0ml")

        assert spec.family == mc.RECOVERY
        assert spec.ideal == 1.0

    @pytest.mark.parametrize(
        "name", ["body.nmae", "body_nmae", "kidney_left.nmae_map", "lesion_3.nmae_map"]
    )
    def test_region_prefixes_are_stripped(self, name: str) -> None:
        """Radar axes and the evaluate-preds schema both arrive region-qualified."""
        assert mc.resolve(name).direction == mc.LOWER

    def test_a_numbered_lesion_prefix_does_not_leave_the_index_behind(self) -> None:
        """``lesion_`` must not eat the prefix and hand ``3_volume_ml`` onward."""
        assert mc.resolve("lesion_3.volume_ml").key == "volume_ml"

    def test_unknown_metric_is_neutral_rather_than_a_guess(self) -> None:
        spec = mc.resolve("some_new_thing")

        assert spec.direction == mc.NEUTRAL
        assert spec.ideal is None


class TestGain:
    """Gain normalizes every metric onto one "positive means better" axis."""

    def test_lower_is_better_gains_when_the_value_drops(self) -> None:
        assert mc.resolve("nmae").gain(0.30, 0.10) == pytest.approx(0.20)

    def test_higher_is_better_gains_when_the_value_rises(self) -> None:
        assert mc.resolve("dice").gain(0.50, 0.80) == pytest.approx(0.30)

    def test_close_to_one_gains_by_moving_toward_one_from_either_side(self) -> None:
        rc = mc.resolve("rc")

        assert rc.gain(0.60, 0.90) == pytest.approx(0.30)
        assert rc.gain(1.40, 1.10) == pytest.approx(0.30)

    def test_overshooting_past_one_is_a_loss_even_though_the_value_rose(self) -> None:
        """The case a raw delta gets wrong: 0.95 → 1.30 is worse, not better."""
        assert mc.resolve("rc").gain(0.95, 1.30) < 0

    def test_a_metric_without_a_target_and_without_a_direction_has_no_gain(
        self,
    ) -> None:
        assert mc.resolve("contrast").gain(2.0, 3.0) != mc.resolve("contrast").gain(
            2.0, 3.0
        )  # NaN

    def test_cnr_has_no_ideal_but_still_gains_by_direction(self) -> None:
        assert mc.resolve("cnr_seg").gain(3.0, 5.0) == pytest.approx(2.0)


class TestRegions:
    def test_regions_sort_anatomically_not_alphabetically(self) -> None:
        ordered = mc.sort_organs(["background", "lesion", "body", "kidney", "global"])

        assert ordered == ["global", "body", "kidney", "lesion", "background"]

    def test_pooled_lesion_is_not_a_lesion_instance(self) -> None:
        assert not mc.is_lesion_instance("lesion")
        assert mc.is_lesion_instance("lesion_2")

    def test_qualified_label_drops_the_redundant_global_prefix(self) -> None:
        assert mc.qualified_label("global", "ssim_body") == "SSIM (body)"
        assert mc.qualified_label("kidney", "dice") == "Kidneys · Dice"

    def test_headline_defaults_keep_headline_order_not_input_order(self) -> None:
        available = {("body", "nmae"), ("kidney", "rc_lesionmap"), ("bone", "rc_seg")}

        assert mc.headline_defaults(available) == [
            ("kidney", "rc_lesionmap"),
            ("body", "nmae"),
            ("bone", "rc_seg"),
        ]

    def test_headline_defaults_skip_what_a_source_does_not_carry(self) -> None:
        assert mc.headline_defaults({("body", "nmae")}) == [("body", "nmae")]


class TestFormatting:
    def test_percent_metrics_keep_their_unit(self) -> None:
        assert mc.resolve("vaa").format(82.37) == "82.4%"

    def test_missing_values_render_as_a_dash_not_nan(self) -> None:
        assert mc.resolve("dice").format(float("nan")) == "—"


class TestScoring:
    """``score`` puts metrics that want to go up, go down and land on 1.0 onto
    one 0–1 axis, so a scorecard or radar can mix them."""

    def test_a_value_on_target_scores_one(self) -> None:
        assert mc.resolve("rc_lesionmap").score(1.0) == pytest.approx(1.0)
        assert mc.resolve("body_nmae").score(0.0) == pytest.approx(1.0)

    def test_a_full_tolerance_away_scores_zero(self) -> None:
        spec = mc.resolve("rc_lesionmap")

        assert spec.score(1.0 + spec.tolerance_or_default) == pytest.approx(0.0)

    def test_the_bands_are_even_thirds_of_the_tolerance(self) -> None:
        """The badge has to be auditable: "far off" means past two thirds of
        the distance at which the metric stops being usable, nothing else."""
        spec = mc.resolve("rc_lesionmap")
        tolerance = spec.tolerance_or_default

        assert spec.status(1.0 + tolerance / 3 * 0.99) == mc.STATUS_GOOD
        assert spec.status(1.0 + tolerance / 3 * 1.01) == mc.STATUS_FAIR
        assert spec.status(1.0 + tolerance * 2 / 3 * 0.99) == mc.STATUS_FAIR
        assert spec.status(1.0 + tolerance * 2 / 3 * 1.01) == mc.STATUS_POOR

    def test_a_usable_recovery_coefficient_is_not_graded_far_off(self) -> None:
        """±10% recovery is the working band for dosimetry; grading it red
        makes every tile red and the badge worthless."""
        spec = mc.resolve("rc_lesionmap")

        assert spec.status(0.92) == mc.STATUS_GOOD
        assert spec.status(1.08) == mc.STATUS_GOOD
        assert spec.status(0.85) == mc.STATUS_FAIR

    def test_a_workable_lesion_dice_is_not_graded_far_off(self) -> None:
        """A small lesion thresholded at 40% of its own peak rarely clears
        0.8 even when the activity is right."""
        assert mc.resolve("dice").status(0.60) == mc.STATUS_FAIR

    def test_overshooting_the_ideal_is_penalised_like_undershooting(self) -> None:
        spec = mc.resolve("rc_lesionmap")

        assert spec.score(1.2) == pytest.approx(spec.score(0.8))

    def test_the_score_never_goes_negative(self) -> None:
        """Otherwise one hopeless axis would drag a radar inside out."""
        assert mc.resolve("body_nmae").score(10.0) == 0.0

    def test_a_metric_with_no_target_has_no_score(self) -> None:
        score = mc.resolve("contrast").score(3.2)

        assert score != score  # NaN

    def test_percent_metrics_are_scored_on_their_own_scale(self) -> None:
        """VAA runs 0–100, so the default ±0.3 band would score every run 0."""
        assert mc.resolve("vaa").score(80.0) > 0.0

    def test_dice_gets_a_wider_band_than_a_recovery_coefficient(self) -> None:
        """A 0.6 Dice on a small lesion is not the failure a 0.6 RC is."""
        assert mc.resolve("dice").score(0.6) > mc.resolve("rc_lesionmap").score(0.6)

    def test_modifier_metrics_inherit_the_stem_tolerance(self) -> None:
        assert (
            mc.resolve("dice_lesion_small").tolerance_or_default
            == mc.resolve("dice").tolerance_or_default
        )

    def test_absdev_companions_keep_the_stem_scale_around_zero(self) -> None:
        spec = mc.resolve("rc_lesionmap_absdev")

        assert spec.ideal == 0.0
        assert spec.score(0.0) == pytest.approx(1.0)


class TestStatus:
    def test_bands_run_good_fair_poor(self) -> None:
        spec = mc.resolve("rc_lesionmap")

        # ±0.3 tolerance: within 6% of target is on target, 12% off is a
        # deviation worth flagging, 40% off is not usable for dosimetry.
        assert spec.status(1.0) == mc.STATUS_GOOD
        assert spec.status(1.12) == mc.STATUS_FAIR
        assert spec.status(1.4) == mc.STATUS_POOR

    def test_a_targetless_metric_is_unknown_not_poor(self) -> None:
        assert mc.resolve("contrast").status(3.2) == mc.STATUS_UNKNOWN

    def test_a_missing_value_is_unknown(self) -> None:
        assert mc.resolve("dice").status(float("nan")) == mc.STATUS_UNKNOWN
