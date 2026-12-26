"""One objective for pruning, checkpoint selection and the final score.

The pruner used to rank on a sub-sum of the objective while the final score
added terms no checkpoint had ever been selected on. These tests pin the
properties that make the shared definition trustworthy: absent is not perfect,
degenerate is charged, kidney overshoot is not a false hotspot, and every
lesion counts — small ones more.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectro_nn.core.metrics.objective import (
    DENOISE_TERMS,
    ERROR_TERMS,
    LESION_EACH_TERM,
    OBJECTIVE_TERMS,
    RATIO_TERMS,
    RECOVERY_TERMS,
    LesionRecord,
    PatientObjectiveTerms,
    aggregate_objective_terms,
    compute_objective_terms,
    fold_degenerate_cases,
    lesion_each_case_sums,
    lesion_weight,
    objective_penalties,
    objective_terms_from_organ_means,
    weights_mapping,
)

NAN = float("nan")
_VOXEL_ML = 0.064  # 4 mm grid


def _volumes() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Target, body mask and a lesion map with two kidneys and two lesions.

    Lesion 3 spans 32 voxels (2.05 ml), lesion 4 exactly 8 (0.51 ml) — the
    default ``min_lesion_voxels`` — so the size floor is exercised.
    """
    torch.manual_seed(0)
    target = torch.rand(1, 1, 16, 16, 16) + 0.5
    body = torch.ones(1, 16, 16, 16)
    lesion_map = torch.zeros(1, 16, 16, 16, dtype=torch.long)
    lesion_map[:, :3] = 1
    lesion_map[:, 3:6] = 2
    lesion_map[:, 8:10, :4, :4] = 3
    lesion_map[:, 12:14, :2, :2] = 4
    return target, body, lesion_map


def _case(
    values: dict[str, float] | None = None,
    degenerate: frozenset[str] = frozenset(),
    lesions: tuple[LesionRecord, ...] = (),
    excluded: int = 0,
) -> PatientObjectiveTerms:
    return PatientObjectiveTerms(
        values=dict(values or {}),
        degenerate=degenerate,
        lesions=lesions,
        n_lesions_excluded=excluded,
    )


class TestVocabulary:
    def test_every_term_belongs_to_exactly_one_group(self) -> None:
        assert set(RECOVERY_TERMS).isdisjoint(DENOISE_TERMS)
        assert set(OBJECTIVE_TERMS) == set(RECOVERY_TERMS) | set(DENOISE_TERMS)
        assert set(RATIO_TERMS) | set(ERROR_TERMS) | {LESION_EACH_TERM} == set(
            OBJECTIVE_TERMS
        )

    def test_term_names_are_the_config_weight_fields(self) -> None:
        """The weighted sum is a dict product, so the names must match."""
        from spectro_nn.config.experiment import ObjectiveWeightsConfig

        fields = set(ObjectiveWeightsConfig.model_fields)
        assert set(OBJECTIVE_TERMS) <= fields


class TestPerCaseTerms:
    def test_perfect_prediction_scores_one_and_zero(self) -> None:
        target, body, lesion_map = _volumes()
        (case,) = compute_objective_terms(target.clone(), target, body, lesion_map)

        for term in RATIO_TERMS:
            assert case.values[term] == pytest.approx(1.0, abs=1e-5), term
        for term in ERROR_TERMS:
            assert case.values[term] == pytest.approx(0.0, abs=1e-6), term
        assert not case.degenerate
        assert [round(r.rc, 5) for r in case.lesions] == [1.0, 1.0]

    def test_undershoot_drops_every_rc_proportionally(self) -> None:
        """The case an L1 ruler rewards and the objective punishes."""
        target, body, lesion_map = _volumes()
        (case,) = compute_objective_terms(target * 0.6, target, body, lesion_map)

        for region in ("kidney", "lesion", "body"):
            for suffix in ("", "_hotcore", "_voxel"):
                assert case.values[f"{region}_rc{suffix}"] == pytest.approx(
                    0.6, abs=1e-3
                )
        assert all(r.rc == pytest.approx(0.6, abs=1e-4) for r in case.lesions)

    def test_kidney_overshoot_is_recovery_error_not_a_false_hotspot(self) -> None:
        """The false-positive mask excludes the kidneys.

        Otherwise every recovered kidney peak is charged twice, once as
        recovery error and once as invented uptake — and the two terms pull
        the model in opposite directions.
        """
        target, body, lesion_map = _volumes()
        pred = target.clone()
        pred[:, :, :6] *= 2.0  # both kidneys

        (case,) = compute_objective_terms(pred, target, body, lesion_map)

        assert case.values["kidney_rc"] == pytest.approx(2.0, abs=1e-4)
        assert case.values["false_positive"] == pytest.approx(0.0, abs=1e-6)

    def test_overshoot_in_plain_tissue_is_a_false_hotspot(self) -> None:
        target, body, lesion_map = _volumes()
        pred = target.clone()
        pred[:, :, 14:16] += 1.0  # label-0 tissue only

        (case,) = compute_objective_terms(pred, target, body, lesion_map)

        assert case.values["false_positive"] > 0.0
        assert case.values["kidney_rc"] == pytest.approx(1.0, abs=1e-5)
        assert case.values["lesion_rc"] == pytest.approx(1.0, abs=1e-5)

    def test_spill_out_around_a_lesion_raises_the_ring_rc(self) -> None:
        """The ring is the tissue within three 6-connected steps of a lesion."""
        from spectro_nn.core.filters import peri_lesion_ring

        target, body, lesion_map = _volumes()
        ring = peri_lesion_ring(lesion_map.unsqueeze(1).float(), body.unsqueeze(1))
        pred = target.clone()
        pred[ring] *= 1.8

        (case,) = compute_objective_terms(pred, target, body, lesion_map)

        assert case.values["ring_rc"] == pytest.approx(1.8, abs=1e-4)
        assert case.values["lesion_rc"] == pytest.approx(1.0, abs=1e-5)
        assert case.values["kidney_rc"] == pytest.approx(1.0, abs=1e-5)

    def test_ring_rc_is_absent_without_lesions(self) -> None:
        target, body, lesion_map = _volumes()
        kidneys_only = torch.where(lesion_map >= 3, 0, lesion_map)

        (case,) = compute_objective_terms(target * 1.5, target, body, kidneys_only)

        assert math.isnan(case.values["ring_rc"])
        assert "ring_rc" not in case.degenerate

    def test_without_a_lesion_map_organ_terms_are_absent_not_perfect(self) -> None:
        target, body, _ = _volumes()
        (case,) = compute_objective_terms(target * 0.6, target, body, None)

        assert case.values["body_rc"] == pytest.approx(0.6, abs=1e-4)
        for term in ("kidney_rc", "lesion_rc", "false_positive", "kidney_crc"):
            assert term not in case.values
        assert not case.degenerate
        assert case.lesions == ()

    def test_absent_lesion_region_is_absent_not_degenerate(self) -> None:
        target, body, lesion_map = _volumes()
        kidney_only = lesion_map.clone()
        kidney_only[kidney_only >= 3] = 0

        (case,) = compute_objective_terms(target * 0.6, target, body, kidney_only)

        assert math.isnan(case.values["lesion_rc"])
        assert "lesion_rc" not in case.degenerate
        assert "kidney_rc" in case.values and not math.isnan(case.values["kidney_rc"])

    def test_lesions_below_the_voxel_floor_are_excluded(self) -> None:
        target, body, lesion_map = _volumes()
        (case,) = compute_objective_terms(
            target, target, body, lesion_map, min_lesion_voxels=9
        )

        assert len(case.lesions) == 1
        assert case.lesions[0].volume_ml == pytest.approx(32 * _VOXEL_ML)
        assert case.n_lesions_excluded == 1

    def test_lesion_volume_uses_the_voxel_volume(self) -> None:
        target, body, lesion_map = _volumes()
        (case,) = compute_objective_terms(
            target, target, body, lesion_map, voxel_volume_ml=0.5
        )
        assert sorted(r.volume_ml for r in case.lesions) == [4.0, 16.0]

    def test_a_nan_prediction_is_degenerate_where_the_region_exists(self) -> None:
        """A broken output must never read as a missing VOI."""
        target, body, lesion_map = _volumes()
        pred = target.clone()
        pred[:, :, 8:10] = NAN  # covers lesion 3 and a slab of body tissue

        (case,) = compute_objective_terms(pred, target, body, lesion_map)

        assert "lesion_rc" in case.degenerate
        assert "body_nmae" in case.degenerate
        assert "kidney_rc" not in case.degenerate
        assert case.values["kidney_rc"] == pytest.approx(1.0, abs=1e-5)
        broken = [r for r in case.lesions if math.isnan(r.rc)]
        assert len(broken) == 1 and broken[0].volume_ml == pytest.approx(32 * _VOXEL_ML)

    def test_batches_score_each_case_separately(self) -> None:
        target, body, lesion_map = _volumes()
        pred = torch.cat([target * 0.5, target], dim=0)

        cases = compute_objective_terms(
            pred,
            torch.cat([target, target]),
            torch.cat([body, body]),
            torch.cat([lesion_map, lesion_map]),
        )

        assert [round(c.values["body_rc"], 3) for c in cases] == [0.5, 1.0]

    def test_masks_accept_channel_first_layout(self) -> None:
        target, body, lesion_map = _volumes()
        flat = compute_objective_terms(target * 0.6, target, body, lesion_map)
        channel = compute_objective_terms(
            target * 0.6, target, body.unsqueeze(1), lesion_map.unsqueeze(1)
        )
        assert flat[0].values == channel[0].values


class TestAggregation:
    def test_ratio_terms_deviate_per_case_before_averaging(self) -> None:
        """RC 0.8 and 1.2 average to exactly 1.0; the penalty must not be 0."""
        terms = aggregate_objective_terms(
            [_case({"kidney_rc": 0.8}), _case({"kidney_rc": 1.2})]
        )
        assert terms["kidney_rc"] == pytest.approx(0.2)
        assert terms["kidney_rc_mean"] == pytest.approx(1.0)
        assert terms["kidney_rc_n_valid"] == 2

    def test_error_terms_are_averaged_as_they_are(self) -> None:
        terms = aggregate_objective_terms(
            [_case({"body_nmae": 0.1}), _case({"body_nmae": 0.3})]
        )
        assert terms["body_nmae"] == pytest.approx(0.2)

    def test_a_region_absent_from_every_case_has_no_penalty_entry(self) -> None:
        terms = aggregate_objective_terms([_case({"lesion_rc": NAN, "kidney_rc": 0.9})])
        assert "lesion_rc" not in terms
        assert terms["lesion_rc_n_absent"] == 1
        assert terms["kidney_rc"] == pytest.approx(0.1)

    def test_degenerate_cases_are_charged_at_the_penalty(self) -> None:
        cases = [
            _case({"kidney_rc": 0.9}),
            _case({"kidney_rc": NAN}, degenerate=frozenset({"kidney_rc"})),
        ]
        terms = aggregate_objective_terms(cases, degenerate_case_penalty=1.0)
        assert terms["kidney_rc"] == pytest.approx((0.1 + 1.0) / 2)
        assert terms["kidney_rc_n_degenerate"] == 1

    def test_small_lesions_weigh_more(self) -> None:
        """Exponent 1/3: a 1 ml lesion counts twice an 8 ml one."""
        cases = [
            _case(lesions=(LesionRecord(1.0, 0.6),)),  # deviation 0.4
            _case(lesions=(LesionRecord(8.0, 0.9),)),  # deviation 0.1
        ]
        third = aggregate_objective_terms(cases, size_weight_exponent=1 / 3)
        equal = aggregate_objective_terms(cases, size_weight_exponent=0.0)
        inverse = aggregate_objective_terms(cases, size_weight_exponent=1.0)

        assert third[LESION_EACH_TERM] == pytest.approx((0.4 + 0.5 * 0.1) / 1.5)
        assert equal[LESION_EACH_TERM] == pytest.approx(0.25)
        assert inverse[LESION_EACH_TERM] == pytest.approx((0.4 + 0.1 / 8) / 1.125)

    def test_the_volume_floor_caps_the_weight_of_tiny_lesions(self) -> None:
        assert lesion_weight(0.2, 1.0, 1.0) == pytest.approx(1.0)
        assert lesion_weight(4.0, 1.0, 1.0) == pytest.approx(0.25)

    def test_every_lesion_of_every_case_is_pooled(self) -> None:
        """A case with three lesions contributes three entries, not one."""
        cases = [
            _case(lesions=(LesionRecord(1.0, 0.5),) * 3),
            _case(lesions=(LesionRecord(1.0, 1.0),)),
        ]
        terms = aggregate_objective_terms(cases, size_weight_exponent=0.0)
        assert terms["lesion_each_n"] == 4
        assert terms[LESION_EACH_TERM] == pytest.approx(0.375)

    def test_degenerate_lesions_are_charged_not_dropped(self) -> None:
        cases = [_case(lesions=(LesionRecord(1.0, 1.0), LesionRecord(1.0, NAN)))]
        terms = aggregate_objective_terms(cases, degenerate_case_penalty=1.0)
        assert terms[LESION_EACH_TERM] == pytest.approx(0.5)
        assert terms["lesion_each_n_degenerate"] == 1
        assert terms["lesion_each_rc_mean"] == pytest.approx(1.0)

    def test_size_classes_are_reported_unweighted(self) -> None:
        cases = [
            _case(
                lesions=(
                    LesionRecord(0.5, 0.5),
                    LesionRecord(3.0, 0.8),
                    LesionRecord(7.0, 0.9),
                    LesionRecord(20.0, 1.1),
                ),
                excluded=2,
            )
        ]
        terms = aggregate_objective_terms(cases)
        assert terms["lesion_each_rc_lt1ml"] == pytest.approx(0.5)
        assert terms["lesion_each_rc_1to5ml"] == pytest.approx(0.2)
        assert terms["lesion_each_rc_5to10ml"] == pytest.approx(0.1)
        assert terms["lesion_each_rc_ge10ml"] == pytest.approx(0.1)
        assert terms["lesion_each_rc_mean_ge10ml"] == pytest.approx(1.1)
        assert terms["lesion_each_n_1to5ml"] == 1
        assert terms["lesion_each_n_excluded"] == 2

    def test_no_lesions_anywhere_leaves_the_term_out(self) -> None:
        terms = aggregate_objective_terms([_case({"kidney_rc": 1.0})])
        assert LESION_EACH_TERM not in terms
        assert terms["lesion_each_n"] == 0

    def test_per_case_sums_reproduce_the_cohort_ratio(self) -> None:
        """What the catalog stores per patient must re-score to the same value."""
        cases = [
            _case(lesions=(LesionRecord(1.0, 0.6), LesionRecord(4.0, NAN))),
            _case(lesions=(LesionRecord(9.0, 0.95),)),
        ]
        params = {
            "size_weight_exponent": 1 / 3,
            "min_volume_ml": 1.0,
            "degenerate_case_penalty": 0.7,
        }
        sums = [lesion_each_case_sums(c, **params) for c in cases]
        ratio = sum(s["rc_absdev_wsum"] for s in sums) / sum(
            s["weight_sum"] for s in sums
        )
        assert ratio == pytest.approx(
            aggregate_objective_terms(cases, **params)[LESION_EACH_TERM]
        )
        assert sums[0]["n_degenerate"] == 1


class TestPenalties:
    def test_groups_sum_their_weighted_terms(self) -> None:
        terms = {"kidney_rc": 0.2, "lesion_each_rc": 0.3, "body_nmae": 0.1}
        weights = {"kidney_rc": 1.0, "lesion_each_rc": 1.5, "body_nmae": 2.0}
        recovery, denoise = objective_penalties(terms, weights)
        assert recovery == pytest.approx(0.2 + 0.45)
        assert denoise == pytest.approx(0.2)

    def test_a_missing_term_contributes_nothing(self) -> None:
        recovery, denoise = objective_penalties({}, {"kidney_rc": 5.0})
        assert (recovery, denoise) == (0.0, 0.0)

    def test_weights_mapping_reads_configs_namespaces_and_mocks(self) -> None:
        from spectro_nn.config.experiment import ObjectiveWeightsConfig

        config = weights_mapping(ObjectiveWeightsConfig(kidney_rc=2.0))
        assert config["kidney_rc"] == 2.0
        assert config["lesion_size_weight_exponent"] == pytest.approx(1 / 3)
        assert config["lesion_min_voxels"] == 8

        assert weights_mapping(SimpleNamespace(kidney_rc=3.0))["kidney_rc"] == 3.0
        assert weights_mapping({"kidney_rc": 4.0})["kidney_rc"] == 4.0
        # An attribute that is not a number (a bare mock) is a zero weight.
        assert weights_mapping(MagicMock())["kidney_rc"] == 0.0


class TestLegacyAdapter:
    """Results from before ``objective_terms`` still score, identically."""

    def test_prefers_the_per_patient_deviation(self) -> None:
        terms = objective_terms_from_organ_means(
            {"kidney": {"rc_lesionmap": 1.0, "rc_lesionmap_absdev": 0.5}}
        )
        assert terms["kidney_rc"] == pytest.approx(0.5)

    def test_falls_back_to_the_cohort_mean_deviation(self) -> None:
        terms = objective_terms_from_organ_means({"kidney": {"rc_lesionmap": 0.8}})
        assert terms["kidney_rc"] == pytest.approx(0.2)

    def test_false_positive_reads_the_organ_free_overshoot_when_present(self) -> None:
        both = objective_terms_from_organ_means(
            {"other": {"overshoot": 0.1}, "lesion": {"false_hotspot": 0.4}}
        )
        old_only = objective_terms_from_organ_means({"lesion": {"false_hotspot": 0.4}})
        assert both["false_positive"] == pytest.approx(0.1)
        assert old_only["false_positive"] == pytest.approx(0.4)

    def test_folds_degenerate_cases(self) -> None:
        terms = objective_terms_from_organ_means(
            {
                "lesion": {
                    "rc_lesionmap_absdev": 0.05,
                    "rc_lesionmap_n_valid": 2.0,
                    "rc_lesionmap_n_degenerate": 2.0,
                }
            },
            degenerate_case_penalty=1.0,
        )
        assert terms["lesion_rc"] == pytest.approx((0.05 * 2 + 2.0) / 4)

    def test_reads_global_nmae_and_the_per_lesion_block(self) -> None:
        terms = objective_terms_from_organ_means(
            {"lesion_each": {"rc_absdev": 0.3}, "global": {"nmae": 0.2}}
        )
        assert terms["global_nmae"] == pytest.approx(0.2)
        assert terms[LESION_EACH_TERM] == pytest.approx(0.3)

    def test_nan_and_missing_mean_absent(self) -> None:
        terms = objective_terms_from_organ_means({"kidney": {"rc_lesionmap": NAN}})
        assert "kidney_rc" not in terms
        assert objective_terms_from_organ_means(None) == {}

    def test_fold_degenerate_cases_arithmetic(self) -> None:
        organ = {"rc_n_valid": 3.0, "rc_n_degenerate": 1.0}
        assert fold_degenerate_cases(0.1, organ, "rc", 1.0) == pytest.approx(
            (3 * 0.1 + 1.0) / 4
        )
        assert fold_degenerate_cases(0.1, {}, "rc", 1.0) == pytest.approx(0.1)
