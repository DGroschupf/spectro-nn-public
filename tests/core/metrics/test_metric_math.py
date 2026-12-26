"""Exact-value tests for every metric in ``core.metrics.metrics``.

Each case builds a mini volume small enough that the expected value is derived
by hand in the comment above the assertion. A failure here means the *formula*
changed, not that some reference implementation drifted.

The sibling files cover behaviour rather than arithmetic:
``test_metrics.py`` holds the regression cases (Dice windowing, prune-metric
selection) and ``test_rc_peak_metrics.py`` the clipped-peak scenarios.
"""

import math
from collections.abc import Sequence
from types import SimpleNamespace

import pytest
import torch

from spectro_nn.application.trainer import Trainer
from spectro_nn.application.trainer_validation import _objective_validation_metrics
from spectro_nn.config.experiment import ObjectiveWeightsConfig
from spectro_nn.core.metrics.metrics import (
    compute_background_leakage,
    compute_ccc_region,
    compute_cnr_region,
    compute_contrast_ratio,
    compute_contrast_recovery,
    compute_false_hotspot,
    compute_gaussblurred_gradient,
    compute_hotcore_rc,
    compute_nmae_body,
    compute_pearson_region,
    compute_recovery_coefficient,
    compute_vaa,
    compute_voxelwise_rc,
    compute_wasserstein_region,
    count_rescale_factor,
    dilate_mask,
)
from spectro_nn.core.metrics.objective import compute_objective_terms


def _vol(values: Sequence[float]) -> torch.Tensor:
    """A (1, 1, 1, 1, N) mini volume holding ``values`` as its voxels."""
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, 1, -1)


class TestComputeVaa:
    """Percentage of relevant voxels whose relative error clears a tolerance."""

    def test_counts_voxels_within_relative_tolerance(self) -> None:
        # Arrange: target 0 is irrelevant; the others are 4 %, 25 % and 0 % off.
        target = _vol([0.0, 1.0, 2.0, 4.0])
        prediction = _vol([5.0, 1.04, 2.5, 4.0])

        # Act
        vaa = compute_vaa(prediction, target, relative_tolerance=0.05)

        # Assert: 3 relevant voxels, 2 within tolerance -> 200/3 %.
        assert vaa.item() == pytest.approx(200.0 / 3.0, abs=1e-4)

    def test_body_mask_restricts_the_relevant_set(self) -> None:
        # Arrange: same volumes, but the last (perfect) voxel is out of body.
        target = _vol([0.0, 1.0, 2.0, 4.0])
        prediction = _vol([5.0, 1.04, 2.5, 4.0])
        body_mask = _vol([1.0, 1.0, 1.0, 0.0])

        # Act
        vaa = compute_vaa(prediction, target, 0.05, body_mask=body_mask)

        # Assert: relevant = voxels 1 and 2, of which only voxel 1 is within
        # tolerance -> 50 %.
        assert vaa.item() == pytest.approx(50.0)

    def test_error_exactly_at_the_tolerance_is_excluded(self) -> None:
        """The bound is strict (<), so a voxel exactly at it does not count.

        The values are powers of two so the 50 % error is exact in float32 and
        the boundary is genuine rather than a rounding artefact; the 1e-8 in the
        denominator is below float32 resolution at this magnitude, so it does
        not nudge the ratio under the bound either.
        """
        # Arrange: an error of exactly 50 % against a 50 % tolerance.
        target = _vol([2.0])
        prediction = _vol([3.0])

        # Act / Assert
        assert compute_vaa(prediction, target, 0.5).item() == pytest.approx(0.0)

    def test_error_just_under_the_tolerance_counts(self) -> None:
        # Arrange: a 45 % error against a 50 % tolerance.
        target = _vol([2.0])
        prediction = _vol([2.9])

        # Act / Assert
        assert compute_vaa(prediction, target, 0.5).item() == pytest.approx(100.0)

    def test_all_zero_target_is_nan_not_a_perfect_score(self) -> None:
        # Arrange: no relevant voxel exists, so nothing was measured. Reporting
        # 100.0 here would enter a cohort mean as a flawless case.
        target = _vol([0.0, 0.0, 0.0])
        prediction = _vol([9.0, 9.0, 9.0])

        # Act / Assert
        assert math.isnan(compute_vaa(prediction, target, 0.05).item())


class TestComputeNmaeBody:
    """Mean absolute error in the body, normalized by mean body activity."""

    def test_ratio_of_means_over_body_voxels(self) -> None:
        # Arrange: body voxels are the first two; the third is ignored.
        prediction = _vol([1.0, 2.0, 10.0])
        target = _vol([2.0, 4.0, 0.0])
        body_mask = _vol([1.0, 1.0, 0.0])

        # Act
        nmae = compute_nmae_body(prediction, target, body_mask)

        # Assert: mean|err| = (1 + 2)/2 = 1.5; mean|target| = (2 + 4)/2 = 3.
        assert nmae.item() == pytest.approx(0.5, abs=1e-6)

    def test_normalizes_by_the_mean_target_not_per_voxel(self) -> None:
        """NMAE divides two means; it is not the mean of per-voxel ratios.

        The distinction matters: a per-voxel ratio lets one dim voxel with a
        large relative error dominate, while this form weights every voxel by
        its absolute error. The two disagree on this input (0.25 vs 0.5).
        """
        # Arrange
        prediction = _vol([2.0, 3.0])
        target = _vol([1.0, 3.0])
        body_mask = _vol([1.0, 1.0])

        # Act
        nmae = compute_nmae_body(prediction, target, body_mask)

        # Assert: mean|err| = (1 + 0)/2 = 0.5; mean|target| = (1 + 3)/2 = 2.
        # The mean of per-voxel ratios would be (1/1 + 0/3)/2 = 0.5.
        assert nmae.item() == pytest.approx(0.25, abs=1e-6)

    def test_perfect_prediction_is_zero(self) -> None:
        target = _vol([1.0, 5.0, 3.0])
        body_mask = _vol([1.0, 1.0, 1.0])

        assert compute_nmae_body(target, target, body_mask).item() == pytest.approx(
            0.0, abs=1e-8
        )

    def test_empty_body_mask_is_nan_not_a_perfect_score(self) -> None:
        # Arrange: nothing to average over. 0.0 is the BEST possible NMAE, so
        # returning it for an unmeasured VOI counted a patient with no
        # lesion-map kidney as a valid perfect case and dragged the cohort
        # mean down. nan matches compute_recovery_coefficient's convention and
        # drops the patient out of the aggregate instead.
        prediction = _vol([1.0, 2.0])
        target = _vol([9.0, 9.0])
        body_mask = _vol([0.0, 0.0])

        # Act / Assert
        assert math.isnan(compute_nmae_body(prediction, target, body_mask).item())


class TestUptakeAgreementMetrics:
    """Pearson, CCC and normalized Wasserstein over the masked voxels."""

    TARGET = (1.0, 2.0, 3.0, 50.0)
    MASK = (1.0, 1.0, 1.0, 0.0)

    def test_a_perfect_prediction_scores_ideal_on_all_three(self) -> None:
        # Arrange: the unmasked voxel is wrong and must not count.
        target, mask = _vol(self.TARGET), _vol(self.MASK)
        prediction = _vol([1.0, 2.0, 3.0, -7.0])

        # Act / Assert
        assert compute_pearson_region(prediction, target, mask).item() == (
            pytest.approx(1.0)
        )
        assert compute_ccc_region(prediction, target, mask).item() == pytest.approx(1.0)
        assert compute_wasserstein_region(
            prediction, target, mask
        ).item() == pytest.approx(0.0, abs=1e-7)

    def test_scaling_fools_pearson_but_not_ccc(self) -> None:
        # Arrange: prediction = 2 * target over the body.
        target, mask = _vol(self.TARGET), _vol(self.MASK)
        prediction = _vol([2.0, 4.0, 6.0, 0.0])

        # Act
        pearson = compute_pearson_region(prediction, target, mask).item()
        ccc = compute_ccc_region(prediction, target, mask).item()

        # Assert: population moments over {1,2,3} and {2,4,6}: var_t = 2/3,
        # var_p = 8/3, cov = 4/3, mean gap 2 ->
        # CCC = (8/3) / (8/3 + 2/3 + 4) = (8/3) / (22/3) = 4/11.
        assert pearson == pytest.approx(1.0)
        assert ccc == pytest.approx(4.0 / 11.0, abs=1e-6)

    def test_wasserstein_ignores_placement_and_reads_the_histogram(self) -> None:
        # Arrange: same values as the target in the wrong voxels -> W1 = 0,
        # even though every voxel is off.
        target, mask = _vol(self.TARGET), _vol(self.MASK)
        shuffled = _vol([3.0, 1.0, 2.0, 0.0])
        # All values +1: sorted gap 1 everywhere, mean |target| = 2 -> 0.5.
        shifted = _vol([2.0, 3.0, 4.0, 0.0])

        # Act / Assert
        assert compute_wasserstein_region(
            shuffled, target, mask
        ).item() == pytest.approx(0.0, abs=1e-7)
        assert compute_wasserstein_region(
            shifted, target, mask
        ).item() == pytest.approx(0.5)

    def test_undefined_cases_are_nan_not_a_score(self) -> None:
        # Arrange
        target = _vol(self.TARGET)
        empty = _vol([0.0, 0.0, 0.0, 0.0])
        flat = _vol([5.0, 5.0, 5.0, 5.0])

        # Act / Assert: empty mask -> all nan; a flat prediction has no
        # defined correlation.
        assert math.isnan(compute_pearson_region(target, target, empty).item())
        assert math.isnan(compute_ccc_region(target, target, empty).item())
        assert math.isnan(compute_wasserstein_region(target, target, empty).item())
        assert math.isnan(compute_pearson_region(flat, target, _vol(self.MASK)).item())


class TestComputeBackgroundLeakage:
    """Mean out-of-body prediction over mean in-body target activity."""

    def test_uses_absolute_values_on_both_sides(self) -> None:
        # Arrange: body is the first two voxels (target 2 and 4); outside the
        # body the prediction is -0.4 and 0.8.
        prediction = _vol([1.0, 1.0, -0.4, 0.8])
        target = _vol([2.0, 4.0, 0.0, 0.0])
        body_mask = _vol([1.0, 1.0, 0.0, 0.0])

        # Act
        leakage = compute_background_leakage(prediction, target, body_mask)

        # Assert: mean|pred outside| = (0.4 + 0.8)/2 = 0.6; mean|target in
        # body| = (2 + 4)/2 = 3 -> 0.2.
        assert leakage.item() == pytest.approx(0.2, abs=1e-6)

    def test_ignores_the_target_outside_the_body(self) -> None:
        """Only the prediction is read outside the body -- that region is noise."""
        # Arrange: two volumes differing only in their out-of-body target.
        prediction = _vol([1.0, 1.0, 0.5, 0.5])
        body_mask = _vol([1.0, 1.0, 0.0, 0.0])
        clean_target = _vol([2.0, 2.0, 0.0, 0.0])
        dirty_target = _vol([2.0, 2.0, 7.0, -7.0])

        # Act
        clean = compute_background_leakage(prediction, clean_target, body_mask)
        dirty = compute_background_leakage(prediction, dirty_target, body_mask)

        # Assert: 0.5 / 2.0 either way.
        assert clean.item() == pytest.approx(0.25, abs=1e-6)
        assert dirty.item() == pytest.approx(0.25, abs=1e-6)


class TestComputeFalseHotspot:
    """Positive overshoot outside true lesions, over the region's own activity."""

    def test_averages_only_positive_overshoot(self) -> None:
        # Arrange: mask covers the first three voxels; voxel 0 overshoots by 2,
        # voxel 1 undershoots by 2 (not penalised), voxel 2 matches.
        prediction = _vol([3.0, 0.0, 3.0, 100.0])
        target = _vol([1.0, 2.0, 3.0, 1.0])
        non_lesion_mask = _vol([1.0, 1.0, 1.0, 0.0])

        # Act
        result = compute_false_hotspot(prediction, target, non_lesion_mask)

        # Assert: mean overshoot = (2 + 0 + 0)/3; reference = (1 + 2 + 3)/3 = 2
        # -> (2/3) / 2 = 1/3.
        assert result.item() == pytest.approx(1.0 / 3.0, abs=1e-6)

    def test_undershooting_prediction_scores_zero(self) -> None:
        """The term is asymmetric: only false *hot* activity is penalised."""
        target = _vol([4.0, 6.0, 8.0])
        prediction = target * 0.5
        mask = _vol([1.0, 1.0, 1.0])

        assert compute_false_hotspot(prediction, target, mask).item() == pytest.approx(
            0.0
        )

    def test_empty_mask_is_zero(self) -> None:
        prediction = _vol([9.0, 9.0])
        target = _vol([0.0, 0.0])
        mask = _vol([0.0, 0.0])

        assert compute_false_hotspot(prediction, target, mask).item() == 0.0

    def test_zero_reference_activity_is_nan(self) -> None:
        # Arrange: no activity in the masked region -> no scale to normalize by.
        prediction = _vol([1.0, 1.0])
        target = _vol([0.0, 0.0])
        mask = _vol([1.0, 1.0])

        # Act / Assert: nan, not a division blow-up.
        assert math.isnan(compute_false_hotspot(prediction, target, mask).item())


class TestComputeCnrRegion:
    """Region/background mean separation in units of background noise."""

    def test_contrast_over_background_standard_deviation(self) -> None:
        # Arrange: background {1, 3, 5} -> mean 3, sample std 2.
        #          region     {10, 12, 14} -> mean 12.
        image = _vol([1.0, 3.0, 5.0, 10.0, 12.0, 14.0])
        background = _vol([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        region = _vol([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

        # Act
        cnr = compute_cnr_region(image, region, background)

        # Assert: |12 - 3| / 2 = 4.5.
        assert cnr.item() == pytest.approx(4.5, abs=1e-5)

    def test_uses_the_unbiased_sample_standard_deviation(self) -> None:
        """torch's default ``std()`` divides by n-1, which sets the scale."""
        # Arrange: background {0, 2} -> mean 1, sample std sqrt(2)
        # (the population std would be 1, giving a CNR of 4 instead).
        image = _vol([0.0, 2.0, 5.0])
        background = _vol([1.0, 1.0, 0.0])
        region = _vol([0.0, 0.0, 1.0])

        # Act
        cnr = compute_cnr_region(image, region, background)

        # Assert: |5 - 1| / sqrt(2).
        assert cnr.item() == pytest.approx(4.0 / math.sqrt(2.0), abs=1e-5)

    def test_is_unsigned(self) -> None:
        """A region colder than its background still reports a positive CNR."""
        # Arrange: region mean 3 sits below the background mean 12.
        image = _vol([10.0, 12.0, 14.0, 1.0, 3.0, 5.0])
        background = _vol([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        region = _vol([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

        # Act / Assert: |3 - 12| / 2 = 4.5, same magnitude as the hot case.
        assert compute_cnr_region(image, region, background).item() == pytest.approx(
            4.5, abs=1e-5
        )

    def test_accepts_boolean_masks(self) -> None:
        # Arrange
        image = _vol([1.0, 3.0, 5.0, 10.0, 12.0, 14.0])
        background = _vol([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        region = _vol([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

        # Act
        as_float = compute_cnr_region(image, region, background)
        as_bool = compute_cnr_region(image, region.bool(), background.bool())

        # Assert
        assert as_bool.item() == pytest.approx(as_float.item())

    def test_flat_background_is_nan(self) -> None:
        # Arrange: a noiseless background gives no scale to divide by.
        image = _vol([2.0, 2.0, 2.0, 9.0])
        background = _vol([1.0, 1.0, 1.0, 0.0])
        region = _vol([0.0, 0.0, 0.0, 1.0])

        # Act / Assert
        assert math.isnan(compute_cnr_region(image, region, background).item())

    @pytest.mark.parametrize("empty", ["region", "background"])
    def test_empty_mask_is_nan(self, empty: str) -> None:
        # Arrange
        image = _vol([1.0, 3.0, 5.0, 12.0])
        region = _vol([0.0, 0.0, 0.0, 1.0])
        background = _vol([1.0, 1.0, 1.0, 0.0])
        if empty == "region":
            region = torch.zeros_like(region)
        else:
            background = torch.zeros_like(background)

        # Act / Assert
        assert math.isnan(compute_cnr_region(image, region, background).item())


class TestComputeContrastRatio:
    """Noise-blind region/background activity ratio."""

    def test_ratio_of_region_and_background_means(self) -> None:
        # Arrange: region mean 9, background mean 3.
        image = _vol([2.0, 4.0, 6.0, 12.0])
        background = _vol([1.0, 1.0, 0.0, 0.0])
        region = _vol([0.0, 0.0, 1.0, 1.0])

        # Act / Assert: 9 / 3 = 3.
        assert compute_contrast_ratio(
            image, region, background
        ).item() == pytest.approx(3.0, abs=1e-6)

    def test_is_blind_to_background_noise(self) -> None:
        """Unlike CNR, spreading the background around its mean changes nothing."""
        # Arrange: two backgrounds with the same mean (3) but different spread.
        region = _vol([0.0, 0.0, 1.0])
        background = _vol([1.0, 1.0, 0.0])
        smooth = _vol([3.0, 3.0, 12.0])
        noisy = _vol([0.0, 6.0, 12.0])

        # Act
        smooth_ratio = compute_contrast_ratio(smooth, region, background)
        noisy_ratio = compute_contrast_ratio(noisy, region, background)

        # Assert: 12 / 3 = 4 either way.
        assert smooth_ratio.item() == pytest.approx(4.0, abs=1e-6)
        assert noisy_ratio.item() == pytest.approx(4.0, abs=1e-6)

    def test_near_zero_background_is_nan(self) -> None:
        # Arrange: background sums to zero, so the ratio is undefined.
        image = _vol([-2.0, 2.0, 12.0])
        background = _vol([1.0, 1.0, 0.0])
        region = _vol([0.0, 0.0, 1.0])

        # Act / Assert
        assert math.isnan(compute_contrast_ratio(image, region, background).item())

    def test_empty_region_is_nan(self) -> None:
        image = _vol([1.0, 2.0, 3.0])
        background = _vol([1.0, 1.0, 0.0])
        region = torch.zeros_like(background)

        assert math.isnan(compute_contrast_ratio(image, region, background).item())


class TestComputeContrastRecovery:
    """Predicted contrast divided by target contrast (CRC)."""

    def test_ratio_of_the_two_contrast_ratios(self) -> None:
        # Arrange: target contrast 12/3 = 4, predicted contrast 6/3 = 2.
        target = _vol([2.0, 4.0, 12.0])
        prediction = _vol([2.0, 4.0, 6.0])
        background = _vol([1.0, 1.0, 0.0])
        region = _vol([0.0, 0.0, 1.0])

        # Act
        crc = compute_contrast_recovery(prediction, target, region, background)

        # Assert: 2 / 4 = 0.5.
        assert crc.item() == pytest.approx(0.5, abs=1e-6)

    def test_nan_target_contrast_propagates(self) -> None:
        # Arrange: the target's background sums to zero -> no reference contrast.
        target = _vol([-2.0, 2.0, 12.0])
        prediction = _vol([1.0, 3.0, 12.0])
        background = _vol([1.0, 1.0, 0.0])
        region = _vol([0.0, 0.0, 1.0])

        # Act / Assert
        assert math.isnan(
            compute_contrast_recovery(prediction, target, region, background).item()
        )


class TestComputeRecoveryCoefficient:
    """Region-mean prediction over region-mean target."""

    def test_ratio_of_region_means(self) -> None:
        # Arrange: organ is the first two voxels; the third is ignored.
        prediction = _vol([1.0, 2.0, 99.0])
        target = _vol([2.0, 6.0, 0.0])
        organ_mask = _vol([1.0, 1.0, 0.0])

        # Act
        rc = compute_recovery_coefficient(prediction, target, organ_mask)

        # Assert: 1.5 / 4.0 = 0.375.
        assert rc.item() == pytest.approx(0.375, abs=1e-6)

    @pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
    def test_scales_linearly_with_a_uniform_rescale(self, scale: float) -> None:
        # Arrange
        target = _vol([1.0, 4.0, 7.0])
        organ_mask = _vol([1.0, 1.0, 1.0])

        # Act
        rc = compute_recovery_coefficient(target * scale, target, organ_mask)

        # Assert
        assert rc.item() == pytest.approx(scale, abs=1e-5)

    def test_empty_region_is_nan(self) -> None:
        prediction = _vol([1.0, 2.0])
        target = _vol([1.0, 2.0])
        organ_mask = _vol([0.0, 0.0])

        assert math.isnan(
            compute_recovery_coefficient(prediction, target, organ_mask).item()
        )

    def test_region_whose_target_sums_to_zero_is_nan(self) -> None:
        """The guard is on the *sum*, so signed values that cancel also trip it."""
        prediction = _vol([1.0, 1.0])
        target = _vol([5.0, -5.0])
        organ_mask = _vol([1.0, 1.0])

        assert math.isnan(
            compute_recovery_coefficient(prediction, target, organ_mask).item()
        )


class TestComputeVoxelwiseRc:
    """Mean per-voxel prediction/target ratio above an activity floor."""

    def test_averages_the_per_voxel_ratios(self) -> None:
        # Arrange: floor = 0.05 * max(10) = 0.5, and the test is strict (>),
        # so the 0.5 and 0.2 voxels drop out however wrong they are.
        target = _vol([10.0, 1.0, 0.5, 0.2])
        prediction = _vol([5.0, 3.0, 100.0, 100.0])
        organ_mask = _vol([1.0, 1.0, 1.0, 1.0])

        # Act
        rc = compute_voxelwise_rc(prediction, target, organ_mask)

        # Assert: ratios 5/10 = 0.5 and 3/1 = 3 -> mean 1.75.
        assert rc.item() == pytest.approx(1.75, abs=1e-4)

    def test_floor_is_relative_to_the_regions_own_peak(self) -> None:
        """Rescaling both volumes leaves the kept set -- and the value -- alone."""
        # Arrange
        target = _vol([10.0, 1.0, 0.5, 0.2])
        prediction = _vol([5.0, 3.0, 100.0, 100.0])
        organ_mask = _vol([1.0, 1.0, 1.0, 1.0])

        # Act
        plain = compute_voxelwise_rc(prediction, target, organ_mask)
        scaled = compute_voxelwise_rc(prediction * 1000, target * 1000, organ_mask)

        # Assert
        assert scaled.item() == pytest.approx(plain.item(), rel=1e-4)

    def test_no_voxel_above_the_floor_is_nan(self) -> None:
        # Arrange: a floor of 1.0 keeps only voxels above the peak -- none.
        target = _vol([10.0, 1.0])
        prediction = _vol([5.0, 3.0])
        organ_mask = _vol([1.0, 1.0])

        # Act / Assert
        assert math.isnan(
            compute_voxelwise_rc(
                prediction, target, organ_mask, floor_fraction=1.0
            ).item()
        )


class TestComputeHotcoreRc:
    """Region RC restricted to the hottest target voxels."""

    def test_scores_only_the_voxels_above_the_target_quantile(self) -> None:
        # Arrange: targets 1..4, median (linear interpolation) = 2.5, so the
        # hot core is {3, 4}. The prediction is wildly wrong outside it.
        target = _vol([1.0, 2.0, 3.0, 4.0])
        prediction = _vol([100.0, 100.0, 1.5, 2.0])
        organ_mask = _vol([1.0, 1.0, 1.0, 1.0])

        # Act
        rc = compute_hotcore_rc(prediction, target, organ_mask, hot_quantile=0.5)

        # Assert: mean(pred[hot]) = 1.75, mean(target[hot]) = 3.5 -> 0.5.
        assert rc.item() == pytest.approx(0.5, abs=1e-5)

    def test_quantile_one_keeps_only_the_peak(self) -> None:
        # Arrange
        target = _vol([1.0, 2.0, 3.0, 8.0])
        prediction = _vol([0.0, 0.0, 0.0, 2.0])
        organ_mask = _vol([1.0, 1.0, 1.0, 1.0])

        # Act
        rc = compute_hotcore_rc(prediction, target, organ_mask, hot_quantile=1.0)

        # Assert: only the 8.0 voxel survives -> 2 / 8.
        assert rc.item() == pytest.approx(0.25, abs=1e-5)


class TestCountRescaleFactor:
    """Scale factor matching an image's summed counts to a reference."""

    def test_ratio_of_total_counts(self) -> None:
        # Arrange: sums 10 and 20.
        image = _vol([1.0, 2.0, 3.0, 4.0])
        reference = _vol([2.0, 4.0, 6.0, 8.0])

        # Act / Assert
        assert count_rescale_factor(image, reference).item() == pytest.approx(2.0)

    def test_mask_restricts_both_sums(self) -> None:
        # Arrange: inside the mask the sums are 3 (image) and 20 (reference);
        # over the whole volume they would be 10 and 20.
        image = _vol([1.0, 2.0, 3.0, 4.0])
        reference = _vol([10.0, 10.0, 0.0, 0.0])
        mask = _vol([1.0, 1.0, 0.0, 0.0])

        # Act / Assert
        assert count_rescale_factor(image, reference, mask).item() == pytest.approx(
            20.0 / 3.0, abs=1e-5
        )

    def test_rescaled_image_matches_the_reference_total(self) -> None:
        """The defining property: ``image * factor`` conserves total counts."""
        # Arrange
        image = _vol([0.5, 1.5, 3.0])
        reference = _vol([4.0, 4.0, 4.0])

        # Act
        factor = count_rescale_factor(image, reference)

        # Assert
        assert (image * factor).sum().item() == pytest.approx(
            reference.sum().item(), rel=1e-5
        )

    def test_empty_image_leaves_the_scale_untouched(self) -> None:
        # Arrange: nothing to rescale -> the identity factor, not a blow-up.
        image = _vol([0.0, 0.0])
        reference = _vol([5.0, 5.0])

        # Act / Assert
        assert count_rescale_factor(image, reference).item() == pytest.approx(1.0)


class TestDilateMask:
    """Morphological dilation via 3D max-pooling."""

    def test_single_voxel_grows_to_the_kernel_cube(self) -> None:
        # Arrange: one lit voxel in the middle of a 5^3 volume.
        mask = torch.zeros(1, 1, 5, 5, 5)
        mask[0, 0, 2, 2, 2] = 1.0

        # Act
        dilated = dilate_mask(mask, radius=1)

        # Assert: a 3x3x3 cube -> 27 voxels, and the shape is preserved.
        assert dilated.shape == mask.shape
        assert dilated.sum().item() == pytest.approx(27.0)
        assert dilated[0, 0, 1:4, 1:4, 1:4].sum().item() == pytest.approx(27.0)

    def test_radius_two_grows_to_a_five_cube(self) -> None:
        # Arrange
        mask = torch.zeros(1, 1, 7, 7, 7)
        mask[0, 0, 3, 3, 3] = 1.0

        # Act / Assert: (2*2 + 1)^3 = 125.
        assert dilate_mask(mask, radius=2).sum().item() == pytest.approx(125.0)

    def test_corner_voxel_is_clipped_by_the_volume_edge(self) -> None:
        # Arrange: a lit corner voxel can only grow into the volume.
        mask = torch.zeros(1, 1, 5, 5, 5)
        mask[0, 0, 0, 0, 0] = 1.0

        # Act / Assert: one octant of the 3^3 cube -> 2^3 = 8.
        assert dilate_mask(mask, radius=1).sum().item() == pytest.approx(8.0)

    def test_binary_mask_stays_binary(self) -> None:
        # Arrange
        mask = torch.zeros(1, 1, 5, 5, 5)
        mask[0, 0, 2, 2, 2] = 1.0

        # Act
        dilated = dilate_mask(mask, radius=1)

        # Assert
        assert set(dilated.unique().tolist()) <= {0.0, 1.0}

    def test_empty_mask_stays_empty(self) -> None:
        mask = torch.zeros(1, 1, 5, 5, 5)

        assert dilate_mask(mask, radius=2).sum().item() == pytest.approx(0.0)


class TestComputeGaussblurredGradient:
    """L1 distance between the volumes' gradients after Gaussian smoothing."""

    def test_unblurred_case_is_the_mean_gradient_l1_over_three_axes(self) -> None:
        # Arrange: sigma 0 disables the blur. The target steps from 0 to 1 along
        # x only, so its x-gradient is 1 everywhere and dz/dy are 0; the
        # prediction is flat, so all three of its gradients are 0.
        target = torch.zeros(1, 1, 2, 2, 2)
        target[..., 1] = 1.0
        prediction = torch.zeros(1, 1, 2, 2, 2)

        # Act
        result = compute_gaussblurred_gradient(prediction, target, sigma=0.0)

        # Assert: (0 + 0 + 1) / 3.
        assert result.item() == pytest.approx(1.0 / 3.0, abs=1e-6)

    def test_constant_offset_has_no_gradient_penalty(self) -> None:
        """The term sees edges, not levels: a DC shift costs nothing."""
        # Arrange
        torch.manual_seed(0)
        target = torch.rand(1, 1, 6, 6, 6)
        prediction = target + 3.0

        # Act / Assert
        assert compute_gaussblurred_gradient(
            prediction, target, sigma=1.0
        ).item() == pytest.approx(0.0, abs=1e-6)

    def test_scales_linearly_with_the_gradient_mismatch(self) -> None:
        # Arrange: doubling the edge the prediction misses doubles the penalty.
        target = torch.zeros(1, 1, 2, 2, 2)
        target[..., 1] = 1.0
        prediction = torch.zeros(1, 1, 2, 2, 2)

        # Act
        single = compute_gaussblurred_gradient(prediction, target, sigma=0.0)
        double = compute_gaussblurred_gradient(prediction, target * 2.0, sigma=0.0)

        # Assert
        assert double.item() == pytest.approx(2.0 * single.item(), rel=1e-5)


class TestDivergedModelCannotScorePerfectly:
    """A NaN prediction must not produce the best possible selection metric.

    Regression for the chain that let a diverged trial win a search: the NaN
    filter dropped every recovery term, an unguarded ``body_nmae`` was the
    only term left, and ``max(0.0, nan) == 0.0`` folded it to a flawless
    score. The shared objective scores a NaN prediction as degenerate on every
    term its target measures, and a pass that measured nothing at all is NaN,
    which the selection guard turns into +inf.
    """

    @staticmethod
    def _volumes() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (1, 1, 6, 6, 6)
        torch.manual_seed(0)
        target = torch.rand(shape) + 0.5
        # One slice outside the body, so background leakage is measurable too
        # (with no out-of-body voxel it is 0.0 for any prediction).
        body = torch.ones(shape)
        body[..., -1] = 0
        lesion = torch.zeros(shape)
        lesion[..., :2, :2, :2] = 1  # kidney
        lesion[..., 3:5, 3:5, 3:5] = 3  # lesion
        return target, body, lesion

    @staticmethod
    def _config() -> SimpleNamespace:
        return SimpleNamespace(
            optimization=SimpleNamespace(
                objective_weights=ObjectiveWeightsConfig(), prune_metric="objective"
            )
        )

    def test_nan_prediction_is_degenerate_on_every_measured_term(self) -> None:
        target, body, lesion = self._volumes()
        nan_pred = torch.full_like(target, float("nan"))

        (case,) = compute_objective_terms(nan_pred, target, body, lesion)

        finite = sorted(k for k, v in case.values.items() if math.isfinite(v))
        assert finite == [], f"a diverged model still reported {finite}"
        assert case.degenerate, "a diverged model was scored absent, not broken"

    def test_nan_prediction_does_not_beat_a_merely_poor_model(self) -> None:
        target, body, lesion = self._volumes()
        config = self._config()

        def selection(prediction: torch.Tensor) -> float:
            cases = compute_objective_terms(prediction, target, body, lesion)
            return _objective_validation_metrics(config, cases)["val/objective"]

        poor = selection(target * 0.7)
        diverged = selection(torch.full_like(target, float("nan")))

        assert poor > 0.0
        assert diverged > poor, (
            f"diverged model scored {diverged}, beating a 30%-undershoot "
            f"model at {poor}"
        )

    def test_a_pass_that_measured_nothing_is_not_a_perfect_score(self) -> None:
        value = _objective_validation_metrics(self._config(), [])["val/objective"]

        assert math.isnan(value)
        assert Trainer._reject_non_finite_selection_metric(value, 0) == float("inf")


class TestSelectionMetricGuard:
    """Non-finite selection metrics are scored +inf, never best."""

    @pytest.mark.parametrize("bad", [float("nan"), float("-inf")])
    def test_non_finite_becomes_positive_infinity(self, bad: float) -> None:
        guarded = Trainer._reject_non_finite_selection_metric(bad, epoch_step=3)

        assert guarded == float("inf")
        assert not guarded < float("inf")  # cannot overwrite best_model.pt

    def test_finite_values_pass_through_untouched(self) -> None:
        assert Trainer._reject_non_finite_selection_metric(0.42, 0) == 0.42


class TestGlobalNmaeParity:
    """`spectro eval-preds` must carry the same global NMAE the evaluator does.

    Evaluator._compute_organ_metrics emits organ "global", metric "nmae", which
    is what objective_weights.global_nmae charges. Without the same key on the
    eval-preds side the two paths' metrics.json for one model differ by a term,
    and objective_service.common_term_weights then drops it for every run in
    the comparison rather than scoring any of them on it.
    """

    def test_eval_preds_emits_it_under_the_mapped_key(self) -> None:
        from spectro_nn.application.eval_preds_format import _ORGAN_MAP

        assert _ORGAN_MAP["nmae_global"] == ("global", "nmae")

    def test_it_is_the_unmasked_counterpart_of_nmae_body(self) -> None:
        """Different measurement, not a duplicate: it charges out-of-body error.

        The same uniform bias costs 0.05 inside the body, where the target is
        hot, and 0.40 over the whole volume, where most of the target is zero.
        """
        target = torch.zeros(1, 1, 8, 8, 8)
        target[..., 2:6, 2:6, 2:6] = 1.0
        body = torch.zeros_like(target)
        body[..., 2:6, 2:6, 2:6] = 1.0
        pred = target + 0.05

        body_nmae = float(compute_nmae_body(pred, target, body))
        global_nmae = float(compute_nmae_body(pred, target, torch.ones_like(pred)))

        assert body_nmae == pytest.approx(0.05, abs=1e-5)
        assert global_nmae == pytest.approx(0.40, abs=1e-5)
