import math

import pytest
import torch

from spectro_nn.core.metrics.metrics import (
    compute_background_cov,
    compute_background_leakage,
    compute_dice_map,
    compute_gaussblurred_gradient,
    compute_vaa,
    uniform_background_mask,
)


def test_compute_vaa_returns_100_for_perfect_predictions() -> None:
    # Arrange
    prediction = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    target = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

    # Act
    vaa = compute_vaa(prediction, target, relative_tolerance=0.1)

    # Assert
    assert vaa.item() == 100.0


def test_compute_vaa_counts_only_relevant_voxels() -> None:
    # Arrange
    prediction = torch.tensor([0.0, 0.08, 0.11], dtype=torch.float32)
    target = torch.tensor([0.0, 0.10, 0.10], dtype=torch.float32)

    # Act
    vaa = compute_vaa(prediction, target, relative_tolerance=0.1)

    # Assert
    assert vaa.item() == 50.0


@pytest.mark.parametrize("relative_tolerance", [0.0, -0.1])
def test_compute_vaa_raises_on_non_positive_tolerance(
    relative_tolerance: float,
) -> None:
    # Arrange
    prediction = torch.tensor([1.0], dtype=torch.float32)
    target = torch.tensor([1.0], dtype=torch.float32)

    # Act / Assert
    with pytest.raises(ValueError):
        compute_vaa(prediction, target, relative_tolerance=relative_tolerance)


def _split_body_mask() -> torch.Tensor:
    """4x4x4 mask: first half of last axis is body, rest is outside."""
    mask = torch.zeros(1, 1, 4, 4, 4)
    mask[..., :2] = 1.0
    return mask


def test_background_leakage_normalizes_out_of_body_signal() -> None:
    # Arrange: activity 2.0 in body, uniform pred 0.5 everywhere.
    body = _split_body_mask()
    target = torch.zeros(1, 1, 4, 4, 4)
    target[..., :2] = 2.0
    prediction = torch.full((1, 1, 4, 4, 4), 0.5)

    # Act
    leakage = compute_background_leakage(prediction, target, body)

    # Assert: mean|pred outside| / mean|target in body| = 0.5 / 2.0.
    assert float(leakage) == pytest.approx(0.25)


def test_background_leakage_zero_when_nothing_outside_body() -> None:
    body = _split_body_mask()
    target = torch.zeros(1, 1, 4, 4, 4)
    target[..., :2] = 2.0

    leakage = compute_background_leakage(target, target, body)

    assert float(leakage) == pytest.approx(0.0)


def test_background_leakage_nan_when_body_activity_is_zero() -> None:
    # No in-body reference activity -> no meaningful normalization.
    body = _split_body_mask()
    target = torch.zeros(1, 1, 4, 4, 4)
    prediction = torch.full((1, 1, 4, 4, 4), 0.5)

    leakage = compute_background_leakage(prediction, target, body)

    assert math.isnan(float(leakage))


def test_background_leakage_zero_when_body_fills_volume() -> None:
    # No out-of-body voxels at all -> nothing can leak.
    body = torch.ones(1, 1, 4, 4, 4)
    target = torch.full((1, 1, 4, 4, 4), 2.0)
    prediction = torch.full((1, 1, 4, 4, 4), 5.0)

    leakage = compute_background_leakage(prediction, target, body)

    assert float(leakage) == pytest.approx(0.0)


def test_gaussblurred_gradient_zero_for_identical() -> None:
    torch.manual_seed(0)
    vol = torch.rand(1, 1, 8, 8, 8)

    result = compute_gaussblurred_gradient(vol, vol)

    assert result.item() == pytest.approx(0.0, abs=1e-6)


def test_gaussblurred_gradient_nonnegative_and_scalar() -> None:
    torch.manual_seed(0)
    pred = torch.rand(1, 1, 8, 8, 8)
    target = torch.rand(1, 1, 8, 8, 8)

    result = compute_gaussblurred_gradient(pred, target)

    assert result.ndim == 0
    assert result.item() >= 0.0


def test_gaussblurred_gradient_smaller_than_raw_on_noise() -> None:
    """Smoothing suppresses noise, so blurred-gradient distance < raw gradient."""
    torch.manual_seed(0)
    pred = torch.rand(1, 1, 12, 12, 12)
    target = torch.zeros(1, 1, 12, 12, 12)
    target[:, :, 4:8, 4:8, 4:8] = 1.0

    raw = compute_gaussblurred_gradient(pred, target, sigma=0.0)
    blurred = compute_gaussblurred_gradient(pred, target, sigma=1.5)

    assert blurred.item() < raw.item()


def _region_bg_masks() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (image, region_mask, background_mask): region mean 4, bg mean 2."""
    image = torch.zeros(1, 1, 4, 4, 4)
    region = torch.zeros(1, 1, 4, 4, 4)
    background = torch.zeros(1, 1, 4, 4, 4)
    image[:, :, 0, 0, 0] = 4.0
    region[:, :, 0, 0, 0] = 1.0
    image[:, :, 1, 1, 1] = 2.0
    background[:, :, 1, 1, 1] = 1.0
    return image, region, background


def test_contrast_ratio_region_over_background() -> None:
    from spectro_nn.core.metrics.metrics import compute_contrast_ratio

    image, region, background = _region_bg_masks()

    result = compute_contrast_ratio(image, region, background)

    assert result.item() == pytest.approx(2.0)


def test_contrast_ratio_nan_when_background_empty() -> None:
    from spectro_nn.core.metrics.metrics import compute_contrast_ratio

    image, region, _ = _region_bg_masks()
    empty_bg = torch.zeros_like(region)

    result = compute_contrast_ratio(image, region, empty_bg)

    assert math.isnan(result.item())


def test_contrast_recovery_one_for_identical() -> None:
    from spectro_nn.core.metrics.metrics import compute_contrast_recovery

    image, region, background = _region_bg_masks()

    result = compute_contrast_recovery(image, image, region, background)

    assert result.item() == pytest.approx(1.0)


def test_contrast_recovery_invariant_to_global_scale() -> None:
    """CRC is a ratio of ratios: a uniform rescale of pred leaves it at 1.0."""
    from spectro_nn.core.metrics.metrics import compute_contrast_recovery

    target, region, background = _region_bg_masks()
    pred = target * 3.7

    result = compute_contrast_recovery(pred, target, region, background)

    assert result.item() == pytest.approx(1.0)


def test_contrast_recovery_below_one_when_contrast_smeared() -> None:
    """A prediction with reduced region/background contrast gives CRC < 1."""
    from spectro_nn.core.metrics.metrics import compute_contrast_recovery

    target, region, background = _region_bg_masks()
    pred = target.clone()
    pred[:, :, 0, 0, 0] = 3.0  # region 4 -> 3: contrast ratio 2.0 -> 1.5

    result = compute_contrast_recovery(pred, target, region, background)

    assert 0.0 < result.item() < 1.0
    assert result.item() == pytest.approx(0.75)


class TestComputeDiceMap:
    """Dice between a lesion-map region and the thresholded prediction."""

    @staticmethod
    def _volume(hot_slices: slice, value: float = 1.0) -> torch.Tensor:
        vol = torch.zeros(1, 1, 8, 8, 8, dtype=torch.float32)
        vol[:, :, hot_slices] = value
        return vol

    def test_perfect_prediction_scores_one(self) -> None:
        # Arrange
        region = self._volume(slice(2, 6))
        prediction = region.clone()

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert
        assert dice.item() == pytest.approx(1.0, abs=1e-4)

    def test_over_segmentation_is_penalised(self) -> None:
        # Arrange
        region = self._volume(slice(2, 4))
        prediction = self._volume(slice(2, 6))

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert: |P| = 2|T|, perfect overlap -> 2*|T| / (2|T| + |T|) = 2/3
        assert dice.item() == pytest.approx(2.0 / 3.0, abs=1e-3)

    def test_under_segmentation_is_penalised(self) -> None:
        # Arrange
        region = self._volume(slice(2, 6))
        prediction = self._volume(slice(2, 4))

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert: |P| = |T|/2, fully contained -> 2*(|T|/2) / (|T|/2 + |T|)
        assert dice.item() == pytest.approx(2.0 / 3.0, abs=1e-3)

    def test_graded_over_segmentation_is_penalised(self) -> None:
        """The regression the old fraction-matched threshold could not catch.

        That version binarized the prediction at whatever body percentile
        reproduced the region's hot-voxel *count*. On a graded prediction it
        could always hit that count exactly, so a prediction spilling well
        beyond the region scored a clean 1.0 (verified against the old
        implementation). A fixed threshold has to see the extra volume.

        A uniform prediction does not discriminate the two: with every hot voxel
        at the same value the percentile cannot split the tie, so both versions
        agree. It takes a graded shoulder -- what a real model produces -- to
        separate them.
        """
        # Arrange: region recovered at full value, with a 0.9 shoulder spilling
        # over an equally large neighbouring block.
        region = self._volume(slice(2, 4))
        prediction = self._volume(slice(2, 4))
        prediction[:, :, 4:6] = 0.9

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert: the shoulder clears the 40 % threshold, so |P| = 2|T| -> 2/3.
        # The fraction-matched version reported 1.0 for this same input.
        assert dice.item() == pytest.approx(2.0 / 3.0, abs=1e-3)

    def test_disjoint_prediction_scores_zero(self) -> None:
        # Arrange
        region = self._volume(slice(0, 2))
        prediction = self._volume(slice(5, 7))

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert
        assert dice.item() == pytest.approx(0.0, abs=1e-4)

    @staticmethod
    def _dim_region_beside_bright_structure() -> tuple[torch.Tensor, torch.Tensor]:
        """A dim region perfectly recovered, with a far brighter block far away.

        The kidney/lesion case in miniature: the bright block stands in for the
        kidneys, the dim region for a lesion an order of magnitude fainter.
        """
        region = torch.zeros(1, 1, 32, 32, 32, dtype=torch.float32)
        region[:, :, 2:5, 2:5, 2:5] = 1.0
        prediction = torch.zeros_like(region)
        prediction[:, :, 2:5, 2:5, 2:5] = 0.3
        prediction[:, :, 24:28, 24:28, 24:28] = 3.0
        return prediction, region

    def test_distant_bright_structure_does_not_sink_a_dim_region(self) -> None:
        """Regression: a perfectly recovered dim region must still score 1.0.

        The threshold is taken from inside the region, but it is applied to the
        prediction as a whole. Without confining scoring to a neighbourhood of
        the region, every voxel of the brighter block clears that low threshold
        and joins the predicted mask, so a *perfect* recovery of the dim region
        scored ~0.23 instead of 1.0.
        """
        # Arrange
        prediction, region = self._dim_region_beside_bright_structure()

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert
        assert dice.item() == pytest.approx(1.0, abs=1e-4)

    def test_window_dilation_zero_restores_the_global_behaviour(self) -> None:
        """Turning the window off reproduces the bug it exists to prevent."""
        # Arrange
        prediction, region = self._dim_region_beside_bright_structure()

        # Act
        windowed = compute_dice_map(prediction, region)
        unwindowed = compute_dice_map(prediction, region, window_dilation=0)

        # Assert: the bright block (4^3 voxels) joins P alongside the region
        # (3^3), so 2*27 / (91 + 27) -- a perfect recovery scored as half wrong.
        assert unwindowed.item() == pytest.approx(54.0 / 118.0, abs=1e-3)
        assert unwindowed.item() < windowed.item()

    def test_spill_within_the_window_is_still_penalised(self) -> None:
        """The window must not be so tight that over-segmentation hides in it."""
        # Arrange: prediction covers twice the region, adjacent to it
        region = torch.zeros(1, 1, 32, 32, 32, dtype=torch.float32)
        region[:, :, 2:5, 2:5, 2:5] = 1.0
        prediction = torch.zeros_like(region)
        prediction[:, :, 2:5, 2:5, 2:8] = 0.3

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert: |P| = 2|T| with full overlap -> 2/3, not 1.0
        assert dice.item() == pytest.approx(2.0 / 3.0, abs=1e-3)

    def test_all_zero_prediction_scores_zero(self) -> None:
        # Arrange
        region = self._volume(slice(2, 6))
        prediction = torch.zeros_like(region)

        # Act
        dice = compute_dice_map(prediction, region)

        # Assert: a 0.0 threshold would otherwise mark every voxel hot
        assert dice.item() == pytest.approx(0.0, abs=1e-6)

    def test_empty_region_scores_zero(self) -> None:
        # Arrange
        region = torch.zeros(1, 1, 8, 8, 8, dtype=torch.float32)
        prediction = self._volume(slice(2, 6))

        # Act / Assert
        assert compute_dice_map(prediction, region).item() == pytest.approx(0.0)

    def test_body_mask_excludes_outside_voxels(self) -> None:
        # Arrange: prediction is hot inside the region and outside the body.
        region = self._volume(slice(2, 4))
        prediction = self._volume(slice(2, 4))
        prediction[:, :, 6:8] = 1.0
        body_mask = torch.zeros(1, 1, 8, 8, 8, dtype=torch.float32)
        body_mask[:, :, 0:5] = 1.0

        # Act
        dice = compute_dice_map(prediction, region, body_mask=body_mask)

        # Assert: the out-of-body block is masked away, leaving a perfect match
        assert dice.item() == pytest.approx(1.0, abs=1e-4)

    def test_empty_body_mask_scores_zero(self) -> None:
        # Arrange
        region = self._volume(slice(2, 6))
        prediction = region.clone()
        body_mask = torch.zeros_like(region)

        # Act / Assert
        assert compute_dice_map(
            prediction, region, body_mask=body_mask
        ).item() == pytest.approx(0.0)

    def test_threshold_fraction_controls_the_hot_region(self) -> None:
        # Arrange: a graded prediction covering the region at 1.0 and its
        # surroundings at 0.5.
        region = self._volume(slice(2, 4))
        prediction = self._volume(slice(2, 4))
        prediction[:, :, 4:6] = 0.5

        # Act
        strict = compute_dice_map(prediction, region, threshold_fraction=0.6)
        loose = compute_dice_map(prediction, region, threshold_fraction=0.4)

        # Assert: 0.6 excludes the 0.5 shoulder, 0.4 pulls it in
        assert strict.item() == pytest.approx(1.0, abs=1e-4)
        assert loose.item() == pytest.approx(2.0 / 3.0, abs=1e-3)


class TestDiceWindowExcludesNeighbouringVOIs:
    """A brighter neighbour used to be swept into the predicted mask.

    The threshold is a fraction of the prediction's robust max *inside the
    region*, but it was applied over a mask dilated by ``window_dilation``
    voxels. Every voxel of a hotter structure within that radius cleared it, so
    a lesion sitting in or beside a kidney scored the same however well it was
    recovered.
    """

    S = 48

    @classmethod
    def _phantom(cls) -> tuple[torch.Tensor, ...]:
        shape = (1, 1, cls.S, cls.S, cls.S)
        body = torch.zeros(shape)
        body[..., 6:42, 6:42, 6:42] = 1
        target = torch.zeros(shape)
        target[body > 0] = 0.10  # soft tissue
        kidney = torch.zeros(shape)
        kidney[..., 14:26, 14:26, 14:26] = 1
        target[kidney > 0] = 1.00  # hot organ
        enclosed = torch.zeros(shape)
        enclosed[..., 18:22, 18:22, 18:22] = 1  # lesion inside the kidney
        target[enclosed > 0] = 0.60
        kidney = kidney * (1 - enclosed)  # labels are disjoint
        isolated = torch.zeros(shape)
        isolated[..., 34:38, 34:38, 34:38] = 1  # bone met, far from the kidney
        target[isolated > 0] = 1.60
        return body, target, kidney, enclosed, isolated

    def test_a_perfect_prediction_scores_one_beside_a_brighter_organ(self) -> None:
        body, target, kidney, _enclosed, isolated = self._phantom()

        dice = compute_dice_map(
            target, isolated, body_mask=body, exclude_mask=kidney
        ).item()

        assert dice == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("name", "value", "ceiling"),
        [("not recovered", 0.10, 0.2), ("mislocalised", 0.10, 0.5)],
    )
    def test_a_failed_prediction_still_scores_badly(
        self, name: str, value: float, ceiling: float
    ) -> None:
        """Excluding the neighbour must not make the metric blind to real errors."""
        body, target, kidney, _enclosed, isolated = self._phantom()
        broken = target.clone()
        broken[isolated > 0] = value

        dice = compute_dice_map(
            broken, isolated, body_mask=body, exclude_mask=kidney
        ).item()

        assert dice < ceiling, name

    def test_an_enclosed_region_is_nan_not_a_confident_one(self) -> None:
        """A lesion whose whole boundary is kidney has no measurable Dice.

        Both error channels are shut off: the threshold rescales with the
        prediction's own peak, and spill into the enclosing organ lands in the
        excluded part of the window. Perfect, erased, half-recovered and
        2x-smeared all scored exactly 1.0.
        """
        body, target, kidney, enclosed, _isolated = self._phantom()
        erased = target.clone()
        erased[enclosed > 0] = 1.00  # lesion replaced by the kidney's activity

        for prediction in (target, erased):
            dice = compute_dice_map(
                prediction, enclosed, body_mask=body, exclude_mask=kidney
            ).item()
            assert math.isnan(dice)

    def test_a_region_that_merely_contains_another_stays_measurable(self) -> None:
        """The kidney's own boundary is soft tissue, so it is not enclosed."""
        body, target, kidney, enclosed, _isolated = self._phantom()

        dice = compute_dice_map(
            target, kidney, body_mask=body, exclude_mask=enclosed
        ).item()

        assert not math.isnan(dice)
        assert dice == pytest.approx(1.0)


def _cov_scene() -> tuple[torch.Tensor, torch.Tensor]:
    """A 40^3 body inside a 48^3 volume with one 4^3 structure at its centre."""
    body = torch.zeros(1, 1, 48, 48, 48)
    body[..., 4:44, 4:44, 4:44] = 1.0
    structure = torch.zeros_like(body)
    structure[..., 22:26, 22:26, 22:26] = 1.0
    return body, structure


def test_uniform_background_mask_keeps_the_margin_to_structure_and_skin() -> None:
    # Arrange
    body, structure = _cov_scene()

    # Act
    region = uniform_background_mask(body, structure, margin=5)

    # Assert
    assert region.dtype == torch.bool
    # 5 voxels inside the skin on every side: a 30^3 core ...
    assert not region[0, 0, 8, 24, 10]
    assert region[0, 0, 9, 9, 9]
    # ... minus the structure dilated by 5: a 14^3 cube.
    assert not region[0, 0, 17, 24, 24]
    assert region[0, 0, 16, 24, 24]
    assert int(region.sum()) == 30**3 - 14**3


def test_uniform_background_mask_is_not_eroded_by_the_volume_border() -> None:
    # Arrange: the field of view cuts through the patient along the first axis.
    body = torch.zeros(1, 1, 16, 32, 32)
    body[..., :, 4:28, 4:28] = 1.0

    # Act
    region = uniform_background_mask(body, torch.zeros_like(body), margin=3)

    # Assert
    assert region[0, 0, 0, 16, 16]
    assert int(region.sum()) == 16 * 18 * 18


def test_background_cov_is_std_over_mean_of_the_region() -> None:
    # Arrange
    generator = torch.Generator().manual_seed(0)
    image = 20.0 + 2.0 * torch.randn(1, 1, 32, 32, 32, generator=generator)
    region = torch.ones_like(image)

    # Act
    cov = compute_background_cov(image, region)

    # Assert
    assert float(cov) == pytest.approx(
        float(image.std(correction=0) / image.mean()), rel=1e-5
    )
    assert float(cov) == pytest.approx(0.1, rel=0.05)


def test_background_cov_ignores_a_global_rescale_and_a_constant_is_noise_free() -> None:
    # Arrange
    generator = torch.Generator().manual_seed(1)
    image = 10.0 + torch.randn(1, 1, 16, 16, 16, generator=generator)
    region = torch.ones_like(image)

    # Act
    cov = compute_background_cov(image, region)
    cov_scaled = compute_background_cov(3.0 * image, region)
    cov_flat = compute_background_cov(torch.full_like(image, 7.0), region)

    # Assert
    assert float(cov_scaled) == pytest.approx(float(cov), rel=1e-5)
    assert float(cov_flat) == pytest.approx(0.0, abs=1e-9)


def test_background_cov_splits_the_region_error_into_bias_and_noise() -> None:
    # Arrange: constant truth a, prediction biased by 0.9 with 5 % noise.
    generator = torch.Generator().manual_seed(2)
    truth = 25.0
    image = (
        0.9 * truth * (1.0 + 0.05 * torch.randn(1, 1, 32, 32, 32, generator=generator))
    )
    region = torch.ones_like(image)

    # Act
    cov = float(compute_background_cov(image, region))
    rc = float(image.mean()) / truth
    nrmse_sq = float(((image - truth) ** 2).mean()) / truth**2

    # Assert: NRMSE^2 = (RC - 1)^2 + (RC * COV)^2, exactly (population std).
    assert nrmse_sq == pytest.approx((rc - 1.0) ** 2 + (rc * cov) ** 2, rel=1e-5)


def test_background_cov_is_nan_when_the_region_is_too_small_or_empty_of_signal() -> (
    None
):
    # Arrange
    image = torch.ones(1, 1, 8, 8, 8)
    tiny = torch.zeros_like(image)
    tiny[..., :2, :2, :2] = 1.0

    # Act
    cov_tiny = compute_background_cov(image, tiny)
    cov_zero = compute_background_cov(torch.zeros_like(image), torch.ones_like(image))

    # Assert
    assert math.isnan(float(cov_tiny))
    assert math.isnan(float(cov_zero))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_float64_metrics_run_on_mps_and_match_cpu() -> None:
    """Metal has no float64: the high-precision moments must leave MPS first."""
    from spectro_nn.core.metrics.metrics import (
        compute_ccc_region,
        compute_pearson_region,
        compute_wasserstein_region,
    )

    gen = torch.Generator().manual_seed(0)
    pred = torch.rand((1, 1, 8, 8, 8), generator=gen) + 0.5
    target = torch.rand((1, 1, 8, 8, 8), generator=gen) + 0.5
    mask = torch.ones_like(pred)
    mps = torch.device("mps")
    for metric in (
        compute_pearson_region,
        compute_ccc_region,
        compute_wasserstein_region,
    ):
        on_cpu = metric(pred, target, mask)
        on_mps = metric(pred.to(mps), target.to(mps), mask.to(mps))
        assert float(on_mps) == pytest.approx(float(on_cpu), rel=1e-5)
    cov = compute_background_cov(pred.to(mps), mask.to(mps))
    assert cov.device.type == "mps"
    assert float(cov) == pytest.approx(
        float(compute_background_cov(pred, mask)), rel=1e-5
    )
