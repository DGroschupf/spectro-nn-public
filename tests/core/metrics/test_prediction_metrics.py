"""Exact-value tests for the derived metrics in ``core.metrics.prediction_metrics``.

The functions here compose the primitives tested in ``test_metric_math.py``, but
they also compute numbers of their own -- ``cnr_match_*``, ``cnr_map_combined``,
``volume_ml``, the size-bucketed lesion keys and the NaN fill-in for an absent
lesion region. Those are what this file pins down.
"""

import math

import numpy as np
import pytest
import torch

from spectro_nn.core.dosimetry.grid import VOXEL_VOLUME_ML
from spectro_nn.core.metrics.metrics import compute_cnr_region
from spectro_nn.core.metrics.prediction_metrics import (
    _NAN_LESION_MAP_KEYS,
    _lesion_map_volume_metrics,
    _per_lesion_map_blocks,
    lesion_map_regions,
    sample_regions,
    single_lesion_metrics,
    volume_metrics,
)

# The per-lesion block reads its voxel volume off the shared SPECT grid
# (4 mm isotropic, 0.064 mL) so it cannot drift from the dosimetry CLI.
_VOXEL_ML = VOXEL_VOLUME_ML


def _lesion_map(kidney: int = 2, lesions: int = 2) -> torch.Tensor:
    """(1, 1, 8, 8, 8) map: label 1/2 kidneys, then one label per lesion."""
    lesion_5d = torch.zeros(1, 1, 8, 8, 8)
    if kidney >= 1:
        lesion_5d[0, 0, 0, 0, :2] = 1.0
    if kidney >= 2:
        lesion_5d[0, 0, 0, 1, :2] = 2.0
    for i in range(lesions):
        lesion_5d[0, 0, 1, i, :2] = 3.0 + i
    return lesion_5d


def _lesion_block(
    prediction: torch.Tensor,
    target: torch.Tensor,
    body_bool: torch.Tensor,
    body_mask: torch.Tensor,
    lesion_t: torch.Tensor,
    cnr_dilation_radius: int,
) -> dict[str, float]:
    regions = lesion_map_regions(
        target.shape, body_bool, body_mask, lesion_t, cnr_dilation_radius
    )
    return _lesion_map_volume_metrics(prediction, target, regions)


def _per_lesion(
    prediction: torch.Tensor,
    target: torch.Tensor,
    body_bool: torch.Tensor,
    lesion_map: torch.Tensor,
) -> dict[str, float]:
    regions = lesion_map_regions(
        target.shape, body_bool, body_bool.float(), lesion_map, 2
    )
    return _per_lesion_map_blocks(prediction, target, body_bool, regions)


def _scene() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A (prediction, target, body_mask) trio with graded background activity."""
    torch.manual_seed(0)
    target = torch.rand(1, 1, 8, 8, 8) + 0.5
    target[0, 0, 0, :2, :2] = 4.0  # kidneys are hot
    target[0, 0, 1, :2, :2] = 6.0  # lesions are hotter
    prediction = target * 0.75
    body_mask = torch.ones(1, 1, 8, 8, 8)
    return prediction, target, body_mask


class TestLesionMapVolumeMetrics:
    """Kidney/lesion block computed from the multi-label lesion map."""

    def test_cnr_match_is_zero_for_a_perfect_prediction(self) -> None:
        """``cnr_match_*`` is |CNR(pred) - CNR(target)|, so equality gives 0."""
        # Arrange
        _, target, body_mask = _scene()
        lesion_t = _lesion_map()

        # Act
        m = _lesion_block(
            target, target, body_mask > 0, body_mask, lesion_t, cnr_dilation_radius=2
        )

        # Assert
        assert m["cnr_match_kidney"] == pytest.approx(0.0, abs=1e-5)
        assert m["cnr_match_lesion"] == pytest.approx(0.0, abs=1e-5)

    def test_cnr_match_is_the_absolute_gap_to_the_target_cnr(self) -> None:
        # Arrange
        prediction, target, body_mask = _scene()
        lesion_t = _lesion_map()
        body_bool = body_mask > 0
        kidney = ((lesion_t == 1) | (lesion_t == 2)).float()
        background = (body_bool & ~kidney.bool()).float()

        # Act
        m = _lesion_block(
            prediction, target, body_bool, body_mask, lesion_t, cnr_dilation_radius=2
        )

        # Assert: recomputed straight from the primitive.
        expected = abs(
            compute_cnr_region(prediction, kidney, background).item()
            - compute_cnr_region(target, kidney, background).item()
        )
        assert m["cnr_match_kidney"] == pytest.approx(expected, abs=1e-5)

    def test_combined_cnr_is_the_mean_of_the_two_regions(self) -> None:
        # Arrange
        prediction, target, body_mask = _scene()
        lesion_t = _lesion_map()

        # Act
        m = _lesion_block(
            prediction,
            target,
            body_mask > 0,
            body_mask,
            lesion_t,
            cnr_dilation_radius=2,
        )

        # Assert
        assert m["cnr_map_combined"] == pytest.approx(
            (m["cnr_map_kidney"] + m["cnr_map_lesion"]) / 2.0, abs=1e-6
        )

    def test_uniform_undershoot_gives_the_same_rc_in_both_regions(self) -> None:
        # Arrange: the prediction is a flat 0.75x of the target everywhere.
        prediction, target, body_mask = _scene()
        lesion_t = _lesion_map()

        # Act
        m = _lesion_block(
            prediction,
            target,
            body_mask > 0,
            body_mask,
            lesion_t,
            cnr_dilation_radius=2,
        )

        # Assert
        for key in ("rc_map_kidney", "rc_map_lesion"):
            assert m[key] == pytest.approx(0.75, abs=1e-4)
            assert m[f"{key}_voxel"] == pytest.approx(0.75, abs=1e-3)
            assert m[f"{key}_hotcore"] == pytest.approx(0.75, abs=1e-3)

    def test_absent_lesion_region_fills_every_lesion_key_with_nan(self) -> None:
        """A lesion-free patient drops out of the cohort mean, not scores zero."""
        # Arrange
        prediction, target, body_mask = _scene()
        kidney_only = _lesion_map(lesions=0)

        # Act
        m = _lesion_block(
            prediction,
            target,
            body_mask > 0,
            body_mask,
            kidney_only,
            cnr_dilation_radius=2,
        )

        # Assert: present as keys, but NaN -- and the kidney half still real.
        for key in _NAN_LESION_MAP_KEYS:
            assert key in m
            assert math.isnan(m[key])
        assert math.isnan(m["dice_lesion"])
        assert not math.isnan(m["rc_map_kidney"])

    def test_per_region_dice_is_thresholded_against_its_own_region(self) -> None:
        """The kidneys outshine the lesions, so a shared threshold would sink them."""
        # Arrange: both regions recovered exactly, at very different levels.
        target = torch.zeros(1, 1, 16, 16, 16)
        lesion_t = torch.zeros(1, 1, 16, 16, 16)
        lesion_t[0, 0, 2:4, 2:4, 2:4] = 1.0
        lesion_t[0, 0, 12:14, 12:14, 12:14] = 3.0
        target[0, 0, 2:4, 2:4, 2:4] = 10.0  # kidney
        target[0, 0, 12:14, 12:14, 12:14] = 0.5  # a far dimmer lesion
        body_mask = torch.ones(1, 1, 16, 16, 16)

        # Act
        m = _lesion_block(
            target,
            target,
            body_mask > 0,
            body_mask,
            lesion_t,
            cnr_dilation_radius=2,
        )

        # Assert
        assert m["dice_kidney"] == pytest.approx(1.0, abs=1e-3)
        assert m["dice_lesion"] == pytest.approx(1.0, abs=1e-3)


class TestSingleLesionMetrics:
    """Per-lesion block, including the physical volume and its size buckets."""

    @staticmethod
    def _call(n_voxels: int, **kwargs: float) -> dict[str, float]:
        volume = torch.ones(1, 1, 8, 8, 8)
        mask = torch.zeros(1, 1, 8, 8, 8)
        mask.view(-1)[:n_voxels] = 1.0
        body_bool = torch.ones(1, 1, 8, 8, 8) > 0
        return single_lesion_metrics(
            volume, volume, body_bool, mask, n_voxels, **kwargs
        )

    def test_voxel_volume_is_the_shared_spect_grid(self) -> None:
        # 4 mm isotropic -> 0.064 mL; a drift here would silently re-bucket
        # every lesion in the results tables.
        assert pytest.approx(0.064) == _VOXEL_ML

    @pytest.mark.parametrize("n_voxels", [1, 30, 200])
    def test_volume_is_the_voxel_count_times_the_voxel_volume(
        self, n_voxels: int
    ) -> None:
        # Act
        m = self._call(n_voxels)

        # Assert: VOXEL_VOLUME_ML per voxel, rounded to 2 decimals.
        assert m["volume_ml"] == pytest.approx(round(n_voxels * _VOXEL_ML, 2))

    def test_small_lesion_lands_in_every_bucket_it_clears(self) -> None:
        # Arrange: 10 voxels is 0.64 mL -- under all three thresholds.
        m = self._call(10)

        # Assert
        assert m["volume_ml"] < 1.0
        for threshold in (1.0, 5.0, 10.0):
            assert f"rc_lesionmap_smaller_{threshold}ml" in m
            assert f"nmae_smaller_{threshold}ml" in m
            assert f"cnr_smaller_{threshold}ml" in m

    def test_large_lesion_lands_in_no_bucket(self) -> None:
        # Arrange: 400 voxels is 25.6 mL -- above every threshold.
        m = self._call(400)

        # Assert
        assert m["volume_ml"] > 10.0
        assert not [key for key in m if "smaller" in key]

    def test_mid_sized_lesion_lands_only_in_the_buckets_above_it(self) -> None:
        # Arrange: 50 voxels is 3.2 mL -- over 1 mL, under 5 and 10.
        m = self._call(50)

        # Assert
        assert 1.0 < m["volume_ml"] < 5.0
        assert "rc_lesionmap_smaller_1.0ml" not in m
        assert "rc_lesionmap_smaller_5.0ml" in m
        assert "rc_lesionmap_smaller_10.0ml" in m

    def test_bucketing_uses_the_unrounded_volume(self) -> None:
        """``volume_ml`` is rounded for reporting; the thresholds are not.

        With an injected 0.0332-mL voxel, 30 voxels is 0.9953 mL, which
        reports as 1.0 but still counts as "smaller than 1 mL" -- the buckets
        read the raw value. (No integer voxel count lands in [0.995, 1.0) on
        the real 0.064-mL grid, hence the override.)
        """
        # Act
        m = self._call(30, voxel_volume_ml=0.0331758)

        # Assert
        assert m["volume_ml"] == pytest.approx(1.0)
        assert "rc_lesionmap_smaller_1.0ml" in m

    def test_perfect_prediction_scores_unit_rc_and_zero_nmae(self) -> None:
        m = self._call(25)

        assert m["rc_lesionmap"] == pytest.approx(1.0, abs=1e-5)
        assert m["nmae_map"] == pytest.approx(0.0, abs=1e-6)


class TestPerLesionMapBlocks:
    """Left/right kidney split and the enumeration of individual lesions."""

    def test_kidneys_are_reported_separately_by_label(self) -> None:
        # Arrange: label 1 is recovered at 0.5x, label 2 at 2x.
        target = torch.ones(1, 1, 4, 4, 4)
        prediction = torch.ones(1, 1, 4, 4, 4)
        lesion_map = torch.zeros(1, 1, 4, 4, 4)
        lesion_map[0, 0, 0, 0, :2] = 1.0
        lesion_map[0, 0, 0, 1, :2] = 2.0
        prediction[0, 0, 0, 0, :2] = 0.5
        prediction[0, 0, 0, 1, :2] = 2.0
        body_bool = torch.ones(1, 1, 4, 4, 4) > 0

        # Act
        m = _per_lesion(prediction, target, body_bool, lesion_map)

        # Assert
        assert m["kidney_left_rc_lesionmap"] == pytest.approx(0.5, abs=1e-5)
        assert m["kidney_right_rc_lesionmap"] == pytest.approx(2.0, abs=1e-5)
        assert m["kidney_left_nmae_map"] == pytest.approx(0.5, abs=1e-5)
        assert m["kidney_right_nmae_map"] == pytest.approx(1.0, abs=1e-5)

    def test_lesions_are_numbered_from_one_in_label_order(self) -> None:
        # Arrange: labels 3, 4, 5 -> lesion_1, lesion_2, lesion_3.
        target = torch.ones(1, 1, 4, 4, 4)
        lesion_map = torch.zeros(1, 1, 4, 4, 4)
        for i, label in enumerate((3.0, 4.0, 5.0)):
            lesion_map[0, 0, 1, i, :2] = label
        body_bool = torch.ones(1, 1, 4, 4, 4) > 0

        # Act
        m = _per_lesion(target, target, body_bool, lesion_map)

        # Assert
        assert m["lesion_1_rc_lesionmap"] == pytest.approx(1.0, abs=1e-5)
        assert m["lesion_3_rc_lesionmap"] == pytest.approx(1.0, abs=1e-5)
        assert "lesion_4_rc_lesionmap" not in m

    def test_absent_kidney_label_is_omitted(self) -> None:
        # Arrange: only the right kidney is present.
        target = torch.ones(1, 1, 4, 4, 4)
        lesion_map = torch.zeros(1, 1, 4, 4, 4)
        lesion_map[0, 0, 0, 1, :2] = 2.0
        body_bool = torch.ones(1, 1, 4, 4, 4) > 0

        # Act
        m = _per_lesion(target, target, body_bool, lesion_map)

        # Assert
        assert "kidney_left_rc_lesionmap" not in m
        assert "kidney_right_rc_lesionmap" in m


class TestComputeVolumeMetrics:
    """The whole per-volume metric block, assembled for one prediction."""

    @staticmethod
    def _call(
        prediction: torch.Tensor,
        target: torch.Tensor,
        body_mask: torch.Tensor,
        lesion_t: torch.Tensor | None,
    ) -> dict[str, float]:
        seg = torch.zeros(1, 1, 8, 8, 8)
        seg[0, 0, 0, :2, :2] = 2.0  # a kidney label in the seg convention
        regions = sample_regions(
            target,
            body_mask,
            body_mask.numpy().squeeze(),
            seg,
            seg,
            lesion_t,
            cnr_dilation_radius=2,
        )
        return volume_metrics(prediction, target, regions)

    def test_perfect_prediction_scores_perfectly(self) -> None:
        # Arrange
        _, target, body_mask = _scene()

        # Act
        m = self._call(target, target, body_mask, _lesion_map())

        # Assert
        assert m["ssim"] == pytest.approx(1.0, abs=1e-6)
        assert m["ssim_body"] == pytest.approx(1.0, abs=1e-6)
        assert m["vaa"] == pytest.approx(100.0)
        assert m["nmae_body"] == pytest.approx(0.0, abs=1e-6)
        assert m["gaussblurred_gradient"] == pytest.approx(0.0, abs=1e-6)
        assert m["background_leakage"] == pytest.approx(0.0)
        assert m["rc_global"] == pytest.approx(1.0, abs=1e-5)
        assert m["rc_kidney"] == pytest.approx(1.0, abs=1e-5)

    def test_uniform_rescale_shows_up_in_every_recovery_coefficient(self) -> None:
        # Arrange: a flat 0.75x prediction.
        prediction, target, body_mask = _scene()

        # Act
        m = self._call(prediction, target, body_mask, _lesion_map())

        # Assert
        for key in ("rc_global", "rc_body", "rc_body_voxel", "rc_kidney"):
            assert m[key] == pytest.approx(0.75, abs=1e-3)
        # ...and VAA, at a 5 % tolerance, rejects a 25 % error everywhere.
        assert m["vaa"] == pytest.approx(0.0)

    def test_legacy_dice_alias_mirrors_the_union_dice(self) -> None:
        # Arrange
        prediction, target, body_mask = _scene()

        # Act
        m = self._call(prediction, target, body_mask, _lesion_map())

        # Assert
        assert m["dice"] == m["dice_map"]

    def test_lesion_map_keys_are_absent_without_a_lesion_map(self) -> None:
        """No lesion map means the block is skipped, not faked."""
        # Arrange
        prediction, target, body_mask = _scene()

        # Act
        m = self._call(prediction, target, body_mask, None)

        # Assert
        assert "dice" not in m
        assert not [key for key in m if key.startswith("rc_map_")]
        assert not [key for key in m if key.startswith(("lesion_", "kidney_"))]
        assert "nmae_body" in m

    def test_body_ssim_ignores_the_region_outside_the_body(self) -> None:
        # Arrange: the prediction is exact inside the body and garbage outside.
        _, target, _ = _scene()
        body_mask = torch.zeros(1, 1, 8, 8, 8)
        body_mask[0, 0, :4] = 1.0
        prediction = target.clone()
        rng = np.random.default_rng(0)
        prediction[0, 0, 4:] = torch.from_numpy(
            rng.random((4, 8, 8)).astype("float32") * 10.0
        )

        # Act
        m = self._call(prediction, target, body_mask, None)

        # Assert
        assert m["ssim_body"] > m["ssim"]
        assert m["nmae_body"] == pytest.approx(0.0, abs=1e-6)
