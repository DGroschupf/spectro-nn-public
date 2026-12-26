"""Cropped dilation, background mask and split Dice equal the whole-volume math.

``dilate_mask`` and ``uniform_background_mask`` pool only a bounding box;
``dice_region`` / ``dice_score`` split ``compute_dice_map`` so masks can be
shared. Each is checked against the plain formula it replaced — whole-volume
pooling, one-shot Dice — for exact equality, not closeness.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectro_nn.core.filters import separable_max_pool3d
from spectro_nn.core.metrics.metrics import (
    compute_dice_map,
    dice_region,
    dice_score,
    dilate_mask,
    padded_bbox,
    uniform_background_mask,
)


def _reference_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """The pre-cropping implementation: pool the whole volume."""
    return separable_max_pool3d(mask.float(), radius).clamp(0.0, 1.0)


def _reference_background(
    body_mask: torch.Tensor, structure_mask: torch.Tensor, margin: int
) -> torch.Tensor:
    body = body_mask > 0
    outside = _reference_dilate((~body).float(), margin).bool()
    structures = _reference_dilate((structure_mask > 0).float(), margin).bool()
    return body & ~outside & ~structures


def _sparse_mask(seed: int, shape: tuple[int, ...], density: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator) < density


def _blob(
    shape: tuple[int, ...], lo: tuple[int, int, int], hi: tuple[int, int, int]
) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[..., lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    return mask


_SHAPE = (1, 1, 20, 18, 16)


class TestDilateMask:
    @pytest.mark.parametrize("radius", [1, 2, 5, 8, 30])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_sparse_masks_match_whole_volume_pooling(
        self, seed: int, radius: int
    ) -> None:
        mask = _sparse_mask(seed, _SHAPE, density=0.002)

        assert torch.equal(dilate_mask(mask, radius), _reference_dilate(mask, radius))

    @pytest.mark.parametrize(
        ("lo", "hi"),
        [
            ((0, 0, 0), (2, 2, 2)),
            ((18, 16, 14), (20, 18, 16)),
            ((0, 5, 15), (20, 7, 16)),
        ],
    )
    def test_masks_touching_the_volume_border(
        self, lo: tuple[int, int, int], hi: tuple[int, int, int]
    ) -> None:
        mask = _blob(_SHAPE, lo, hi)

        assert torch.equal(dilate_mask(mask, 3), _reference_dilate(mask, 3))

    def test_batch_entries_share_one_box_and_stay_exact(self) -> None:
        mask = torch.zeros(2, 1, 20, 18, 16, dtype=torch.bool)
        mask[0, 0, 2, 3, 4] = True
        mask[1, 0, 17, 15, 12] = True

        assert torch.equal(dilate_mask(mask, 2), _reference_dilate(mask, 2))

    def test_empty_mask_dilates_to_zeros(self) -> None:
        mask = torch.zeros(_SHAPE)

        result = dilate_mask(mask, 4)

        assert torch.equal(result, torch.zeros(_SHAPE))

    def test_radius_zero_returns_the_mask_as_float(self) -> None:
        mask = _sparse_mask(3, _SHAPE, density=0.05)

        assert torch.equal(dilate_mask(mask, 0), mask.float())


class TestPaddedBbox:
    def test_empty_mask_has_no_box(self) -> None:
        assert padded_bbox(torch.zeros(_SHAPE), 3) is None

    def test_box_grows_by_the_pad_and_clips_to_the_volume(self) -> None:
        mask = _blob(_SHAPE, (1, 8, 10), (3, 9, 16))

        assert padded_bbox(mask, 2) == (slice(0, 5), slice(6, 11), slice(8, 16))


class TestUniformBackgroundMask:
    @pytest.mark.parametrize("margin", [0, 1, 3, 5])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_matches_the_whole_volume_formula(self, seed: int, margin: int) -> None:
        body = _blob(_SHAPE, (0, 3, 2), (20, 15, 13))  # cut by the FOV in z
        structures = _sparse_mask(seed, _SHAPE, density=0.003) & body

        result = uniform_background_mask(body.float(), structures.float(), margin)

        assert torch.equal(result, _reference_background(body, structures, margin))

    def test_empty_body_leaves_no_background(self) -> None:
        empty = torch.zeros(_SHAPE)

        assert not uniform_background_mask(empty, empty).any()


def _dice_scene() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kidney block with a lesion inside it, a body, and a graded prediction."""
    body = _blob(_SHAPE, (1, 1, 1), (19, 17, 15)).float()
    kidney = _blob(_SHAPE, (4, 4, 4), (12, 12, 10)).float()
    lesion = _blob(_SHAPE, (7, 7, 6), (9, 9, 8)).float()
    generator = torch.Generator().manual_seed(0)
    prediction = torch.rand(_SHAPE, generator=generator) + 3.0 * kidney
    return body, kidney, lesion, prediction


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    x, y = float(a), float(b)
    return x == y or (math.isnan(x) and math.isnan(y))


class TestSplitDice:
    """One ``dice_region`` scores any number of volumes like compute_dice_map."""

    @pytest.mark.parametrize("which", ["kidney", "lesion", "union"])
    def test_shared_region_scores_each_volume_as_the_one_shot_call(
        self, which: str
    ) -> None:
        body, kidney, lesion, prediction = _dice_scene()
        region, exclude = {
            "kidney": (kidney, lesion),
            "lesion": (lesion, kidney),  # enclosed by the kidney: NaN
            "union": (((kidney + lesion) > 0).float(), None),
        }[which]
        shared = dice_region(region, prediction.shape, body, exclude_mask=exclude)

        for volume in (prediction, prediction * 0.5 + 1.0, torch.zeros(_SHAPE)):
            expected = compute_dice_map(volume, region, body, exclude_mask=exclude)
            assert _same(dice_score(volume, shared), expected)

    def test_region_outside_the_body_scores_zero(self) -> None:
        body, _, _, prediction = _dice_scene()
        outside = torch.zeros(_SHAPE)
        outside[0, 0, 0, 0, 0] = 1.0

        region = dice_region(outside, prediction.shape, body)

        assert region is None
        assert float(dice_score(prediction, region)) == 0.0
