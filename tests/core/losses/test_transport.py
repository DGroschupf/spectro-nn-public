"""Physics of the multi-scale transport loss (``core.losses.transport``).

Each test states a property of the earth mover's distance that the loss must
have to do its job in partial-volume correction: activity that is only moved
is cheap, the more so the shorter the move; activity that is created or deleted
costs in full; the cost does not depend on the activity level of a time point.
The phantom is a 2 ml lesion (33 voxels of 4 mm) on an 80^3 grid, far enough
from the border that no blur scale reaches it unless a test says so.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch
from torch import Tensor

from spectro_nn.core.filters import gaussian_blur3d
from spectro_nn.core.losses.transport import (
    TRANSPORT_SIGMAS,
    TRANSPORT_TOTAL_WEIGHT,
    transport_loss,
)

_N = 80
_CENTRE = _N // 2


def _sphere(
    shift: tuple[int, int, int] = (0, 0, 0),
    radius: float = 2.0,
    activity: float = 10.0,
    size: int = _N,
) -> Tensor:
    """Uniform sphere of ``activity`` as (1, 1, size, size, size)."""
    grid = torch.arange(size, dtype=torch.float32)
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    centre = size // 2
    dist2 = (
        (z - centre - shift[0]) ** 2
        + (y - centre - shift[1]) ** 2
        + (x - centre - shift[2]) ** 2
    )
    return (activity * (dist2 <= radius * radius)).float()[None, None]


def _lesion_in_tissue(shift: int = 0) -> Tensor:
    """A lesion of 10 inside a sphere of tissue at 1, both clear of the border."""
    tissue = _sphere(radius=12.0, activity=1.0)
    return torch.maximum(tissue, _sphere((shift, 0, 0)))


def _cost(pred: Tensor, target: Tensor, **kwargs: object) -> float:
    return float(transport_loss(pred, target, torch.ones_like(target), **kwargs))  # type: ignore[arg-type]


def _nmae(pred: Tensor, target: Tensor) -> float:
    return float((pred - target).abs().sum() / target.sum())


class TestNothingMovedNothingCharged:
    def test_identical_maps_cost_nothing(self) -> None:
        target = _lesion_in_tissue()

        assert _cost(target.clone(), target) == 0.0

    def test_cost_is_never_negative(self) -> None:
        torch.manual_seed(0)
        target = _lesion_in_tissue()
        pred = target + 0.5 * torch.randn_like(target)

        assert _cost(pred, target) > 0.0


class TestCreatedOrDeletedActivityCostsInFull:
    """Activity that has to appear or vanish cancels on no scale."""

    @pytest.mark.parametrize("fraction", [0.1, 0.3, 0.6])
    def test_a_uniform_level_error_costs_its_relative_size(
        self, fraction: float
    ) -> None:
        # Arrange: a calibration error, every voxel off by the same fraction.
        target = _lesion_in_tissue()

        # Act
        deleted = _cost((1 - fraction) * target, target)
        created = _cost((1 + fraction) * target, target)

        # Assert: the normalisation makes a level error of f cost exactly f.
        assert deleted == pytest.approx(fraction, rel=1e-5)
        assert created == pytest.approx(fraction, rel=1e-5)

    def test_any_error_of_one_sign_costs_exactly_its_nmae(self) -> None:
        # Arrange: the lesion is right, 30 % of its activity is added in a
        # shell around it -- the spill-in a region-weighted loss leaves.
        target = _sphere()
        shell = ((_sphere(radius=5.0) > 0) & ~(target > 0)).float()
        pred = target + 0.3 * target.sum() * shell / shell.sum()

        # Act / Assert: with nothing to cancel, every scale charges the full
        # 30 %; the voxel-wise L1 says the same.
        assert _cost(pred, target) == pytest.approx(_nmae(pred, target), rel=1e-5)
        assert _cost(pred, target) == pytest.approx(0.3, rel=1e-5)


class TestMovedActivityCostsByDistance:
    """A displacement is charged on the scales up to about its length."""

    def test_cost_grows_with_every_voxel_moved_while_l1_saturates(self) -> None:
        # Arrange
        target = _sphere()
        shifts = (1, 2, 3, 4, 6, 8)

        # Act
        costs = [_cost(_sphere((k, 0, 0)), target) for k in shifts]
        l1 = [_nmae(_sphere((k, 0, 0)), target) for k in shifts]

        # Assert: strictly increasing with the distance. Voxel-wise L1 stops
        # at 2 (all missing here, all invented there) once the copies no
        # longer overlap, so it cannot tell 24 mm from 32 mm.
        assert all(a < b for a, b in pairwise(costs))
        assert l1[-2] == pytest.approx(l1[-1]) == pytest.approx(2.0)

    def test_cost_is_proportional_to_the_distance_within_a_bounded_factor(self) -> None:
        """The multi-scale sum is equivalent to the earth mover's distance.

        For a pure translation the exact distance is mass x shift, so the cost
        per voxel moved must stay within a constant factor over a decade of
        distances (4 to 32 mm).
        """
        target = _sphere()

        per_voxel = [_cost(_sphere((k, 0, 0)), target) / k for k in (1, 2, 4, 8)]

        assert max(per_voxel) / min(per_voxel) < 2.0

    def test_moving_half_the_activity_costs_half(self) -> None:
        # Arrange: half the lesion stays, half of it moves 3 voxels.
        target = _sphere()
        moved = _sphere((3, 0, 0))

        # Act
        full = _cost(moved, target)
        half = _cost(0.5 * target + 0.5 * moved, target)

        # Assert
        assert half == pytest.approx(0.5 * full, rel=1e-5)

    def test_the_direction_does_not_matter(self) -> None:
        target = _sphere()

        costs = [
            _cost(_sphere(shift), target)
            for shift in ((2, 0, 0), (0, -2, 0), (0, 0, 2))
        ]

        assert costs == pytest.approx([costs[0]] * 3, rel=1e-5)


class TestTheLossPrefersMovingToCreatingOrDeleting:
    """The ordering a voxel-wise loss gets backwards."""

    def test_deleting_activity_costs_more_than_misplacing_it_by_a_voxel(self) -> None:
        # Arrange
        target = _sphere()
        misplaced = _sphere((1, 0, 0))
        deleted = 0.7 * target

        # Act / Assert: voxel-wise L1 charges the 4 mm misplacement more than
        # deleting 30 % of the lesion, so under an uncertain edge deleting
        # pays. The transport cost reverses the order.
        assert _nmae(misplaced, target) > _nmae(deleted, target)
        assert _cost(misplaced, target) < _cost(deleted, target)

    def test_the_partial_volume_blur_costs_a_fraction_of_its_voxel_error(self) -> None:
        # Arrange: the input's own error -- the lesion blurred, counts kept.
        target = _sphere()
        blurred = gaussian_blur3d(target, sigma=1.0, truncate=4.0, padding="zeros")
        assert float(blurred.sum()) == pytest.approx(float(target.sum()), rel=1e-5)

        # Act
        cost, l1 = _cost(blurred, target), _nmae(blurred, target)

        # Assert: relocation within a few millimetres is discounted on every
        # scale above its length; an error of one sign would cost all of l1.
        assert l1 > 1.0
        assert cost < 0.1 * l1

    def test_a_deficit_at_the_patch_border_is_not_charged_extra(self) -> None:
        # Arrange: training crops cut through the body, so tissue fills the
        # patch up to its border; the prediction misses half the activity in
        # the three border slices. Outside the patch the difference is
        # unknown -- zero, not a copy of the border voxels.
        target = torch.ones(1, 1, _N, _N, _N)
        pred = target.clone()
        pred[..., :3, :, :] = 0.5

        # Act
        cost, l1 = _cost(pred, target), _nmae(pred, target)

        # Assert: an error of one sign costs at most its voxel error; part
        # of it leaves the patch on the coarse scales. Replicating the border
        # voxels outward would invent activity and charge about 18 % more.
        assert cost < l1

    def test_cost_never_exceeds_the_voxel_error(self) -> None:
        # Arrange: a signed error everywhere, border voxels included.
        torch.manual_seed(1)
        target = _lesion_in_tissue()
        pred = target + torch.randn_like(target)

        # Act / Assert: a normalised blur cannot add L1 mass (Young's
        # inequality), so no scale charges more than the voxel error.
        assert _cost(pred, target) <= _nmae(pred, target) * (1 + 1e-6)


class TestEveryTimePointWeighsTheSame:
    def test_scaling_prediction_and_target_together_changes_nothing(self) -> None:
        # Arrange: the same error at 24 h and at a hundredth of the activity.
        target = _lesion_in_tissue()
        pred = _lesion_in_tissue(shift=2)

        # Act / Assert
        assert _cost(0.01 * pred, 0.01 * target) == pytest.approx(
            _cost(pred, target), rel=1e-5
        )

    def test_samples_are_averaged_not_pooled(self) -> None:
        # Arrange: a bright sample with a small error, a dim one with a large
        # error; pooling the batch would let the bright sample dominate.
        target = _lesion_in_tissue()
        bright_pred, dim_pred = _lesion_in_tissue(shift=1), 0.05 * (0.6 * target)
        bright, dim = _cost(bright_pred, target), _cost(dim_pred, 0.05 * target)

        # Act
        batch = float(
            transport_loss(
                torch.cat([bright_pred, dim_pred]),
                torch.cat([target, 0.05 * target]),
                torch.ones(2, 1, _N, _N, _N),
            )
        )

        # Assert
        assert dim == pytest.approx(0.4, rel=1e-5)
        assert batch == pytest.approx(0.5 * (bright + dim), rel=1e-5)

    def test_a_sample_without_activity_is_left_out(self) -> None:
        target = _lesion_in_tissue()
        pred = 0.8 * target
        empty = torch.zeros_like(target)

        batch = transport_loss(
            torch.cat([pred, empty + 1.0]),
            torch.cat([target, empty]),
            torch.ones(2, 1, _N, _N, _N),
        )

        assert torch.isfinite(batch)
        assert float(batch) == pytest.approx(0.2, rel=1e-5)


class TestTheMask:
    def test_activity_outside_the_mask_is_ignored(self) -> None:
        # Arrange: body = the tissue sphere; the prediction differs only
        # outside it.
        target = _lesion_in_tissue()
        body = _sphere(radius=12.0, activity=1.0)
        pred = target + 5.0 * (1.0 - body)

        # Act / Assert
        assert float(transport_loss(pred, target, body)) == 0.0

    def test_mass_that_moves_out_of_the_mask_counts_as_deleted(self) -> None:
        # Arrange: the lesion sits at the body edge and is predicted half a
        # lesion outside the body, where the mask hides it.
        target = _sphere()
        body = torch.ones_like(target)
        body[..., _CENTRE + 1 :, :, :] = 0.0
        target = target * body
        pred = _sphere((2, 0, 0)) * body

        # Act / Assert: what leaves the mask cannot be matched by anything
        # inside it -- of one sign, so charged in full.
        assert float(transport_loss(pred, target, body)) == pytest.approx(
            _nmae(pred, target), rel=1e-5
        )


class TestNumerics:
    def test_the_default_scales_reach_beyond_the_spect_resolution(self) -> None:
        # 177Lu SPECT resolves 20-24 mm FWHM, sigma ~ 2.1-2.5 voxels of 4 mm;
        # the largest scale must exceed it so a spill over the whole PSF
        # still cancels somewhere, and the net-activity weight must exceed
        # the largest scale.
        assert max(TRANSPORT_SIGMAS) * 4.0 * 2.355 > 24.0
        assert max(TRANSPORT_SIGMAS) < TRANSPORT_TOTAL_WEIGHT

    def test_bfloat16_autocast_does_not_change_the_value(self) -> None:
        # Arrange: training runs the loss inside bf16 autocast; a bf16 blur
        # would round each of the 512 000 summed differences to 3 digits.
        target = _lesion_in_tissue()
        pred = _lesion_in_tissue(shift=3)
        reference = _cost(pred, target)

        # Act
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            under_autocast = _cost(pred.to(torch.bfloat16), target.to(torch.bfloat16))

        # Assert: inputs that are exact in bf16 give the float32 value.
        assert under_autocast == pytest.approx(reference, rel=1e-6)

    @staticmethod
    def _gradient(pred: Tensor, target: Tensor) -> Tensor:
        pred = pred.clone().requires_grad_(True)
        transport_loss(pred, target, torch.ones_like(target)).backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        return pred.grad

    def test_the_gradient_of_a_misplaced_lesion_moves_activity_back(self) -> None:
        # Arrange: the lesion predicted 2 voxels (8 mm) off.
        target = _lesion_in_tissue()
        pred = _lesion_in_tissue(shift=2)
        error = pred - target

        # Act
        grad = self._gradient(pred, target)

        # Assert: descent lowers every voxel that holds too much and raises
        # every voxel that holds too little, and adds next to no activity
        # overall -- it relocates, as the partial-volume correction must.
        assert bool((grad[error > 0] > 0).all())
        assert bool((grad[error < 0] < 0).all())
        assert abs(float(grad.sum())) < 0.05 * float(grad.abs().sum())

    def test_the_gradient_of_deleted_activity_only_adds_activity(self) -> None:
        # Arrange: 30 % of the lesion's excess over the tissue deleted.
        target = _lesion_in_tissue()
        pred = target - 0.3 * (target - 1.0).clamp_min(0.0)

        # Act
        grad = self._gradient(pred, target)

        # Assert: nothing to move, everything to add.
        assert bool((grad <= 0).all())
        assert float(grad.sum()) == pytest.approx(-float(grad.abs().sum()), rel=1e-6)

    def test_rejects_non_positive_scales(self) -> None:
        target = _sphere()

        with pytest.raises(ValueError, match="scales must be > 0"):
            transport_loss(target, target, torch.ones_like(target), sigmas=(1.0, 0.0))
