"""Physics of the per-lesion count balance (``core.losses.lesion_balance``).

Each test states a property the term must have to do its job in partial-volume
correction: the partial-volume effect moves counts around a lesion, it does not
create any, so a network may place the counts of a lesion anywhere in the
lesion's neighbourhood (the lesion and the ring around it) without being
charged, but counts created or deleted there cost their size in lesions. The
phantom is a 7.9 ml lesion (123 voxels of 4 mm, activity 10) in tissue at 1 on
a 40^3 grid; ``beta=0`` makes the penalty the plain absolute value wherever a
test reads a value off it.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from spectro_nn.core.filters import cross_dilate3d, peri_lesion_neighbourhoods
from spectro_nn.core.losses.lesion_balance import (
    LESION_BALANCE_BETA,
    LESION_BALANCE_MIN_VOXELS,
    lesion_balance_loss,
)

_N = 40
_LESION_LABEL = 3.0


def _sphere(centre: tuple[int, int, int], radius: float) -> Tensor:
    """Boolean sphere as (1, 1, N, N, N)."""
    grid = torch.arange(_N, dtype=torch.float32)
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    dist2 = (z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2
    return (dist2 <= radius * radius)[None, None]


class _Phantom:
    """One lesion at the centre of the grid, tissue at 1, lesion at 10."""

    def __init__(self, activity: float = 10.0) -> None:
        self.lesion = _sphere((_N // 2,) * 3, 3.0)
        self.label = self.lesion.float() * _LESION_LABEL
        self.body = torch.ones(1, 1, _N, _N, _N)
        self.target = torch.where(self.lesion, activity, 1.0).float()
        self.neighbourhood = peri_lesion_neighbourhoods(self.label, self.body) > 0
        self.ring = self.neighbourhood & ~self.lesion
        self.mass = float(self.target[self.lesion].sum())

    def loss(self, pred: Tensor, **kwargs: object) -> float:
        kwargs.setdefault("beta", 0.0)
        return float(
            lesion_balance_loss(pred, self.target, self.label, self.body, **kwargs)  # type: ignore[arg-type]
        )

    def add(self, pred: Tensor, region: Tensor, counts: float) -> Tensor:
        """``pred`` with ``counts`` spread evenly over the voxels of ``region``."""
        out = pred.clone()
        out[region] += counts / int(region.sum())
        return out


class TestNothingMovedNothingCharged:
    def test_identical_maps_cost_nothing(self) -> None:
        phantom = _Phantom()
        assert int(phantom.lesion.sum()) >= LESION_BALANCE_MIN_VOXELS
        assert int(phantom.ring.sum()) > int(phantom.lesion.sum())

        assert phantom.loss(phantom.target.clone()) == 0.0

    def test_cost_is_never_negative(self) -> None:
        torch.manual_seed(0)
        phantom = _Phantom()
        pred = phantom.target + 0.5 * torch.randn_like(phantom.target)

        assert phantom.loss(pred) >= 0.0


class TestCountsMovedInsideTheNeighbourhoodAreFree:
    """The partial-volume effect only relocates counts; the term must not care."""

    def test_counts_taken_from_the_ring_and_put_into_the_lesion_cost_nothing(
        self,
    ) -> None:
        # Arrange: the recovery safe needs: 30 % of the lesion's counts move
        # from the ring into the lesion.
        phantom = _Phantom()
        moved = 0.3 * phantom.mass
        pred = phantom.add(phantom.target, phantom.lesion, moved)
        pred = phantom.add(pred, phantom.ring, -moved)

        # Act / Assert
        assert phantom.loss(pred) == pytest.approx(0.0, abs=1e-6)

    def test_emptying_the_lesion_into_its_ring_costs_nothing(self) -> None:
        # Arrange: a lesion that is gone, all its counts smeared over the ring.
        # The balance term has nothing to say about that (the lesion terms do).
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, -phantom.mass)
        pred = phantom.add(pred, phantom.ring, phantom.mass)

        assert phantom.loss(pred) == pytest.approx(0.0, abs=1e-6)

    def test_an_edge_one_voxel_too_far_out_costs_nothing(self) -> None:
        # Arrange: the lesion's counts spread evenly over the lesion plus the
        # first layer of voxels around it, the total unchanged.
        phantom = _Phantom()
        grown = cross_dilate3d(phantom.lesion.float(), 1) > 0
        excess = float((phantom.target[phantom.lesion] - 1.0).sum())
        pred = phantom.add(phantom.target, phantom.lesion, -excess)
        pred = phantom.add(pred, grown, excess)

        assert phantom.loss(pred) == pytest.approx(0.0, abs=1e-6)


class TestCreatedOrDeletedCountsCostInFull:
    @pytest.mark.parametrize("fraction", [0.1, 0.3, 0.6])
    @pytest.mark.parametrize("where", ["lesion", "ring"])
    def test_created_counts_cost_their_size_in_lesions(
        self, fraction: float, where: str
    ) -> None:
        # Arrange: ``fraction`` of the lesion's counts appear out of nowhere,
        # in the lesion or in the ring.
        phantom = _Phantom()
        region = phantom.lesion if where == "lesion" else phantom.ring
        pred = phantom.add(phantom.target, region, fraction * phantom.mass)

        # Act / Assert: the same price wherever in the neighbourhood.
        assert phantom.loss(pred) == pytest.approx(fraction, rel=1e-5)

    @pytest.mark.parametrize("fraction", [0.1, 0.3, 0.6])
    def test_deleted_counts_cost_the_same_as_created_ones(
        self, fraction: float
    ) -> None:
        phantom = _Phantom()
        created = phantom.add(phantom.target, phantom.lesion, fraction * phantom.mass)
        deleted = phantom.add(phantom.target, phantom.lesion, -fraction * phantom.mass)

        assert phantom.loss(created) == pytest.approx(phantom.loss(deleted), rel=1e-5)

    def test_counts_deleted_from_the_ring_cost_their_size_too(self) -> None:
        # Arrange: 10 % of the lesion's counts vanish from the ring (the ring
        # holds more than that).
        phantom = _Phantom()
        counts = 0.1 * phantom.mass
        assert counts < float(phantom.target[phantom.ring].sum())
        pred = phantom.add(phantom.target, phantom.ring, -counts)

        assert phantom.loss(pred) == pytest.approx(0.1, rel=1e-5)

    def test_created_and_moved_counts_add_only_the_created_part(self) -> None:
        # Arrange: safe's error. 40 % of the lesion's counts move ring -> lesion,
        # a further 25 % are created in the ring.
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, 0.4 * phantom.mass)
        pred = phantom.add(pred, phantom.ring, -0.4 * phantom.mass)
        pred = phantom.add(pred, phantom.ring, 0.25 * phantom.mass)

        assert phantom.loss(pred) == pytest.approx(0.25, rel=1e-5)


class TestOnlyTheNeighbourhoodCounts:
    def test_errors_beyond_the_ring_are_invisible(self) -> None:
        # Arrange: a large error in tissue far from the lesion.
        phantom = _Phantom()
        beyond = ~phantom.neighbourhood & (phantom.target == 1.0)
        pred = phantom.add(phantom.target, beyond, 5.0 * phantom.mass)

        assert phantom.loss(pred) == 0.0

    def test_the_ring_is_exactly_ring_steps_wide(self) -> None:
        # Arrange: one voxel at city-block distance 3 from the lesion, one at 4.
        phantom = _Phantom()
        dist3 = (cross_dilate3d(phantom.lesion.float(), 3) > 0) & ~(
            cross_dilate3d(phantom.lesion.float(), 2) > 0
        )
        dist4 = (cross_dilate3d(phantom.lesion.float(), 4) > 0) & ~(
            cross_dilate3d(phantom.lesion.float(), 3) > 0
        )
        inside = phantom.add(phantom.target, dist3, phantom.mass)
        outside = phantom.add(phantom.target, dist4, phantom.mass)

        # Act / Assert
        assert phantom.loss(inside) == pytest.approx(1.0, rel=1e-5)
        assert phantom.loss(outside) == 0.0

    def test_a_narrower_ring_ignores_the_outer_layers(self) -> None:
        phantom = _Phantom()
        dist3 = (cross_dilate3d(phantom.lesion.float(), 3) > 0) & ~(
            cross_dilate3d(phantom.lesion.float(), 2) > 0
        )
        pred = phantom.add(phantom.target, dist3, phantom.mass)

        assert phantom.loss(pred, steps=2) == 0.0
        assert phantom.loss(pred, steps=3) == pytest.approx(1.0, rel=1e-5)

    def test_kidney_voxels_next_to_a_lesion_are_not_counted(self) -> None:
        # Arrange: a kidney (label 1) touching the lesion, 50 counts too many.
        phantom = _Phantom()
        kidney = _sphere((_N // 2, _N // 2, _N // 2 + 6), 2.0) & ~phantom.lesion
        label = phantom.label.clone()
        label[kidney] = 1.0
        pred = phantom.add(phantom.target, kidney, 50.0)

        # Act
        value = float(
            lesion_balance_loss(pred, phantom.target, label, phantom.body, beta=0.0)
        )

        # Assert
        assert value == 0.0

    def test_voxels_outside_the_body_are_not_counted(self) -> None:
        # Arrange: half of the grid is outside the body; the error sits there.
        phantom = _Phantom()
        body = phantom.body.clone()
        body[..., _N // 2 + 5 :] = 0.0
        outside = (body == 0) & phantom.neighbourhood
        assert bool(outside.any())
        pred = phantom.add(phantom.target, outside, phantom.mass)

        value = float(
            lesion_balance_loss(pred, phantom.target, phantom.label, body, beta=0.0)
        )

        assert value == 0.0


class TestEveryLesionWeighsTheSame:
    @staticmethod
    def _two_lesions(
        bright: float = 10.0, dim: float = 1.0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """A bright big lesion and a dim small one, far apart.

        Returns:
            target, label map, body, lesion A mask, lesion B mask.
        """
        a = _sphere((10, 20, 20), 4.0)
        b = _sphere((30, 20, 20), 2.5)
        label = a.float() * 3.0 + b.float() * 4.0
        target = torch.ones(1, 1, _N, _N, _N)
        target[a] = bright
        target[b] = dim
        return target, label, torch.ones_like(target), a, b

    def test_brightness_and_size_do_not_change_a_lesions_price(self) -> None:
        # Arrange: 20 % of A's counts and 60 % of B's counts created inside.
        target, label, body, a, b = self._two_lesions()
        pred = target.clone()
        pred[a] += 0.2 * float(target[a].sum()) / int(a.sum())
        pred[b] += 0.6 * float(target[b].sum()) / int(b.sum())

        # Act
        value = float(lesion_balance_loss(pred, target, label, body, beta=0.0))

        # Assert: the mean of the two relative errors, not a count-weighted sum.
        assert value == pytest.approx((0.2 + 0.6) / 2, rel=1e-5)

    def test_scaling_both_maps_leaves_the_loss_unchanged(self) -> None:
        target, label, body, a, _ = self._two_lesions()
        pred = target.clone()
        pred[a] += 3.0

        base = float(lesion_balance_loss(pred, target, label, body, beta=0.0))
        scaled = float(
            lesion_balance_loss(10 * pred, 10 * target, label, body, beta=0.0)
        )

        assert scaled == pytest.approx(base, rel=1e-5)

    def test_the_batch_is_averaged_over_lesions_not_over_samples(self) -> None:
        # Arrange: sample 0 has one lesion off by 40 %, sample 1 has two lesions
        # each off by 10 %.
        target, label, body, a, b = self._two_lesions()
        one = _Phantom()
        pred_one = one.add(one.target, one.lesion, 0.4 * one.mass)

        pred_two = target.clone()
        pred_two[a] += 0.1 * float(target[a].sum()) / int(a.sum())
        pred_two[b] += 0.1 * float(target[b].sum()) / int(b.sum())

        # Act
        value = float(
            lesion_balance_loss(
                torch.cat([pred_one, pred_two]),
                torch.cat([one.target, target]),
                torch.cat([one.label, label]),
                torch.cat([one.body, body]),
                beta=0.0,
            )
        )

        # Assert: (0.4 + 0.1 + 0.1) / 3 lesions, not (0.4 + 0.1) / 2 samples.
        assert value == pytest.approx(0.6 / 3, rel=1e-5)

    def test_batch_order_does_not_matter(self) -> None:
        target, label, body, a, _ = self._two_lesions()
        one = _Phantom()
        pred_two = target.clone()
        pred_two[a] += 2.0
        pred_one = one.add(one.target, one.ring, 0.3 * one.mass)

        def run(order: list[int]) -> float:
            preds = [pred_one, pred_two]
            targets = [one.target, target]
            labels = [one.label, label]
            bodies = [one.body, body]
            return float(
                lesion_balance_loss(
                    torch.cat([preds[i] for i in order]),
                    torch.cat([targets[i] for i in order]),
                    torch.cat([labels[i] for i in order]),
                    torch.cat([bodies[i] for i in order]),
                    beta=0.0,
                )
            )

        assert run([0, 1]) == pytest.approx(run([1, 0]), rel=1e-6)


class TestNeighbourhoodsAreDisjoint:
    def test_counts_in_the_gap_between_two_lesions_are_charged_once(self) -> None:
        # Arrange: two equal lesions 8 voxels apart, so their rings touch. The
        # error sits in the one layer of voxels nearer to lesion A.
        a = _sphere((20, 20, 12), 2.0)
        b = _sphere((20, 20, 24), 2.0)
        label = a.float() * 3.0 + b.float() * 4.0
        target = torch.ones(1, 1, _N, _N, _N)
        target[a | b] = 10.0
        body = torch.ones_like(target)
        region = peri_lesion_neighbourhoods(label, body)
        nearer_a = (region == 3.0) & ~a
        mass_a = float(target[a].sum())
        pred = target.clone()
        pred[nearer_a] += 0.5 * mass_a / int(nearer_a.sum())

        # Act
        value = float(lesion_balance_loss(pred, target, label, body, beta=0.0))

        # Assert: A is off by 50 %, B by nothing; the mean over the two.
        assert value == pytest.approx(0.5 / 2, rel=1e-5)

    def test_a_lesion_inside_the_ring_of_another_keeps_its_own_counts(self) -> None:
        # Arrange: lesion B sits 4 voxels from A. Moving B's counts into A's
        # ring is a balanced move for neither: it deletes from B's neighbourhood
        # and creates in A's.
        a = _sphere((20, 20, 14), 2.0)
        b = _sphere((20, 20, 22), 2.0)
        label = a.float() * 3.0 + b.float() * 4.0
        target = torch.ones(1, 1, _N, _N, _N)
        target[a | b] = 10.0
        body = torch.ones_like(target)
        mass_b = float(target[b].sum())
        ring_a = (peri_lesion_neighbourhoods(label, body) == 3.0) & ~a
        pred = target.clone()
        pred[b] -= mass_b / int(b.sum())
        pred[ring_a] += mass_b / int(ring_a.sum())

        value = float(lesion_balance_loss(pred, target, label, body, beta=0.0))

        # Assert: B is off by -100 %, A by +B's counts over A's counts.
        mass_a = float(target[a].sum())
        assert value == pytest.approx((1.0 + mass_b / mass_a) / 2, rel=1e-5)


class TestSmallAndEmptyLesions:
    def test_no_lesion_costs_nothing(self) -> None:
        phantom = _Phantom()
        pred = phantom.target + 1.0

        value = float(
            lesion_balance_loss(
                pred, phantom.target, torch.zeros_like(phantom.label), phantom.body
            )
        )

        assert value == 0.0

    def test_a_lesion_below_the_size_floor_is_left_out(self) -> None:
        # Arrange: a 7-voxel lesion with a large error, next to the floor of 16.
        label = torch.zeros(1, 1, _N, _N, _N)
        label[0, 0, 20, 20, 18:25] = 3.0
        target = torch.ones_like(label)
        target[label > 0] = 10.0
        body = torch.ones_like(label)
        pred = target + (label > 0).float() * 5.0

        ignored = float(lesion_balance_loss(pred, target, label, body, beta=0.0))
        counted = float(
            lesion_balance_loss(pred, target, label, body, beta=0.0, min_voxels=1)
        )

        assert ignored == 0.0
        assert counted == pytest.approx(0.5, rel=1e-5)

    def test_a_lesion_without_reference_counts_is_left_out(self) -> None:
        phantom = _Phantom()
        target = torch.zeros_like(phantom.target)
        pred = torch.ones_like(target)

        value = float(
            lesion_balance_loss(pred, target, phantom.label, phantom.body, beta=0.0)
        )

        assert value == 0.0

    def test_the_default_floor_is_one_millilitre(self) -> None:
        # 4 mm voxels hold 0.064 ml each: 16 voxels are 1.024 ml.
        assert pytest.approx(1.0, abs=0.03) == LESION_BALANCE_MIN_VOXELS * 0.064


class TestSmoothedPenalty:
    def test_small_imbalances_are_quadratic_large_ones_linear(self) -> None:
        phantom = _Phantom()
        beta = LESION_BALANCE_BETA
        small = phantom.add(phantom.target, phantom.lesion, 0.01 * phantom.mass)
        large = phantom.add(phantom.target, phantom.lesion, 0.30 * phantom.mass)

        # smooth L1: x^2 / (2 beta) below beta, |x| - beta / 2 above.
        assert phantom.loss(small, beta=beta) == pytest.approx(
            0.01**2 / (2 * beta), rel=1e-4
        )
        assert phantom.loss(large, beta=beta) == pytest.approx(
            0.30 - beta / 2, rel=1e-5
        )

    def test_beta_zero_is_the_absolute_value(self) -> None:
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, 0.01 * phantom.mass)

        assert phantom.loss(pred, beta=0.0) == pytest.approx(0.01, rel=1e-4)


class TestGradient:
    @staticmethod
    def _grad(phantom: _Phantom, pred: Tensor, **kwargs: object) -> Tensor:
        pred = pred.clone().requires_grad_(True)
        kwargs.setdefault("beta", 0.0)
        lesion_balance_loss(
            pred,
            phantom.target,
            phantom.label,
            phantom.body,
            **kwargs,  # type: ignore[arg-type]
        ).backward()
        assert pred.grad is not None
        return pred.grad

    def test_created_counts_are_pushed_down_in_every_voxel_of_the_neighbourhood(
        self,
    ) -> None:
        # Arrange: the lesion has 30 % too many counts.
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, 0.3 * phantom.mass)

        # Act
        grad = self._grad(phantom, pred)

        # Assert: the term says "less" without saying where -- the same push
        # 1 / mass in the lesion and the ring -- and nothing outside.
        inside = grad[phantom.neighbourhood]
        assert torch.allclose(inside, torch.full_like(inside, 1.0 / phantom.mass))
        assert float(grad[~phantom.neighbourhood].abs().max()) == 0.0

    def test_deleted_counts_are_pushed_up(self) -> None:
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, -0.3 * phantom.mass)

        grad = self._grad(phantom, pred)

        assert bool((grad[phantom.neighbourhood] < 0).all())

    def test_a_balanced_misplacement_is_not_corrected_by_the_default_penalty(
        self,
    ) -> None:
        # Arrange: counts moved from the ring into the lesion, the total right.
        phantom = _Phantom()
        moved = 0.4 * phantom.mass
        pred = phantom.add(phantom.target, phantom.lesion, moved)
        pred = phantom.add(pred, phantom.ring, -moved)

        # Act
        grad = self._grad(phantom, pred, beta=LESION_BALANCE_BETA)

        # Assert: the pull is the quadratic branch at ~0, far below a created
        # lesion's 1 / mass.
        assert float(grad.abs().max()) < 1e-3 / phantom.mass


class TestNumerics:
    def test_bf16_autocast_does_not_change_the_value(self) -> None:
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.lesion, 0.3 * phantom.mass)

        plain = phantom.loss(pred)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            autocast = phantom.loss(pred)

        assert autocast == pytest.approx(plain, rel=1e-6)

    def test_a_small_imbalance_survives_the_float32_pooling(self) -> None:
        # Arrange: a 0.1 % imbalance over a ring of a few hundred voxels.
        phantom = _Phantom()
        pred = phantom.add(phantom.target, phantom.ring, 0.001 * phantom.mass)

        assert phantom.loss(pred) == pytest.approx(0.001, rel=1e-3)

    def test_rejects_shape_mismatch_channels_and_negative_beta(self) -> None:
        phantom = _Phantom()
        with pytest.raises(ValueError, match="share one shape"):
            lesion_balance_loss(
                phantom.target[..., :-1], phantom.target, phantom.label, phantom.body
            )
        with pytest.raises(ValueError, match=r"\(B, 1, D, H, W\)"):
            two = phantom.target.repeat(1, 2, 1, 1, 1)
            lesion_balance_loss(
                two,
                two,
                phantom.label.repeat(1, 2, 1, 1, 1),
                phantom.body.repeat(1, 2, 1, 1, 1),
            )
        with pytest.raises(ValueError, match="beta"):
            lesion_balance_loss(
                phantom.target, phantom.target, phantom.label, phantom.body, beta=-1.0
            )
