"""Exact-value tests for every term of PVCLoss, SoftDiceLoss and CompositeLoss.

Each case builds a mini volume small enough that the expected value is derived
by hand in the comment above the assertion, and switches on exactly one term so
the number under test is not a sum of several. ``test_losses.py`` covers the
behavioural side (shape handling, config round-trips, warnings).

Note the two different normalisations a term can use, which these tests pin
down explicitly:

* ``l1_body`` / ``l1_other`` / ``l2_body`` / ``l2_other`` mask the *inputs* to a
  whole-volume mean, so the divisor is the voxel count of the whole crop.
* ``l1_kidney`` / ``l1_lesion`` / ``l2_kidney`` / ``l2_lesion`` and the false-
  hotspot term divide by the *region's* voxel count, so a small lesion is not
  diluted by the background around it.
"""

import math
from collections.abc import Sequence

import pytest
import torch
from torch import Tensor

from spectro_nn.config.experiment import LossConfig, PVCLossConfig
from spectro_nn.core.filters import peri_lesion_ring
from spectro_nn.core.losses import CompositeLoss, PVCLoss, SoftDiceLoss
from spectro_nn.core.losses.lesion_balance import lesion_balance_loss
from spectro_nn.core.losses.transport import transport_loss

# ---------------------------------------------------------------------------
# Mini-volume helpers
# ---------------------------------------------------------------------------


def _vol(values: Sequence[float]) -> Tensor:
    """A (1, 1, 1, 1, N) prediction/target volume from a flat list of voxels."""
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, 1, -1)


def _map(values: Sequence[float]) -> Tensor:
    """A (1, 1, 1, N) seg / body-mask / lesion-map from a flat list of voxels."""
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1)


def _only(**weights: float) -> PVCLoss:
    """A PVCLoss with every weight at zero except the ones named.

    ``selected_indices=[2]`` keeps the organ-label lookup cheap and, paired with
    a seg containing a label 2, silences the empty-organ warning.
    """
    zeros: dict[str, float] = {
        "weight_l1_body": 0.0,
        "weight_l1_other": 0.0,
        "weight_boundary_rmse": 0.0,
        "weight_gradient": 0.0,
        "weight_gaussblurred_gradient": 0.0,
        "weight_rc": 0.0,
        "weight_activity_conservation": 0.0,
        "weight_masked_gradient": 0.0,
        "weight_l1_kidney": 0.0,
        "weight_l1_lesion": 0.0,
        "weight_l2_body": 0.0,
        "weight_l2_other": 0.0,
        "weight_l2_kidney": 0.0,
        "weight_l2_lesion": 0.0,
        "weight_false_hotspot": 0.0,
        "weight_metabolic_fidelity": 0.0,
        "weight_focal_frequency": 0.0,
        "weight_ring_rc": 0.0,
        "weight_ring_overshoot": 0.0,
        "weight_transport": 0.0,
        "weight_lesion_balance": 0.0,
    }
    zeros.update(weights)
    return PVCLoss(selected_indices=[2], **zeros)  # type: ignore[arg-type]


class TestL1BodyAndOther:
    """Voxel-wise L1 in and out of the body, averaged over each region's voxels."""

    @staticmethod
    def _case() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Four voxels: two in body with errors 1 and 2, two outside with 9."""
        prediction = _vol([1.0, 2.0, 9.0, 9.0])
        target = _vol([0.0, 0.0, 0.0, 0.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 0.0, 0.0])
        return prediction, target, seg, body_mask

    def test_body_l1_averages_over_body_voxels(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_l1_body=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: (1 + 2) / 2 body voxels -- the per-voxel error inside the body.
        assert components.l1_body == pytest.approx(1.5, abs=1e-6)

    def test_legacy_denominator_divides_by_the_whole_volume(self) -> None:
        """region_normalized_l1=False reproduces the pre-audit denominator."""
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_l1_body=1.0, region_normalized_l1=False)

        _, components = loss_fn(prediction, target, seg, body_mask)

        # (1 + 2 + 0 + 0) / 4 voxels: the body term diluted by the body fraction.
        assert components.l1_body == pytest.approx(0.75, abs=1e-6)

    def test_other_l1_covers_the_complement(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_l1_other=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: (9 + 9) / 2 outside-body voxels.
        assert components.l1_other == pytest.approx(9.0, abs=1e-6)

    def test_total_is_the_weighted_sum_of_the_two(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_l1_body=2.0, weight_l1_other=0.5)

        # Act
        total, _ = loss_fn(prediction, target, seg, body_mask)

        # Assert: 2 * 1.5 + 0.5 * 9.0.
        assert total.item() == pytest.approx(7.5, abs=1e-6)

    def test_both_terms_are_reported_even_when_unweighted(self) -> None:
        """Every component is computed for logging; only the sum is gated."""
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_l1_body=1.0)

        # Act
        total, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert components.l1_other == pytest.approx(9.0, abs=1e-6)
        assert total.item() == pytest.approx(1.5, abs=1e-6)


class TestBodyL2:
    """Squared-error twin of the body L1 terms, normalized the same way."""

    def test_body_and_other_l2_average_over_their_regions(self) -> None:
        # Arrange: same four voxels as the L1 case.
        prediction = _vol([1.0, 2.0, 9.0, 9.0])
        target = _vol([0.0, 0.0, 0.0, 0.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 0.0, 0.0])
        loss_fn = _only(weight_l2_body=1.0, weight_l2_other=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: (1 + 4) / 2 body voxels and (81 + 81) / 2 outside voxels.
        assert components.l2_body == pytest.approx(2.5, abs=1e-6)
        assert components.l2_other == pytest.approx(81.0, abs=1e-6)


class TestRegionL1AndL2:
    """Kidney/lesion terms, normalized by the region's own voxel count."""

    @staticmethod
    def _case() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Errors 2 and 4 on the two kidney voxels, 6 on the single lesion voxel."""
        target = _vol([0.0, 0.0, 0.0, 0.0])
        prediction = _vol([2.0, 4.0, 6.0, 100.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0, 1.0])
        # Label 1 = left kidney, 2 = right kidney, >= 3 = a lesion.
        lesion_map = _map([1.0, 2.0, 3.0, 0.0])
        return prediction, target, seg, body_mask, lesion_map

    def test_kidney_and_lesion_l1_divide_by_their_region(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._case()
        loss_fn = _only(weight_l1_kidney=1.0, weight_l1_lesion=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: (2 + 4)/2 kidney voxels, and 6/1 lesion voxel. Dividing by the
        # 4-voxel volume instead would give 1.5 and 1.5.
        assert components.l1_kidney == pytest.approx(3.0, abs=1e-6)
        assert components.l1_lesion == pytest.approx(6.0, abs=1e-6)

    def test_kidney_and_lesion_l2_divide_by_their_region(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._case()
        loss_fn = _only(weight_l2_kidney=1.0, weight_l2_lesion=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: (4 + 16)/2 and 36/1.
        assert components.l2_kidney == pytest.approx(10.0, abs=1e-6)
        assert components.l2_lesion == pytest.approx(36.0, abs=1e-6)

    def test_absent_region_scores_zero_not_nan(self) -> None:
        # Arrange: a lesion map with kidneys but no lesion label.
        prediction, target, seg, body_mask, _ = self._case()
        kidney_only = _map([1.0, 2.0, 0.0, 0.0])
        loss_fn = _only(weight_l1_kidney=1.0, weight_l1_lesion=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=kidney_only
        )

        # Assert
        assert components.l1_kidney == pytest.approx(3.0, abs=1e-6)
        assert components.l1_lesion == 0.0


class TestBoundaryRmse:
    """RMSE confined to the penumbra shell around the selected organ labels."""

    @staticmethod
    def _case(error_at: tuple[int, int, int]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """7^3 volume, organ label 2 filling [2:5]^3, one voxel off by 5."""
        target = torch.zeros(1, 1, 7, 7, 7)
        prediction = torch.zeros(1, 1, 7, 7, 7)
        prediction[(0, 0, *error_at)] = 5.0
        seg = torch.zeros(1, 7, 7, 7)
        seg[:, 2:5, 2:5, 2:5] = 2.0
        body_mask = torch.ones(1, 7, 7, 7)
        return prediction, target, seg, body_mask

    def test_constant_error_over_the_shell_is_its_magnitude(self) -> None:
        # Arrange: a single organ voxel, so the shell is the 3^3 cube around it
        # (dilation) minus an empty erosion, and the error is 2 everywhere.
        target = torch.zeros(1, 1, 5, 5, 5)
        prediction = torch.full((1, 1, 5, 5, 5), 2.0)
        seg = torch.zeros(1, 5, 5, 5)
        seg[:, 2, 2, 2] = 2.0
        body_mask = torch.ones(1, 5, 5, 5)
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: sqrt(sum(4) over 27 shell voxels / 27) = 2.
        assert components.boundary_rmse == pytest.approx(2.0, abs=1e-4)

    def test_error_inside_the_eroded_core_is_not_counted(self) -> None:
        """The shell is a hollow ring: the organ's interior is excluded."""
        # Arrange: the only voxel whose 3^3 neighbourhood is fully inside the
        # 3^3 organ block is its centre, so that voxel is eroded away.
        prediction, target, seg, body_mask = self._case(error_at=(3, 3, 3))
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert components.boundary_rmse == pytest.approx(0.0, abs=1e-3)

    def test_error_just_outside_the_organ_is_counted(self) -> None:
        # Arrange: one voxel out from the block face -- inside the dilation.
        prediction, target, seg, body_mask = self._case(error_at=(1, 3, 3))
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: the shell is 5^3 dilated minus the 1-voxel eroded core = 124
        # voxels, one of which is off by 5 -> sqrt(25 / 124).
        assert components.boundary_rmse == pytest.approx(
            (25.0 / 124.0) ** 0.5, abs=1e-4
        )

    def test_error_beyond_the_dilation_is_not_counted(self) -> None:
        # Arrange: two voxels out from the block face, past a width-1 dilation.
        prediction, target, seg, body_mask = self._case(error_at=(0, 3, 3))
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert components.boundary_rmse == pytest.approx(0.0, abs=1e-3)

    def test_wider_boundary_reaches_further_out(self) -> None:
        # Arrange: the same distant error, now inside a width-2 dilation.
        prediction, target, seg, body_mask = self._case(error_at=(0, 3, 3))
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_boundary_rmse=1.0,
            boundary_width=2,
            selected_indices=[2],
        )

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: the 7^3 dilation covers the whole volume (343 voxels) and the
        # erosion is empty, since no 5^3 window fits inside the 3^3 block.
        assert components.boundary_rmse == pytest.approx(
            (25.0 / 343.0) ** 0.5, abs=1e-4
        )

    def test_empty_organ_labels_give_zero(self) -> None:
        # Arrange: no selected label present -> no shell to score.
        prediction, target, _, body_mask = self._case(error_at=(1, 3, 3))
        empty_seg = torch.zeros(1, 7, 7, 7)
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        with pytest.warns(RuntimeWarning, match="no voxels found"):
            _, components = loss_fn(prediction, target, empty_seg, body_mask)

        # Assert
        assert components.boundary_rmse == pytest.approx(0.0, abs=1e-3)


class TestBoundaryRmseWithALesionMap:
    """The ``lesion_map is not None`` arm of ``PVCLoss._boundary_loss``.

    Every test above passes ``lesion_map=None``, so pvc.py:380-387 -- where the
    seg shell is intersected with the lesion map's own shell -- was never
    executed by the suite, on a term ``losses=boundary_rmse`` exists to train
    and that a real run always reaches with a lesion_map present.
    """

    @staticmethod
    def _case() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """7^3 volume, organ label 2 filling [2:5]^3, one voxel off by 5.

        The error sits at (1, 3, 3), one voxel out from the block face: inside
        the width-1 dilation, so the seg shell alone charges sqrt(25 / 124).
        """
        target = torch.zeros(1, 1, 7, 7, 7)
        prediction = torch.zeros(1, 1, 7, 7, 7)
        prediction[0, 0, 1, 3, 3] = 5.0
        seg = torch.zeros(1, 7, 7, 7)
        seg[:, 2:5, 2:5, 2:5] = 2.0
        body_mask = torch.ones(1, 7, 7, 7)
        return prediction, target, seg, body_mask

    def test_a_lesion_map_over_the_same_region_changes_nothing(self) -> None:
        """Intersecting a shell with itself is the identity -- the control."""
        # Arrange: kidney label 1 filling exactly the seg block.
        prediction, target, seg, body_mask = self._case()
        lesion_map = torch.zeros(1, 7, 7, 7)
        lesion_map[:, 2:5, 2:5, 2:5] = 1.0
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, with_map = loss_fn(prediction, target, seg, body_mask, lesion_map=lesion_map)
        _, without = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert with_map.boundary_rmse == pytest.approx((25.0 / 124.0) ** 0.5, abs=1e-4)
        assert with_map.boundary_rmse == pytest.approx(without.boundary_rmse)

    def test_error_outside_the_lesion_maps_shell_is_not_counted(self) -> None:
        """This is what the intersection buys: organ edges away from a lesion
        (or kidney) stop being charged, so the term trains the penumbra that
        matters instead of every seg boundary in the patch."""
        # Arrange: the lesion map's region sits in the opposite corner, so its
        # shell does not reach the error voxel at (1, 3, 3).
        prediction, target, seg, body_mask = self._case()
        lesion_map = torch.zeros(1, 7, 7, 7)
        lesion_map[:, 4:7, 4:7, 4:7] = 1.0
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: an empty intersection leaves only the RMSE epsilon floor.
        assert components.boundary_rmse == pytest.approx(0.0, abs=1e-3)

    def test_a_lesion_map_with_no_labels_switches_the_whole_term_off(self) -> None:
        """A behavioural cliff worth knowing about, not a bug being pinned.

        ``_compute_lesion_map_boundary`` returns zeros when the map holds no
        kidney (1/2) and no lesion (>= 3) label, so the intersection is empty
        and the boundary penalty is exactly 0.0 -- however large the seg-shell
        error and whatever ``weight_boundary_rmse`` says. A patient with an
        all-zero lesion map therefore contributes nothing to this term.
        """
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = _only(weight_boundary_rmse=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=torch.zeros(1, 7, 7, 7)
        )

        # Assert: a hard zero, not the epsilon floor of an empty intersection.
        assert components.boundary_rmse == 0.0


class TestBoundaryShellOfTheLesionMap:
    """``boundary_shell``: which shell the boundary RMSE scores for a lesion
    inside a bone."""

    @staticmethod
    def _lesion_inside_bone() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """7^3 bone (sacrum, label 25) with a lesion (label 3) at [2:5]^3.

        The bone fills the volume, so its shell is empty (out-of-volume voxels
        are ignored). The error sits at (1, 3, 3), one voxel out from the
        lesion face, inside the bone.
        """
        target = torch.zeros(1, 1, 7, 7, 7)
        prediction = torch.zeros(1, 1, 7, 7, 7)
        prediction[0, 0, 1, 3, 3] = 5.0
        seg = torch.full((1, 7, 7, 7), 25.0)
        body_mask = torch.ones(1, 7, 7, 7)
        lesion_map = torch.zeros(1, 7, 7, 7)
        lesion_map[:, 2:5, 2:5, 2:5] = 3.0
        return prediction, target, seg, body_mask, lesion_map

    @staticmethod
    def _loss(boundary_shell: str) -> PVCLoss:
        return PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_boundary_rmse=1.0,
            selected_indices=[25],
            boundary_shell=boundary_shell,  # type: ignore[arg-type]
        )

    def test_intersection_ignores_a_lesion_edge_away_from_the_bone_surface(
        self,
    ) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._lesion_inside_bone()
        loss_fn = self._loss("seg_and_lesion_map")

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: the empty bone shell empties the intersection.
        assert components.boundary_rmse == pytest.approx(0.0, abs=1e-3)

    def test_lesion_map_shell_scores_the_whole_lesion_edge(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._lesion_inside_bone()
        loss_fn = self._loss("lesion_map")

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: the lesion shell is the 5^3 dilation minus the 1-voxel core,
        # 124 voxels, one of which is off by 5.
        assert components.boundary_rmse == pytest.approx(
            (25.0 / 124.0) ** 0.5, abs=1e-4
        )

    def test_the_default_is_the_intersection(self) -> None:
        assert PVCLoss().boundary_shell == "seg_and_lesion_map"


class TestGradientTerms:
    """Forward-difference gradient agreement, plain and body-masked."""

    @staticmethod
    def _step_along_x() -> tuple[Tensor, Tensor, Tensor]:
        """2^3 volumes: the target steps 0 -> 1 along x, the prediction is flat.

        So the target's x-gradient is 1 everywhere and its z/y gradients are 0,
        while all three of the prediction's gradients are 0.
        """
        target = torch.zeros(1, 1, 2, 2, 2)
        target[..., 1] = 1.0
        prediction = torch.zeros(1, 1, 2, 2, 2)
        seg = torch.zeros(1, 2, 2, 2)
        seg[:, 0, 0, 0] = 2.0
        return prediction, target, seg

    def test_gradient_loss_averages_the_three_axes(self) -> None:
        # Arrange
        prediction, target, seg = self._step_along_x()
        body_mask = torch.ones(1, 2, 2, 2)
        loss_fn = _only(weight_gradient=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: (0 + 0 + 1) / 3.
        assert components.gradient == pytest.approx(1.0 / 3.0, abs=1e-6)

    def test_masked_gradient_uses_the_x_axis_only(self) -> None:
        # Arrange
        prediction, target, seg = self._step_along_x()
        body_mask = torch.ones(1, 2, 2, 2)
        loss_fn = _only(weight_masked_gradient=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: all four x-differences are off by 1 -> 1.0 (three times the
        # gradient term, which dilutes the same error across three axes).
        assert components.masked_gradient == pytest.approx(1.0, abs=1e-6)

    def test_masked_gradient_zeroes_out_of_body_differences(self) -> None:
        # Arrange: exclude one of the four x-differences from the body.
        prediction, target, seg = self._step_along_x()
        body_mask = torch.ones(1, 2, 2, 2)
        body_mask[0, 0, 0, 0] = 0.0
        loss_fn = _only(weight_masked_gradient=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: the mean still divides by all four differences -> 3/4.
        assert components.masked_gradient == pytest.approx(0.75, abs=1e-6)

    def test_constant_offset_costs_nothing(self) -> None:
        """Gradients see edges, not levels: a DC shift is free."""
        # Arrange
        _, target, seg = self._step_along_x()
        body_mask = torch.ones(1, 2, 2, 2)
        loss_fn = _only(weight_gradient=1.0, weight_masked_gradient=1.0)

        # Act
        _, components = loss_fn(target + 5.0, target, seg, body_mask)

        # Assert
        assert components.gradient == pytest.approx(0.0, abs=1e-6)
        assert components.masked_gradient == pytest.approx(0.0, abs=1e-6)

    def test_gaussblurred_gradient_matches_the_plain_one_without_blur(self) -> None:
        # Arrange: sigma 0 disables the smoothing, leaving the same formula.
        prediction, target, seg = self._step_along_x()
        body_mask = torch.ones(1, 2, 2, 2)
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_gaussblurred_gradient=1.0,
            gauss_gradient_sigma=0.0,
            selected_indices=[2],
        )

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert components.gaussblurred_gradient == pytest.approx(1.0 / 3.0, abs=1e-6)


class TestRcLoss:
    """Mean ``|RC - 1|`` over the selected organ labels present in the batch."""

    @staticmethod
    def _case() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Label 2 recovers half the activity, label 3 twice it."""
        target = _vol([1.0, 1.0, 1.0, 1.0])
        prediction = _vol([0.5, 0.5, 2.0, 2.0])
        seg = _map([2.0, 2.0, 3.0, 3.0])
        body_mask = _map([1.0, 1.0, 1.0, 1.0])
        return prediction, target, seg, body_mask

    def test_averages_the_absolute_deviation_per_label(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_rc=1.0,
            selected_indices=[2, 3],
        )

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: label 2 -> |0.5 - 1| = 0.5, label 3 -> |2 - 1| = 1, mean 0.75.
        assert components.rc == pytest.approx(0.75, abs=1e-6)

    def test_labels_absent_from_the_batch_are_skipped_not_scored(self) -> None:
        """An absent organ must not enter the mean as a free 0."""
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_rc=1.0,
            selected_indices=[2, 3, 99],
        )

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: unchanged at 0.75; averaging over three labels would give 0.5.
        assert components.rc == pytest.approx(0.75, abs=1e-6)

    def test_perfect_recovery_is_zero(self) -> None:
        # Arrange
        _, target, seg, body_mask = self._case()
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_rc=1.0,
            selected_indices=[2, 3],
        )

        # Act
        _, components = loss_fn(target, target, seg, body_mask)

        # Assert
        assert components.rc == pytest.approx(0.0, abs=1e-6)


class TestActivityConservation:
    """Relative error of the total activity summed inside the body."""

    def test_relative_total_activity_error(self) -> None:
        # Arrange: in-body target sums to 10, prediction to 12. The fourth voxel
        # is outside the body and must not enter either sum.
        target = _vol([2.0, 3.0, 5.0, 100.0])
        prediction = _vol([4.0, 4.0, 4.0, 0.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0, 0.0])
        loss_fn = _only(weight_activity_conservation=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert: |12 - 10| / 10.
        assert components.activity_conservation == pytest.approx(0.2, abs=1e-6)

    def test_is_blind_to_where_the_activity_sits(self) -> None:
        """Only the total matters -- redistribution inside the body is free."""
        # Arrange
        target = _vol([2.0, 3.0, 5.0])
        prediction = _vol([5.0, 3.0, 2.0])
        seg = _map([2.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0])
        loss_fn = _only(weight_activity_conservation=1.0)

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert components.activity_conservation == pytest.approx(0.0, abs=1e-6)


class TestFalseHotspotTerm:
    """Positive overshoot in the body outside true lesions, per masked voxel."""

    def test_averages_overshoot_over_the_non_lesion_body(self) -> None:
        # Arrange: voxel 0 overshoots by 4, voxel 1 undershoots by 6, voxel 2 is
        # a real lesion (excluded), voxel 3 is outside the body (excluded).
        target = _vol([1.0, 8.0, 1.0, 1.0])
        prediction = _vol([5.0, 2.0, 101.0, 101.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0, 0.0])
        lesion_map = _map([0.0, 0.0, 3.0, 0.0])
        loss_fn = _only(weight_false_hotspot=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: overshoot 4 over 2 selected voxels -> 2.0. The undershoot and
        # the two huge excluded overshoots contribute nothing.
        assert components.false_hotspot == pytest.approx(2.0, abs=1e-6)

    def test_kidney_overshoot_is_not_a_false_hotspot(self) -> None:
        """Kidney labels (1/2) are organs, not "non-lesion" tissue.

        The mask used to be ``label < 3``, which charged every recovered
        kidney peak as invented uptake — directly against the kidney L1/L2
        terms and the study's own kidney-RC objective. Only label 0 counts.
        """
        # Arrange: voxels 0/1 are kidneys overshooting by 2, voxel 2 is plain
        # body tissue overshooting by 1.
        target = _vol([1.0, 1.0, 1.0])
        prediction = _vol([3.0, 3.0, 2.0])
        seg = _map([2.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0])
        lesion_map = _map([1.0, 2.0, 0.0])
        loss_fn = _only(weight_false_hotspot=1.0)

        # Act
        _, components = loss_fn(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: only the label-0 voxel is selected -> overshoot 1 over 1.
        assert components.false_hotspot == pytest.approx(1.0, abs=1e-6)


class TestMetabolicFidelityTerm:
    """(1 - r) + |bias| / sd_target + |log(sd_target / sd_pred)| over the body."""

    @staticmethod
    def _body_case(prediction: Sequence[float]) -> tuple[Tensor, ...]:
        """Target 1, 2, 3 in the body; a fourth voxel outside it."""
        return (
            _vol(prediction),
            _vol([1.0, 2.0, 3.0, 0.0]),
            _map([2.0, 0.0, 0.0, 0.0]),
            _map([1.0, 1.0, 1.0, 0.0]),
        )

    def test_is_zero_for_a_perfect_prediction(self) -> None:
        # Arrange: the outside voxel is wildly wrong and must not count.
        prediction, target, seg, body_mask = self._body_case([1.0, 2.0, 3.0, 500.0])

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert
        assert components.metabolic_fidelity == pytest.approx(0.0, abs=1e-5)

    def test_charges_an_offset_in_units_of_the_target_spread(self) -> None:
        # Arrange: prediction = target + 1. Correlation 1, spreads equal, so
        # only the bias term remains: |1| / sd_target, sd over {1, 2, 3} =
        # sqrt(2/3).
        prediction, target, seg, body_mask = self._body_case([2.0, 3.0, 4.0, 0.0])

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert
        assert components.metabolic_fidelity == pytest.approx(
            1.0 / (2.0 / 3.0) ** 0.5, rel=1e-4
        )

    def test_charges_a_flattened_uptake_pattern_that_correlation_misses(
        self,
    ) -> None:
        # Arrange: prediction = 0.5 * target + 1 keeps r = 1 and the mean at 2,
        # but halves the spread -> |log(2)|.
        prediction, target, seg, body_mask = self._body_case([1.5, 2.0, 2.5, 0.0])

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert
        assert components.metabolic_fidelity == pytest.approx(
            float(torch.log(torch.tensor(2.0))), rel=1e-4
        )

    def test_an_anticorrelated_prediction_costs_two(self) -> None:
        # Arrange: mirror image, same mean and spread -> r = -1, 1 - r = 2.
        prediction, target, seg, body_mask = self._body_case([3.0, 2.0, 1.0, 0.0])

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert
        assert components.metabolic_fidelity == pytest.approx(2.0, rel=1e-4)

    def test_a_sample_without_body_voxels_is_left_out_of_the_average(self) -> None:
        # Arrange: sample 0 is the offset case above, sample 1 has no body.
        prediction = torch.tensor([[2.0, 3.0, 4.0], [9.0, 9.0, 9.0]]).reshape(
            2, 1, 1, 1, 3
        )
        target = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]).reshape(2, 1, 1, 1, 3)
        seg = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]).reshape(2, 1, 1, 3)
        body_mask = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]).reshape(2, 1, 1, 3)

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert: the mean over ONE valid sample, not diluted by a zero.
        assert components.metabolic_fidelity == pytest.approx(
            1.0 / (2.0 / 3.0) ** 0.5, rel=1e-4
        )

    def test_a_sample_with_a_flat_body_target_is_left_out(self) -> None:
        """A crop through the legs holds one target value: sd_t = 0.

        Without the guard the bias term divides by eps (~5e5 here) and the
        batch average is that one sample's.
        """
        # Arrange: sample 0 is the offset case above, sample 1 a flat target.
        prediction = torch.tensor([[2.0, 3.0, 4.0], [1.5, 1.4, 1.6]]).reshape(
            2, 1, 1, 1, 3
        )
        target = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]).reshape(2, 1, 1, 1, 3)
        seg = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]).reshape(2, 1, 1, 3)
        body_mask = torch.ones(2, 1, 1, 3)

        # Act
        _, components = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert: only the informative sample counts.
        assert components.metabolic_fidelity == pytest.approx(
            1.0 / (2.0 / 3.0) ** 0.5, rel=1e-4
        )

    def test_a_batch_of_flat_targets_costs_nothing_and_stays_finite(self) -> None:
        # Arrange: all-zero and constant targets, a non-constant prediction.
        prediction = torch.tensor(
            [[0.1, 0.2, 0.3], [2.0, 2.5, 3.0]], requires_grad=True
        )
        target = torch.tensor([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]).reshape(2, 1, 1, 1, 3)
        seg = torch.zeros(2, 1, 1, 3)
        body_mask = torch.ones(2, 1, 1, 3)

        # Act
        total, components = _only(weight_metabolic_fidelity=1.0)(
            prediction.reshape(2, 1, 1, 1, 3), target, seg, body_mask
        )
        total.backward()

        # Assert
        assert components.metabolic_fidelity == pytest.approx(0.0)
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()

    def test_gradient_is_finite_for_a_constant_prediction(self) -> None:
        """A near-constant output (an untrained net) must not produce NaNs."""
        # Arrange
        prediction = torch.full((1, 1, 2, 2, 2), 0.5, requires_grad=True)
        target = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)
        seg = torch.full((1, 2, 2, 2), 2.0)
        body_mask = torch.ones(1, 2, 2, 2)

        # Act
        total, _ = _only(weight_metabolic_fidelity=1.0)(
            prediction, target, seg, body_mask
        )
        total.backward()

        # Assert
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()


class TestRingRcTerm:
    """|log RC| of the tissue within ring_steps voxels outside the lesions."""

    @staticmethod
    def _line(ring_value: float, scale: float = 1.0) -> tuple[Tensor, ...]:
        """Nine voxels: lesion (target 10) at 4, background target 1 elsewhere.

        With three steps the ring is 1..3 and 5..7. The prediction is exact in
        the lesion, ``ring_value`` in the ring and 50 on the two far voxels,
        which lie outside the ring and must not count.
        """
        target = [1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0]
        ring = {1, 2, 3, 5, 6, 7}
        prediction = [
            10.0 if i == 4 else (ring_value if i in ring else 50.0) for i in range(9)
        ]
        return (
            _vol([v * scale for v in prediction]),
            _vol([v * scale for v in target]),
            _map([2.0] + [0.0] * 8),
            _map([1.0] * 9),
            _map([0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]),
        )

    def test_is_zero_when_the_ring_is_exact(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._line(1.0)

        # Act
        _, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: the far voxels at 50 are outside the ring.
        assert components.ring_rc == pytest.approx(0.0, abs=1e-6)

    def test_charges_spill_out_as_the_relative_excess(self) -> None:
        # Arrange: ring predicted at 2.5 against a background of 1.
        prediction, target, seg, body_mask, lesion_map = self._line(2.5)

        # Act
        total, components = _only(weight_ring_rc=0.2)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: RC = 2.5 -> |log 2.5|; the total carries the weight.
        assert components.ring_rc == pytest.approx(math.log(2.5), abs=1e-6)
        assert float(total) == pytest.approx(0.2 * math.log(2.5), abs=1e-6)

    def test_charges_undershoot_as_well(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._line(0.25)

        _, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Symmetric: RC 0.25 costs what RC 4 costs.
        assert components.ring_rc == pytest.approx(math.log(4.0), abs=1e-6)

    def test_is_scale_free(self) -> None:
        """A late, low-activity time point weighs as much as an early one."""
        loss_fn = _only(weight_ring_rc=1.0)
        _, full = loss_fn(*self._line(2.5)[:4], lesion_map=self._line(2.5)[4])
        low = self._line(2.5, scale=0.05)

        _, scaled = loss_fn(*low[:4], lesion_map=low[4])

        assert scaled.ring_rc == pytest.approx(full.ring_rc, rel=1e-5)

    def test_kidneys_and_voxels_outside_the_body_are_not_ring(self) -> None:
        # Arrange: voxel 3 is a kidney (label 1) at 40, voxel 5 lies outside
        # the body at 40; the rest of the ring is predicted at 2.
        target = _vol([1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0])
        prediction = _vol([1.0, 2.0, 2.0, 40.0, 10.0, 40.0, 2.0, 2.0, 1.0])
        seg = _map([2.0] + [0.0] * 8)
        body_mask = _map([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
        lesion_map = _map([0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0])

        # Act
        _, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: only voxels 1, 2, 6, 7 remain, all at RC 2 -> |log 2|.
        assert components.ring_rc == pytest.approx(math.log(2.0), abs=1e-6)

    def test_a_sample_without_lesions_is_left_out_of_the_mean(self) -> None:
        # Arrange: sample 0 has a lesion and ring RC 2.5; sample 1 has none.
        with_lesion = self._line(2.5)
        prediction = torch.cat([with_lesion[0], with_lesion[0]])
        target = torch.cat([with_lesion[1], with_lesion[1]])
        seg = torch.cat([with_lesion[2], with_lesion[2]])
        body_mask = torch.cat([with_lesion[3], with_lesion[3]])
        lesion_map = torch.cat([with_lesion[4], torch.zeros_like(with_lesion[4])])

        # Act
        _, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: the mean runs over the one sample that has a ring.
        assert components.ring_rc == pytest.approx(math.log(2.5), abs=1e-6)

    def test_an_empty_ring_prediction_stays_finite(self) -> None:
        # Arrange: the ring is predicted at 0, the log of RC 0 is floored.
        prediction, target, seg, body_mask, lesion_map = self._line(0.0)
        prediction.requires_grad_(True)

        # Act
        total, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )
        total.backward()

        # Assert
        assert math.isfinite(components.ring_rc)
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()

    def test_costs_nothing_without_any_lesion(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._line(2.5)

        _, components = _only(weight_ring_rc=1.0)(
            prediction, target, seg, body_mask, lesion_map=torch.zeros_like(lesion_map)
        )

        assert components.ring_rc == 0.0


class TestRingOvershootTerm:
    """Overshoot above the target, averaged over the peri-lesion ring alone."""

    _line = staticmethod(TestRingRcTerm._line)

    def test_is_zero_when_the_ring_is_exact(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._line(1.0)

        # Act
        _, components = _only(weight_ring_overshoot=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: the far voxels at 50 are outside the ring.
        assert components.ring_overshoot == pytest.approx(0.0, abs=1e-6)

    def test_charges_the_mean_overshoot_of_the_ring(self) -> None:
        # Arrange: ring predicted at 2.5 against a background of 1.
        prediction, target, seg, body_mask, lesion_map = self._line(2.5)

        # Act
        total, components = _only(weight_ring_overshoot=0.2)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: 1.5 above the target in every ring voxel; the total carries
        # the weight.
        assert components.ring_overshoot == pytest.approx(1.5, abs=1e-6)
        assert float(total) == pytest.approx(0.2 * 1.5, abs=1e-6)

    def test_undershoot_costs_nothing(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._line(0.25)

        _, components = _only(weight_ring_overshoot=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        assert components.ring_overshoot == 0.0

    def test_weighs_a_ring_voxel_by_one_over_the_ring_not_the_tissue(self) -> None:
        """The same overshoot as the false-hotspot term, divided by |R| not |O|."""
        # Arrange: 21 voxels, lesion at 10, ring 7..9 and 11..13 (|R| = 6),
        # |O| = 20. Only voxel 9, next to the lesion, is 6 too high.
        target = [1.0] * 21
        target[10] = 10.0
        prediction = list(target)
        prediction[9] = 7.0
        lesion = [0.0] * 21
        lesion[10] = 3.0
        args = (_vol(prediction), _vol(target), _map([2.0] + [0.0] * 20))
        body_mask = _map([1.0] * 21)

        # Act
        _, components = _only(weight_ring_overshoot=1.0, weight_false_hotspot=1.0)(
            *args, body_mask, lesion_map=_map(lesion)
        )

        # Assert
        assert components.false_hotspot == pytest.approx(6.0 / 20.0, abs=1e-6)
        assert components.ring_overshoot == pytest.approx(6.0 / 6.0, abs=1e-6)

    def test_gradient_reaches_only_overshooting_ring_voxels(self) -> None:
        # Arrange: ring voxels 1..3 at 2.5 (over), 5..7 at 0.5 (under).
        prediction = _vol([50.0, 2.5, 2.5, 2.5, 10.0, 0.5, 0.5, 0.5, 50.0])
        prediction.requires_grad_(True)
        _, target, seg, body_mask, lesion_map = self._line(1.0)

        # Act
        total, _ = _only(weight_ring_overshoot=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )
        total.backward()

        # Assert: d/dpred of (1/|R|) * sum ReLU = 1/6 where over, 0 elsewhere.
        assert prediction.grad is not None
        expected = [0.0, 1 / 6, 1 / 6, 1 / 6, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert prediction.grad.flatten().tolist() == pytest.approx(expected)

    def test_kidneys_and_voxels_outside_the_body_are_not_ring(self) -> None:
        # Arrange: voxel 3 is a kidney (label 1) at 40, voxel 5 lies outside
        # the body at 40; the rest of the ring is predicted at 2.
        target = _vol([1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0])
        prediction = _vol([1.0, 2.0, 2.0, 40.0, 10.0, 40.0, 2.0, 2.0, 1.0])
        seg = _map([2.0] + [0.0] * 8)
        body_mask = _map([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
        lesion_map = _map([0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0])

        # Act
        _, components = _only(weight_ring_overshoot=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: only voxels 1, 2, 6, 7 remain, each 1 above the target.
        assert components.ring_overshoot == pytest.approx(1.0, abs=1e-6)

    def test_pools_the_ring_voxels_of_the_batch(self) -> None:
        # Arrange: sample 0 overshoots its ring by 1.5, sample 1 is exact
        # there; both rings have six voxels.
        over, exact = self._line(2.5), self._line(1.0)
        batch = [torch.cat([a, b]) for a, b in zip(over, exact, strict=True)]

        # Act
        _, components = _only(weight_ring_overshoot=1.0)(
            *batch[:4], lesion_map=batch[4]
        )

        # Assert: (6 * 1.5 + 6 * 0) / 12.
        assert components.ring_overshoot == pytest.approx(0.75, abs=1e-6)

    def test_costs_nothing_without_any_lesion(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._line(2.5)
        loss_fn = _only(weight_ring_overshoot=1.0)

        _, no_lesion = loss_fn(
            prediction, target, seg, body_mask, lesion_map=torch.zeros_like(lesion_map)
        )
        _, no_map = loss_fn(prediction, target, seg, body_mask)

        assert no_lesion.ring_overshoot == 0.0
        assert no_map.ring_overshoot == 0.0


class TestTransportTerm:
    """PVCLoss wiring of the multi-scale transport distance.

    The physics of the distance itself is tested in ``test_transport.py``;
    these tests check what PVCLoss feeds it and does with its value.
    """

    @staticmethod
    def _batch() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Two 24^3 crops: a lesion of 10 in tissue of 1, at 24 h and at 1/10.

        The prediction moves the bright crop's lesion by 2 voxels and deletes
        30 % of the dim crop's activity; the body is the inner 16^3 cube.
        """
        target = torch.ones(2, 1, 24, 24, 24)
        target[:, :, 11:13, 11:13, 11:13] = 10.0
        target[1] *= 0.1
        prediction = target.clone()
        prediction[0, :, 11:13] = 1.0
        prediction[0, :, 13:15, 11:13, 11:13] = 10.0
        prediction[1] *= 0.7
        body_mask = torch.zeros(2, 24, 24, 24)
        body_mask[:, 4:20, 4:20, 4:20] = 1.0
        seg = torch.full((2, 24, 24, 24), 2.0)
        return prediction, target, seg, body_mask

    def test_is_off_by_default(self) -> None:
        prediction, target, seg, body_mask = self._batch()

        _, components = PVCLoss(selected_indices=[2])(
            prediction, target, seg, body_mask
        )

        assert components.transport == 0.0

    def test_the_component_is_the_transport_distance_over_the_body(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._batch()
        expected = transport_loss(prediction, target, body_mask.unsqueeze(1))

        # Act
        total, components = _only(weight_transport=0.5)(
            prediction, target, seg, body_mask
        )

        # Assert: the component is unweighted, the total carries the weight.
        assert components.transport == pytest.approx(float(expected), rel=1e-6)
        assert float(total) == pytest.approx(0.5 * float(expected), rel=1e-6)

    def test_each_crop_weighs_the_same_whatever_its_activity(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._batch()
        loss_fn = _only(weight_transport=1.0)

        # Act
        _, both = loss_fn(prediction, target, seg, body_mask)
        _, bright = loss_fn(prediction[:1], target[:1], seg[:1], body_mask[:1])
        _, dim = loss_fn(prediction[1:], target[1:], seg[1:], body_mask[1:])
        _, dim_at_ten_times = loss_fn(
            10 * prediction[1:], 10 * target[1:], seg[1:], body_mask[1:]
        )

        # Assert: the dim crop costs the same at ten times its activity, and
        # the batch value is the mean of the crops -- not the activity-weighted
        # pool that would let the 24 h crop dominate.
        assert dim.transport == pytest.approx(dim_at_ten_times.transport, rel=1e-5)
        assert both.transport == pytest.approx(
            0.5 * (bright.transport + dim.transport), rel=1e-5
        )

    def test_the_configured_scales_reach_the_term(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._batch()
        config = PVCLossConfig(
            weight_transport=1.0,
            transport_sigmas=[1.0, 3.0],
            transport_total_weight=4.0,
        )
        expected = transport_loss(
            prediction,
            target,
            body_mask.unsqueeze(1),
            sigmas=(1.0, 3.0),
            total_weight=4.0,
        )

        # Act
        loss_fn = PVCLoss.from_config(config)
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert loss_fn.transport_sigmas == (1.0, 3.0)
        assert components.transport == pytest.approx(float(expected), rel=1e-6)

    def test_rejects_non_positive_scales_in_the_config(self) -> None:
        with pytest.raises(ValueError, match="transport_sigmas"):
            PVCLossConfig(transport_sigmas=[1.0, 0.0])

    def test_the_composite_breakdown_reports_it(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._batch()
        config = LossConfig(
            pvc_weight=1.0,
            dice_weight=0.0,
            pvc=PVCLossConfig(
                weight_l1_body=0.0, weight_l1_other=0.0, weight_transport=1.0
            ),
        )

        # Act
        total, breakdown = CompositeLoss(config)(prediction, target, seg, body_mask)

        # Assert
        assert breakdown["loss_transport"] == pytest.approx(float(total), rel=1e-6)


class TestLesionBalanceTerm:
    """PVCLoss wiring of the per-lesion count balance.

    The physics of the term is tested in ``test_lesion_balance.py``; these
    tests check what PVCLoss feeds it and does with its value.
    """

    @staticmethod
    def _batch() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Two 20^3 crops, each with one 27-voxel lesion of 10 in tissue of 1.

        Crop 0 holds 30 % of its lesion's counts too many in the lesion; crop 1
        has 10 % of them too few in its ring. The lesion map is padded by two
        voxels in each direction to check it is cropped to the prediction.
        """
        target = torch.ones(2, 1, 20, 20, 20)
        target[:, :, 8:11, 8:11, 8:11] = 10.0
        lesion_map = torch.zeros(2, 1, 20, 20, 20)
        lesion_map[:, :, 8:11, 8:11, 8:11] = 3.0
        mass = 27 * 10.0
        prediction = target.clone()
        prediction[0, :, 8:11, 8:11, 8:11] += 0.3 * mass / 27
        ring = peri_lesion_ring(lesion_map, torch.ones_like(lesion_map), 3)
        prediction[1][ring[1]] -= 0.1 * mass / int(ring[1].sum())
        seg = torch.full((2, 20, 20, 20), 2.0)
        body_mask = torch.ones(2, 20, 20, 20)
        return prediction, target, seg, body_mask, lesion_map

    def test_is_off_by_default(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._batch()

        _, components = PVCLoss(selected_indices=[2])(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        assert components.lesion_balance == 0.0

    def test_the_component_is_the_mean_relative_imbalance_of_the_lesions(
        self,
    ) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._batch()

        # Act
        total, components = _only(weight_lesion_balance=0.4)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert: crop 0 is 30 % off, crop 1 is 10 % off; smooth L1 with the
        # default beta of 0.05 is |x| - beta / 2 for both. The component is
        # unweighted, the total carries the weight.
        expected = (0.30 - 0.025 + 0.10 - 0.025) / 2
        assert components.lesion_balance == pytest.approx(expected, rel=1e-4)
        assert float(total) == pytest.approx(0.4 * expected, rel=1e-4)

    def test_the_component_is_the_lesion_balance_function(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._batch()
        expected = lesion_balance_loss(
            prediction, target, lesion_map, body_mask.unsqueeze(1)
        )

        _, components = _only(weight_lesion_balance=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        assert components.lesion_balance == pytest.approx(float(expected), rel=1e-6)

    def test_costs_nothing_without_a_lesion_map_or_lesions(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._batch()
        loss_fn = _only(weight_lesion_balance=1.0)

        _, no_map = loss_fn(prediction, target, seg, body_mask)
        _, no_lesion = loss_fn(
            prediction, target, seg, body_mask, lesion_map=torch.zeros_like(lesion_map)
        )

        assert no_map.lesion_balance == 0.0
        assert no_lesion.lesion_balance == 0.0

    def test_the_ring_width_is_ring_steps(self) -> None:
        # Arrange: 20 counts too many at city-block distance 3 from the lesion.
        prediction, target, seg, body_mask, lesion_map = self._batch()
        prediction = target.clone()
        prediction[0, 0, 8, 8, 13] += 270.0
        narrow = _only(weight_lesion_balance=1.0)
        narrow.ring_steps = 2

        # Act
        _, wide = _only(weight_lesion_balance=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )
        _, narrowed = narrow(prediction, target, seg, body_mask, lesion_map=lesion_map)

        # Assert: inside the 3-step ring (crop 0 is 100 % off, crop 1 exact),
        # outside the 2-step one.
        assert wide.lesion_balance == pytest.approx((1.0 - 0.025) / 2, rel=1e-4)
        assert narrowed.lesion_balance == 0.0

    def test_the_gradient_reaches_the_prediction(self) -> None:
        prediction, target, seg, body_mask, lesion_map = self._batch()
        prediction.requires_grad_(True)

        total, _ = _only(weight_lesion_balance=1.0)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )
        total.backward()

        assert prediction.grad is not None
        assert float(prediction.grad.abs().sum()) > 0.0

    def test_the_composite_breakdown_reports_it(self) -> None:
        # Arrange
        prediction, target, seg, body_mask, lesion_map = self._batch()
        config = LossConfig(
            pvc_weight=1.0,
            dice_weight=0.0,
            pvc=PVCLossConfig(
                weight_l1_body=0.0, weight_l1_other=0.0, weight_lesion_balance=1.0
            ),
        )

        # Act
        total, breakdown = CompositeLoss(config)(
            prediction, target, seg, body_mask, lesion_map=lesion_map
        )

        # Assert
        assert breakdown["loss_lesion_balance"] == pytest.approx(float(total), rel=1e-6)

    def test_the_config_rejects_a_negative_weight(self) -> None:
        with pytest.raises(ValueError, match="weight_lesion_balance"):
            PVCLossConfig(weight_lesion_balance=-1.0)


class TestFocalFrequencyTerm:
    """Focus-weighted squared distance between orthonormal 3D spectra."""

    @staticmethod
    def _pair() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        torch.manual_seed(0)
        target = torch.rand(2, 1, 6, 5, 4)
        prediction = target + 0.3 * torch.randn_like(target)
        seg = torch.full((2, 6, 5, 4), 2.0)
        body_mask = torch.ones(2, 6, 5, 4)
        return prediction, target, seg, body_mask

    def test_without_focusing_it_is_the_patch_mse(self) -> None:
        """alpha = 0: every frequency weighs 1, and Parseval gives the MSE."""
        # Arrange
        prediction, target, seg, body_mask = self._pair()
        loss_fn = _only(weight_focal_frequency=1.0)
        loss_fn.focal_frequency_alpha = 0.0

        # Act
        _, components = loss_fn(prediction, target, seg, body_mask)

        # Assert
        mse = float((prediction - target).square().mean())
        assert components.focal_frequency == pytest.approx(mse, rel=1e-4)

    def test_focusing_only_down_weights(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._pair()

        # Act
        _, focused = _only(weight_focal_frequency=1.0)(
            prediction, target, seg, body_mask
        )

        # Assert: weights live in [0, 1], so the focal loss cannot exceed MSE.
        mse = float((prediction - target).square().mean())
        assert 0.0 < focused.focal_frequency < mse

    def test_is_zero_for_a_perfect_prediction(self) -> None:
        # Arrange
        _, target, seg, body_mask = self._pair()

        # Act
        total, components = _only(weight_focal_frequency=1.0)(
            target.clone(), target, seg, body_mask
        )

        # Assert: 0/0 focus weights must not turn into NaN.
        assert components.focal_frequency == 0.0
        assert torch.isfinite(total)

    def test_accepts_half_precision_activations(self) -> None:
        """torch.fft rejects bf16; the loss sees bf16 under autocast training."""
        # Arrange
        prediction, target, seg, body_mask = self._pair()

        # Act
        total, components = _only(weight_focal_frequency=1.0)(
            prediction.to(torch.bfloat16), target, seg, body_mask
        )

        # Assert
        assert torch.isfinite(total)
        assert components.focal_frequency > 0.0


class TestSoftDiceLossMath:
    """Soft Dice on scale-normalized volumes."""

    def test_partial_overlap_value(self) -> None:
        # Arrange: prediction covers two voxels, target one of them.
        prediction = _vol([1.0, 1.0, 0.0, 0.0])
        target = _vol([1.0, 0.0, 0.0, 0.0])

        # Act
        loss = SoftDiceLoss()(prediction, target)

        # Assert: 1 - 2*1 / (2 + 1) = 1/3.
        assert loss.item() == pytest.approx(1.0 / 3.0, abs=1e-5)

    def test_identical_volumes_are_zero(self) -> None:
        target = _vol([1.0, 4.0, 0.0, 2.0])

        assert SoftDiceLoss()(target, target).item() == pytest.approx(0.0, abs=1e-6)

    def test_scaling_both_volumes_leaves_the_loss_alone(self) -> None:
        """Normalising by the joint max is what makes the term scale-invariant."""
        # Arrange
        prediction = _vol([1.0, 1.0, 0.0, 0.0])
        target = _vol([1.0, 0.0, 0.0, 0.0])

        # Act
        plain = SoftDiceLoss()(prediction, target)
        scaled = SoftDiceLoss()(prediction * 7.0, target * 7.0)

        # Assert
        assert scaled.item() == pytest.approx(plain.item(), abs=1e-5)

    def test_scaling_only_the_prediction_changes_the_loss(self) -> None:
        """The joint max is shared, so a magnitude error is still visible."""
        # Arrange
        prediction = _vol([1.0, 1.0, 0.0, 0.0])
        target = _vol([1.0, 0.0, 0.0, 0.0])

        # Act: with pred doubled the joint max is 2, so the normalized volumes
        # become [1, 1, 0, 0] and [0.5, 0, 0, 0] -> 1 - 1 / 2.25.
        loss = SoftDiceLoss()(prediction * 2.0, target)

        # Assert
        assert loss.item() == pytest.approx(1.0 - 1.0 / 2.25, abs=1e-5)

    def test_is_a_normalised_squared_error_not_an_overlap(self) -> None:
        """Up to eps the loss IS ||p-t||^2 / (||p||^2 + ||t||^2)."""
        # Arrange
        prediction = torch.rand(2, 1, 6, 6, 6)
        target = torch.rand(2, 1, 6, 6, 6)

        # Act
        loss = SoftDiceLoss()(prediction, target)

        # Assert
        expected = (prediction - target).pow(2).sum() / (
            prediction.pow(2).sum() + target.pow(2).sum()
        )
        assert loss.item() == pytest.approx(expected.item(), rel=1e-5)

    @pytest.mark.parametrize("factor", [0.25, 0.5, 2.0, 4.0])
    def test_scale_penalty_is_log_symmetric(self, factor: float) -> None:
        """Under- and over-recovery by the same ratio must cost the same."""
        # Arrange
        target = torch.rand(1, 1, 6, 6, 6) + 0.5

        # Act
        under = SoftDiceLoss()(target * factor, target)
        over = SoftDiceLoss()(target / factor, target)

        # Assert: L(c) = (c-1)^2/(c^2+1), which satisfies L(1/c) = L(c).
        closed_form = (factor - 1.0) ** 2 / (factor**2 + 1.0)
        assert under.item() == pytest.approx(over.item(), rel=1e-5)
        assert under.item() == pytest.approx(closed_form, rel=1e-5)

    def test_scale_penalty_is_minimal_at_unit_recovery(self) -> None:
        """Perfect scaling must beat both under- and over-shooting."""
        # Arrange
        target = torch.rand(1, 1, 6, 6, 6) + 0.5
        loss = SoftDiceLoss()

        # Act / Assert
        assert loss(target, target).item() < loss(target * 0.8, target).item()
        assert loss(target, target).item() < loss(target * 1.2, target).item()

    def test_default_reduction_is_batch(self) -> None:
        """Every run before the option existed used the pooled reduction."""
        assert SoftDiceLoss().reduction == "batch"

    def test_per_sample_weights_cold_and_hot_samples_equally(self) -> None:
        """A faint sample must not be drowned out by a hot one in the batch.

        Both samples are wrong by a fixed *relative* factor, so a per-sample
        reduction scores them on their own terms while the pooled reduction is
        dominated by whichever sample carries more activity.
        """
        # Arrange: same relative errors, 100x apart in magnitude.
        cold = torch.rand(1, 1, 6, 6, 6) + 0.5
        hot = cold * 100.0
        target = torch.cat([cold, hot], dim=0)
        prediction = torch.cat([cold * 0.5, hot * 0.9], dim=0)
        cold_alone = SoftDiceLoss()(cold * 0.5, cold).item()
        hot_alone = SoftDiceLoss()(hot * 0.9, hot).item()

        # Act
        per_sample = SoftDiceLoss(reduction="per_sample")(prediction, target)
        pooled = SoftDiceLoss(reduction="batch")(prediction, target)

        # Assert
        assert per_sample.item() == pytest.approx(
            0.5 * (cold_alone + hot_alone), rel=1e-4
        )
        assert abs(pooled.item() - hot_alone) < abs(pooled.item() - cold_alone)

    def test_per_sample_matches_batch_for_a_single_element(self) -> None:
        """With B=1 the two reductions must agree."""
        # Arrange
        prediction = torch.rand(1, 1, 6, 6, 6)
        target = torch.rand(1, 1, 6, 6, 6)

        # Act / Assert
        assert SoftDiceLoss(reduction="per_sample")(
            prediction, target
        ).item() == pytest.approx(
            SoftDiceLoss(reduction="batch")(prediction, target).item(), rel=1e-5
        )

    def test_per_sample_skips_samples_without_a_region(self) -> None:
        """An empty-region sample is dropped, not averaged in as a zero."""
        # Arrange: only sample 0 carries a lesion.
        prediction = torch.rand(2, 1, 8, 8, 8)
        target = torch.rand(2, 1, 8, 8, 8)
        lesion_map = torch.zeros(2, 8, 8, 8, dtype=torch.long)
        lesion_map[0, 2:5, 2:5, 2:5] = 3

        # Act
        both = SoftDiceLoss(reduction="per_sample")(
            prediction, target, lesion_map=lesion_map
        )
        first_only = SoftDiceLoss(reduction="per_sample")(
            prediction[:1], target[:1], lesion_map=lesion_map[:1]
        )

        # Assert
        assert both.item() == pytest.approx(first_only.item(), rel=1e-5)

    def test_per_sample_all_regions_empty_returns_zero(self) -> None:
        """No sample carries a region -> 0, same as the pooled reduction."""
        # Arrange
        prediction = torch.rand(2, 1, 8, 8, 8)
        target = torch.rand(2, 1, 8, 8, 8)
        lesion_map = torch.zeros(2, 8, 8, 8, dtype=torch.long)

        # Act
        loss = SoftDiceLoss(reduction="per_sample")(
            prediction, target, lesion_map=lesion_map
        )

        # Assert
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_lesion_map_ignores_disagreement_outside_the_region(self) -> None:
        # Arrange: the prediction matches the target on the two kidney voxels
        # and is wrong on the two background voxels.
        prediction = _vol([1.0, 1.0, 1.0, 1.0])
        target = _vol([1.0, 1.0, 0.0, 0.0])
        lesion_map = _map([1.0, 2.0, 0.0, 0.0])

        # Act
        restricted = SoftDiceLoss()(prediction, target, lesion_map=lesion_map)
        whole_volume = SoftDiceLoss()(prediction, target)

        # Assert
        assert restricted.item() == pytest.approx(0.0, abs=1e-5)
        assert whole_volume.item() > 0.1


class TestCompositeLossMath:
    """Weighted sum of the PVC and Dice objectives."""

    @staticmethod
    def _case() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        prediction = _vol([1.0, 1.0, 0.0, 0.0])
        target = _vol([1.0, 0.0, 0.0, 0.0])
        seg = _map([2.0, 0.0, 0.0, 0.0])
        body_mask = _map([1.0, 1.0, 1.0, 1.0])
        return prediction, target, seg, body_mask

    @staticmethod
    def _config(pvc_weight: float, dice_weight: float) -> LossConfig:
        return LossConfig(
            pvc_weight=pvc_weight,
            dice_weight=dice_weight,
            pvc=PVCLossConfig(
                weight_l1_body=1.0,
                weight_l1_other=0.0,
                weight_boundary_rmse=0.0,
                selected_indices=[2],
            ),
        )

    def test_dice_reduction_defaults_to_batch(self) -> None:
        """Existing configs must keep the pooled reduction they trained with."""
        assert LossConfig().dice_reduction == "batch"
        assert CompositeLoss(LossConfig())._dice.reduction == "batch"

    def test_dice_reduction_reaches_the_dice_term(self) -> None:
        """losses.dice_reduction must be forwarded, not silently ignored."""
        config = LossConfig(dice_weight=1.0, dice_reduction="per_sample")
        assert CompositeLoss(config)._dice.reduction == "per_sample"

    def test_total_is_the_weighted_sum_of_the_raw_terms(self) -> None:
        # Arrange: PVC is body L1 only -- one voxel off by 1 over 4 -> 0.25.
        # Dice on the same volumes is 1/3 (see TestSoftDiceLossMath).
        prediction, target, seg, body_mask = self._case()
        loss_fn = CompositeLoss(self._config(pvc_weight=2.0, dice_weight=3.0))

        # Act
        total, breakdown = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert breakdown["loss_pvc_raw"] == pytest.approx(0.25, abs=1e-5)
        assert breakdown["loss_dice_raw"] == pytest.approx(1.0 / 3.0, abs=1e-5)
        assert total.item() == pytest.approx(2.0 * 0.25 + 3.0 / 3.0, abs=1e-5)
        assert breakdown["loss_total"] == pytest.approx(total.item(), abs=1e-6)

    def test_breakdown_reports_weighted_and_raw_side_by_side(self) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = CompositeLoss(self._config(pvc_weight=2.0, dice_weight=3.0))

        # Act
        _, breakdown = loss_fn(prediction, target, seg, body_mask)

        # Assert
        assert breakdown["loss_pvc_weighted"] == pytest.approx(
            2.0 * breakdown["loss_pvc_raw"], abs=1e-6
        )
        assert breakdown["loss_dice_weighted"] == pytest.approx(
            3.0 * breakdown["loss_dice_raw"], abs=1e-6
        )

    def test_pvc_subtotal_does_not_shadow_the_composite_total(self) -> None:
        """Regression: ``LossComponents`` also names its subtotal ``loss_total``.

        Merging the PVC components into the breakdown used to overwrite the
        composite ``loss_total`` with the PVC subtotal, so ``val/loss_total`` --
        what the trainer early-stops on -- reported the unweighted PVC loss and
        ignored the Dice term entirely. The subtotal now has its own key.
        """
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = CompositeLoss(self._config(pvc_weight=2.0, dice_weight=3.0))

        # Act
        _, breakdown = loss_fn(prediction, target, seg, body_mask)

        # Assert: 2 * 0.25 + 3 * (1/3) = 1.5, against a PVC subtotal of 0.25.
        assert breakdown["loss_total"] == pytest.approx(1.5, abs=1e-5)
        assert breakdown["loss_pvc_total"] == pytest.approx(0.25, abs=1e-5)

    def test_component_keys_are_the_same_whether_pvc_runs_or_not(self) -> None:
        """A disabled PVC side must not make metric columns disappear."""
        # Arrange
        prediction, target, seg, body_mask = self._case()

        # Act
        _, enabled = CompositeLoss(self._config(1.0, 1.0))(
            prediction, target, seg, body_mask
        )
        _, disabled = CompositeLoss(self._config(0.0, 1.0))(
            prediction, target, seg, body_mask
        )

        # Assert
        assert set(enabled) == set(disabled)
        assert disabled["loss_pvc_total"] == 0.0

    @pytest.mark.parametrize(
        ("pvc_weight", "dice_weight"),
        [(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)],
    )
    def test_disabled_side_contributes_nothing(
        self, pvc_weight: float, dice_weight: float
    ) -> None:
        # Arrange
        prediction, target, seg, body_mask = self._case()
        loss_fn = CompositeLoss(self._config(pvc_weight, dice_weight))

        # Act
        total, _ = loss_fn(prediction, target, seg, body_mask)

        # Assert
        expected = pvc_weight * 0.25 + dice_weight / 3.0
        assert total.item() == pytest.approx(expected, abs=1e-5)


class TestRegionNormalisedBodyTerms:
    """Finding N10: the body L1/L2 denominator is the region, not the patch."""

    @staticmethod
    def _half_body_batch() -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        pred = torch.zeros(1, 1, 4, 4, 4)
        target = torch.ones(1, 1, 4, 4, 4)  # |error| = 1 everywhere
        body = torch.zeros(1, 4, 4, 4)
        body[:, :2] = 1.0  # exactly half the patch is body
        seg = torch.ones(1, 4, 4, 4, dtype=torch.long)
        return pred, target, seg, body

    def test_region_mean_is_independent_of_body_fraction(self) -> None:
        from spectro_nn.core.losses.pvc import PVCLoss

        pred, target, seg, body = self._half_body_batch()
        loss = PVCLoss(
            weight_l1_body=1.0, weight_l1_other=1.0, region_normalized_l1=True
        )
        _total, parts = loss(pred, target, seg, body)
        # Per-voxel error is 1 inside the body and 1 outside it.
        assert parts.l1_body == pytest.approx(1.0)
        assert parts.l1_other == pytest.approx(1.0)

    def test_legacy_denominator_dilutes_by_body_fraction(self) -> None:
        from spectro_nn.core.losses.pvc import PVCLoss

        pred, target, seg, body = self._half_body_batch()
        loss = PVCLoss(
            weight_l1_body=1.0, weight_l1_other=1.0, region_normalized_l1=False
        )
        _total, parts = loss(pred, target, seg, body)
        assert parts.l1_body == pytest.approx(0.5)
        assert parts.l1_other == pytest.approx(0.5)

    def test_l2_terms_share_the_denominator(self) -> None:
        from spectro_nn.core.losses.pvc import PVCLoss

        pred, target, seg, body = self._half_body_batch()
        loss = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_l2_body=1.0,
            weight_l2_other=1.0,
            region_normalized_l1=True,
        )
        _total, parts = loss(pred, target, seg, body)
        assert parts.l2_body == pytest.approx(1.0)
        assert parts.l2_other == pytest.approx(1.0)

    def test_empty_region_contributes_zero(self) -> None:
        from spectro_nn.core.losses.pvc import PVCLoss

        pred, target, seg, body = self._half_body_batch()
        body[:] = 1.0  # no outside-body voxels at all
        loss = PVCLoss(
            weight_l1_body=1.0, weight_l1_other=1.0, region_normalized_l1=True
        )
        _total, parts = loss(pred, target, seg, body)
        assert parts.l1_other == pytest.approx(0.0)

    def test_config_default_is_region_normalised(self) -> None:
        from spectro_nn.config.experiment import PVCLossConfig
        from spectro_nn.core.losses.pvc import PVCLoss

        assert PVCLossConfig().region_normalized_l1 is True
        assert PVCLoss.from_config(PVCLossConfig()).region_normalized_l1 is True
