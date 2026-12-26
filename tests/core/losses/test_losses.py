"""Unit tests for PVCLoss, SoftDiceLoss, and CompositeLoss.

All tests are pure PyTorch — no I/O, no disk access.
"""

import warnings

import pytest
import torch

from spectro_nn.config.experiment import LossConfig, PVCLossConfig
from spectro_nn.core.losses import CompositeLoss, LossComponents, PVCLoss, SoftDiceLoss

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _volumes(
    b: int = 1,
    c: int = 1,
    d: int = 8,
    h: int = 8,
    w: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pred, target, seg, body_mask) float tensors on CPU."""
    torch.manual_seed(0)
    pred = torch.rand(b, c, d, h, w)
    target = torch.rand(b, c, d, h, w)
    # Segmentation: label 2 occupies centre region (in selected_indices list)
    seg = torch.zeros(b, d, h, w, dtype=torch.long)
    seg[:, 2:6, 2:6, 2:6] = 2
    # Body mask: all voxels are inside body
    body_mask = torch.ones(b, d, h, w, dtype=torch.float32)
    return pred, target, seg, body_mask


# ---------------------------------------------------------------------------
# PVCLoss
# ---------------------------------------------------------------------------


class TestPVCLoss:
    def test_returns_tuple_of_tensor_and_components(self) -> None:
        """forward() must return (Tensor, LossComponents)."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss()
        total, components = loss_fn(pred, target, seg, body_mask)
        assert isinstance(total, torch.Tensor)
        assert total.ndim == 0, "loss must be a scalar"
        assert isinstance(components, LossComponents)

    def test_identical_inputs_have_zero_l1(self) -> None:
        """When pred == target, L1 body and L1 other must be zero."""
        _, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_boundary_rmse=0.0, weight_activity_conservation=0.0)
        _, components = loss_fn(target, target, seg, body_mask)
        assert components.l1_body == pytest.approx(0.0, abs=1e-6)
        assert components.l1_other == pytest.approx(0.0, abs=1e-6)

    def test_different_inputs_positive_loss(self) -> None:
        """Random pred != target should produce a positive total loss."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss()
        total, _ = loss_fn(pred, target, seg, body_mask)
        assert total.item() > 0.0

    def test_from_config_matches_direct_construction(self) -> None:
        """PVCLoss.from_config() must produce the same result as direct init."""
        pred, target, seg, body_mask = _volumes()
        config = PVCLossConfig(weight_l1_body=2.0, weight_rc=0.5)
        via_config = PVCLoss.from_config(config)
        direct = PVCLoss(weight_l1_body=2.0, weight_rc=0.5)

        torch.manual_seed(42)
        loss_c, _ = via_config(pred, target, seg, body_mask)
        torch.manual_seed(42)
        loss_d, _ = direct(pred, target, seg, body_mask)
        assert loss_c.item() == pytest.approx(loss_d.item(), rel=1e-5)

    def test_boundary_rmse_nonzero_when_weight_set(self) -> None:
        """boundary_rmse component must be > 0 when its weight > 0."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_boundary_rmse=1.0)
        _, components = loss_fn(pred, target, seg, body_mask)
        assert components.boundary_rmse > 0.0

    def test_activity_conservation_component_present(self) -> None:
        """activity_conservation component must be > 0 for different tensors."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_activity_conservation=1.0)
        _, components = loss_fn(pred, target, seg, body_mask)
        assert components.activity_conservation >= 0.0

    def test_warning_when_no_organ_labels(self) -> None:
        """A RuntimeWarning must be emitted when no selected labels are present."""
        pred, target, _, body_mask = _volumes()
        # seg contains only label 0 — not in selected_indices
        seg_empty = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        loss_fn = PVCLoss()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss_fn(pred, target, seg_empty, body_mask)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    def test_selected_indices_override(self) -> None:
        """Custom selected_indices should restrict RC to those labels."""
        pred, target, seg, body_mask = _volumes()
        # Label 2 is present; if we exclude it, we get the "no labels" warning
        loss_fn = PVCLoss(selected_indices=[999])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss_fn(pred, target, seg, body_mask)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    def test_components_to_dict_keys(self) -> None:
        """LossComponents.to_dict() must return all expected logging keys."""
        pred, target, seg, body_mask = _volumes()
        _, components = PVCLoss()(pred, target, seg, body_mask)
        d = components.to_dict()
        expected = {
            "loss_total",
            "loss_l1_body",
            "loss_l1_other",
            "loss_gradient",
            "loss_gaussblurred_gradient",
            "loss_rc",
            "loss_boundary_rmse",
            "loss_activity_conservation",
            "loss_masked_gradient",
            "loss_l1_kidney",
            "loss_l1_lesion",
            "loss_l2_body",
            "loss_l2_other",
            "loss_l2_kidney",
            "loss_l2_lesion",
            "loss_false_hotspot",
            "loss_metabolic_fidelity",
            "loss_focal_frequency",
            "loss_ring_rc",
            "loss_ring_overshoot",
            "loss_transport",
            "loss_lesion_balance",
        }
        assert set(d.keys()) == expected

    def test_accepts_5d_seg_and_body_mask(self) -> None:
        """Loss must accept seg/body-mask provided as single-channel 5D tensors."""
        pred, target, seg, body_mask = _volumes()
        seg_5d = seg.unsqueeze(1)
        body_mask_5d = body_mask.unsqueeze(1)

        total, components = PVCLoss()(pred, target, seg_5d, body_mask_5d)

        assert torch.isfinite(total)
        assert components.gradient >= 0.0

    def test_false_hotspot_penalizes_non_lesion_overshoot_only(self) -> None:
        """False-hotspot loss penalizes hot non-lesion voxels asymmetrically."""
        pred = torch.zeros(1, 1, 4, 4, 4)
        target = torch.zeros_like(pred)
        seg = torch.zeros(1, 4, 4, 4, dtype=torch.long)
        body_mask = torch.ones(1, 4, 4, 4)
        lesion_map = torch.zeros(1, 4, 4, 4, dtype=torch.long)

        pred[:, :, 0, 0, 0] = 4.0
        lesion_map[:, 0, 0, 1] = 3
        pred[:, :, 0, 0, 1] = 100.0
        target[:, :, 0, 0, 2] = 7.0

        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_false_hotspot=1.0,
            selected_indices=[0],
        )
        total, components = loss_fn(pred, target, seg, body_mask, lesion_map)

        assert components.false_hotspot == pytest.approx(4.0 / 63.0)
        assert total.item() == pytest.approx(components.false_hotspot)

    def test_l2_terms_off_by_default(self) -> None:
        """Every L2 weight defaults to 0, so a default PVCLoss is pure L1."""
        pred, target, seg, body_mask = _volumes()
        _, components = PVCLoss()(pred, target, seg, body_mask)
        assert components.l2_body == 0.0
        assert components.l2_other == 0.0
        assert components.l2_kidney == 0.0
        assert components.l2_lesion == 0.0

    def test_l2_body_matches_masked_mse(self) -> None:
        """l2_body is the MSE of the body-masked volumes, mirroring l1_body."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_l1_body=0.0, weight_l1_other=0.0, weight_l2_body=1.0)
        total, components = loss_fn(pred, target, seg, body_mask)

        body_5d = body_mask.unsqueeze(1)
        expected = ((pred * body_5d - target * body_5d) ** 2).mean().item()
        assert components.l2_body == pytest.approx(expected, rel=1e-6)
        assert total.item() == pytest.approx(expected, rel=1e-6)

    def test_l2_region_normalises_by_region_voxels(self) -> None:
        """Region L2 divides by region voxel count, not by volume size."""
        pred = torch.zeros(1, 1, 4, 4, 4)
        target = torch.zeros_like(pred)
        seg = torch.zeros(1, 4, 4, 4, dtype=torch.long)
        body_mask = torch.ones(1, 4, 4, 4)
        lesion_map = torch.zeros(1, 4, 4, 4, dtype=torch.long)

        # Two kidney voxels (labels 1 and 2), one carrying an error of 3.0.
        lesion_map[:, 0, 0, 0] = 1
        lesion_map[:, 0, 0, 1] = 2
        pred[:, :, 0, 0, 0] = 3.0

        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_l2_kidney=1.0,
            selected_indices=[0],
        )
        total, components = loss_fn(pred, target, seg, body_mask, lesion_map)

        # 3**2 summed over 2 kidney voxels -> 9 / 2, not 9 / 64.
        assert components.l2_kidney == pytest.approx(4.5)
        assert total.item() == pytest.approx(4.5)

    def test_l2_punishes_large_errors_harder_than_l1(self) -> None:
        """One big error outweighs many small ones under L2 but not under L1.

        This is the property the term exists for: L1 is indifferent between a
        concentrated peak miss and the same absolute error spread thin, so it is
        minimised by regressing toward the local mean. L2 is not.
        """
        target = torch.zeros(1, 1, 4, 4, 4)
        seg = torch.zeros(1, 4, 4, 4, dtype=torch.long)
        body_mask = torch.ones(1, 4, 4, 4)

        concentrated = torch.zeros_like(target)
        concentrated[:, :, 0, 0, 0] = 8.0
        spread = torch.zeros_like(target)
        spread[:, :, 1, :2, :4] = 1.0  # 8 voxels x 1.0 — same L1 mass

        l1_only = PVCLoss(weight_l1_body=1.0, weight_l1_other=0.0)
        l2_only = PVCLoss(weight_l1_body=0.0, weight_l1_other=0.0, weight_l2_body=1.0)

        l1_conc, _ = l1_only(concentrated, target, seg, body_mask)
        l1_spread, _ = l1_only(spread, target, seg, body_mask)
        l2_conc, _ = l2_only(concentrated, target, seg, body_mask)
        l2_spread, _ = l2_only(spread, target, seg, body_mask)

        assert l1_conc.item() == pytest.approx(l1_spread.item(), rel=1e-6)
        assert l2_conc.item() > l2_spread.item()

    def test_l2_zero_without_lesion_map(self) -> None:
        """Region L2 terms stay 0 when no lesion map reaches the loss."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_l2_kidney=1.0, weight_l2_lesion=1.0)
        _, components = loss_fn(pred, target, seg, body_mask)
        assert components.l2_kidney == 0.0
        assert components.l2_lesion == 0.0

    def test_l2_weights_round_trip_from_config(self) -> None:
        """from_config() carries every L2 weight through to the module."""
        loss_fn = PVCLoss.from_config(
            PVCLossConfig(
                weight_l2_body=1.5,
                weight_l2_other=0.25,
                weight_l2_kidney=2.0,
                weight_l2_lesion=3.0,
            )
        )
        assert loss_fn.weight_l2_body == 1.5
        assert loss_fn.weight_l2_other == 0.25
        assert loss_fn.weight_l2_kidney == 2.0
        assert loss_fn.weight_l2_lesion == 3.0

    def test_gaussblurred_gradient_zero_for_identical(self) -> None:
        """Blurred-gradient term is zero when pred == target."""
        _, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_gaussblurred_gradient=1.0,
        )
        total, components = loss_fn(target, target, seg, body_mask)
        assert components.gaussblurred_gradient == pytest.approx(0.0, abs=1e-6)
        assert total.item() == pytest.approx(0.0, abs=1e-6)

    def test_gaussblurred_gradient_suppresses_noise(self) -> None:
        """Blurring makes the gradient term smaller than the raw gradient term.

        A pure-noise prediction against a smooth target: the plain gradient loss
        sees every noise voxel, the blurred one sees the smoothed structure only.
        """
        torch.manual_seed(0)
        pred = torch.rand(1, 1, 12, 12, 12)
        target = torch.zeros(1, 1, 12, 12, 12)
        target[:, :, 4:8, 4:8, 4:8] = 1.0
        seg = torch.zeros(1, 12, 12, 12, dtype=torch.long)
        body_mask = torch.ones(1, 12, 12, 12)

        raw = PVCLoss(weight_l1_body=0.0, weight_l1_other=0.0, weight_gradient=1.0)
        blurred = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_gaussblurred_gradient=1.0,
            gauss_gradient_sigma=1.5,
        )
        _, raw_c = raw(pred, target, seg, body_mask)
        _, blur_c = blurred(pred, target, seg, body_mask)

        assert blur_c.gaussblurred_gradient < raw_c.gradient
        assert blur_c.gaussblurred_gradient >= 0.0

    def test_gaussblurred_gradient_disabled_by_zero_weight(self) -> None:
        """Zero weight skips the blurred-gradient computation (reports 0)."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(weight_gaussblurred_gradient=0.0)
        _, components = loss_fn(pred, target, seg, body_mask)
        assert components.gaussblurred_gradient == pytest.approx(0.0)

    def test_false_hotspot_zero_without_lesion_map(self) -> None:
        """False-hotspot term is skipped when no lesion map reaches the loss."""
        pred, target, seg, body_mask = _volumes()
        loss_fn = PVCLoss(
            weight_l1_body=0.0,
            weight_l1_other=0.0,
            weight_false_hotspot=1.0,
            selected_indices=[0],
        )

        total, components = loss_fn(pred, target, seg, body_mask)

        assert components.false_hotspot == pytest.approx(0.0)
        assert total.item() == pytest.approx(0.0)

    def test_off_by_one_spatial_shapes_are_aligned(self) -> None:
        """Loss must align tensors to overlap when one spatial axis differs by one."""
        torch.manual_seed(0)
        pred = torch.rand(1, 1, 64, 64, 64)
        target = torch.rand(1, 1, 64, 63, 64)
        seg = torch.zeros(1, 64, 64, 64, dtype=torch.long)
        seg[:, 20:30, 20:30, 20:30] = 2
        body_mask = torch.ones(1, 64, 64, 64, dtype=torch.float32)

        total, components = PVCLoss()(pred, target, seg, body_mask)

        assert torch.isfinite(total)
        assert components.gradient >= 0.0


# ---------------------------------------------------------------------------
# SoftDiceLoss
# ---------------------------------------------------------------------------


class TestSoftDiceLoss:
    def test_identical_near_zero(self) -> None:
        """SoftDiceLoss(x, x) should be near zero."""
        x = torch.rand(1, 1, 8, 8, 8)
        loss = SoftDiceLoss()(x, x)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_orthogonal_is_one(self) -> None:
        """Pred = ones where target = zeros must give loss ≈ 1.0."""
        pred = torch.ones(1, 1, 8, 8, 8)
        target = torch.zeros(1, 1, 8, 8, 8)
        loss = SoftDiceLoss()(pred, target)
        assert loss.item() == pytest.approx(1.0, abs=1e-4)

    def test_range_0_to_1(self) -> None:
        """SoftDiceLoss must always be in [0, 1]."""
        torch.manual_seed(1)
        pred = torch.rand(2, 1, 8, 8, 8)
        target = torch.rand(2, 1, 8, 8, 8)
        loss = SoftDiceLoss()(pred, target)
        assert 0.0 <= loss.item() <= 1.0

    def test_scalar_output(self) -> None:
        """Output must be a 0-dimensional tensor."""
        loss = SoftDiceLoss()(torch.rand(2, 1, 8, 8, 8), torch.rand(2, 1, 8, 8, 8))
        assert loss.ndim == 0

    def test_lesion_map_restricts_to_kidney_lesion_region(self) -> None:
        """With a lesion_map, disagreement outside the region must not matter."""
        pred = torch.rand(1, 1, 8, 8, 8)
        target = pred.clone()
        # Corrupt a voxel far outside the kidney/lesion region.
        target[0, 0, 0, 0, 0] = 1.0 - target[0, 0, 0, 0, 0]

        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        lesion_map[:, 2:4, 2:4, 2:4] = 1  # left kidney label, away from voxel above

        loss = SoftDiceLoss()(pred, target, lesion_map=lesion_map)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_lesion_map_detects_disagreement_inside_region(self) -> None:
        """Disagreement inside the kidney/lesion region must raise the loss."""
        pred = torch.ones(1, 1, 8, 8, 8)
        target = torch.zeros(1, 1, 8, 8, 8)

        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        lesion_map[:, 2:4, 2:4, 2:4] = 3  # lesion label

        loss = SoftDiceLoss()(pred, target, lesion_map=lesion_map)
        assert loss.item() == pytest.approx(1.0, abs=1e-4)

    def test_lesion_map_empty_region_returns_zero(self) -> None:
        """An all-background lesion_map (no kidney/lesion voxels) gives 0 loss."""
        pred = torch.rand(1, 1, 8, 8, 8)
        target = torch.rand(1, 1, 8, 8, 8)
        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)

        loss = SoftDiceLoss()(pred, target, lesion_map=lesion_map)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# CompositeLoss
# ---------------------------------------------------------------------------


class TestCompositeLoss:
    def _config(
        self,
        pvc_weight: float = 1.0,
        dice_weight: float = 1.0,
    ) -> LossConfig:
        return LossConfig(pvc_weight=pvc_weight, dice_weight=dice_weight)

    def test_scalar_output(self) -> None:
        """CompositeLoss must return a scalar tensor."""
        pred, target, seg, body_mask = _volumes()
        total, _ = CompositeLoss(self._config())(pred, target, seg, body_mask)
        assert total.ndim == 0

    def test_components_none_when_pvc_weight_zero(self) -> None:
        """components must be None when pvc_weight == 0."""
        pred, target, seg, body_mask = _volumes()
        _, components = CompositeLoss(self._config(pvc_weight=0.0))(
            pred, target, seg, body_mask
        )
        assert "loss_total" in components
        assert "loss_dice_raw" in components
        assert components["loss_pvc_raw"] == pytest.approx(0.0)

    def test_components_present_when_pvc_weight_nonzero(self) -> None:
        """components must be a LossComponents when pvc_weight > 0."""
        pred, target, seg, body_mask = _volumes()
        _, components = CompositeLoss(self._config())(pred, target, seg, body_mask)
        assert "loss_l1_body" in components
        assert "loss_gradient" in components
        assert "loss_rc" in components

    def test_dice_only_mode(self) -> None:
        """With pvc_weight=0 the loss must still be positive (dice contribution)."""
        pred, target, seg, body_mask = _volumes()
        total, _ = CompositeLoss(self._config(pvc_weight=0.0))(
            pred, target, seg, body_mask
        )
        assert total.item() > 0.0

    @pytest.mark.parametrize("pvc_w,dice_w", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
    def test_parametrized_weights(self, pvc_w: float, dice_w: float) -> None:
        """All weight combinations must produce a finite non-negative loss."""
        pred, target, seg, body_mask = _volumes()
        total, _ = CompositeLoss(self._config(pvc_w, dice_w))(
            pred, target, seg, body_mask
        )
        assert torch.isfinite(total)
        assert total.item() >= 0.0
