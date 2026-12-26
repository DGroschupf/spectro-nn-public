"""Weighted composite loss combining PVC and Dice objectives."""

import torch
from torch import Tensor, nn

from spectro_nn.core.losses.dice import SoftDiceLoss
from spectro_nn.core.losses.loss_spec import LossSpec
from spectro_nn.core.losses.pvc import PVCLoss


class CompositeLoss(nn.Module):
    """Weighted sum of PVCLoss and SoftDiceLoss for 3D regression.

    PVC weight drives signal recovery and contrast fidelity. The Dice weight
    does **not** drive anatomical overlap despite the name: on continuous
    predictions with a quadratic denominator ``SoftDiceLoss`` is algebraically
    ``‖pred − target‖² / (‖pred‖² + ‖target‖²)``, i.e. a scale-normalised MSE
    over the kidney/lesion region that acts as a log-symmetric penalty on that
    region's recovery coefficient. See :class:`SoftDiceLoss` for why that makes
    it the one term here that pushes *against* regression-to-the-mean. Set
    either weight to zero to disable the corresponding objective at zero
    computational cost.

    The ``forward`` method requires the segmentation label map and binary body
    mask because ``PVCLoss`` uses them for organ-level RC, boundary, and
    activity conservation terms.
    """

    def __init__(self, config: LossSpec) -> None:
        super().__init__()
        self._pvc = PVCLoss.from_config(config.pvc)
        self._dice = SoftDiceLoss(reduction=config.dice_reduction)
        self._pvc_weight = config.pvc_weight
        self._dice_weight = config.dice_weight

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        seg: Tensor,
        body_mask: Tensor,
        lesion_map: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Return weighted composite loss and full scalar breakdown.

        Args:
            prediction: Predicted volume (B, C, D, H, W).
            target:     Ground-truth volume (B, C, D, H, W).
            seg:        Integer segmentation labels (B, D, H, W).
            body_mask:  Binary body mask (B, D, H, W).
            lesion_map: Optional multi-label lesion map (B, D, H, W) used by the
                PVC kidney/lesion L1 terms and to restrict Dice to the
                kidney/lesion region. None skips those terms and falls the
                Dice term back to whole-volume overlap.

        Returns:
            Tuple of ``(total_loss, breakdown)`` where *breakdown* contains
            scalar values for composite total, weighted/unweighted PVC and Dice
            terms, and all available PVC sub-components.
        """
        loss = torch.zeros(1, device=prediction.device, dtype=prediction.dtype)
        pvc_raw = torch.zeros(1, device=prediction.device, dtype=prediction.dtype)
        dice_raw = torch.zeros(1, device=prediction.device, dtype=prediction.dtype)
        pvc_component_values: dict[str, float] = {
            "loss_pvc_total": 0.0,
            "loss_l1_body": 0.0,
            "loss_l1_other": 0.0,
            "loss_boundary_rmse": 0.0,
            "loss_gradient": 0.0,
            "loss_gaussblurred_gradient": 0.0,
            "loss_rc": 0.0,
            "loss_activity_conservation": 0.0,
            "loss_masked_gradient": 0.0,
            "loss_l1_kidney": 0.0,
            "loss_l1_lesion": 0.0,
            "loss_l2_body": 0.0,
            "loss_l2_other": 0.0,
            "loss_l2_kidney": 0.0,
            "loss_l2_lesion": 0.0,
            "loss_false_hotspot": 0.0,
            "loss_metabolic_fidelity": 0.0,
            "loss_focal_frequency": 0.0,
            "loss_ring_rc": 0.0,
            "loss_ring_overshoot": 0.0,
            "loss_transport": 0.0,
            "loss_lesion_balance": 0.0,
        }

        if self._pvc_weight > 0.0:
            pvc_raw, pvc_components = self._pvc(
                prediction, target, seg, body_mask, lesion_map=lesion_map
            )
            loss = loss + self._pvc_weight * pvc_raw
            # LossComponents names the PVC subtotal "loss_total", which would
            # shadow the composite total in the merged dict below -- leaving the
            # trainer early-stopping on the unweighted PVC loss and ignoring the
            # Dice term entirely. Report it under its own key instead.
            pvc_values = pvc_components.to_dict()
            pvc_values["loss_pvc_total"] = pvc_values.pop("loss_total")
            pvc_component_values.update(
                {key: float(value) for key, value in pvc_values.items()}
            )

        if self._dice_weight > 0.0:
            dice_raw = self._dice(prediction, target, lesion_map=lesion_map)
            loss = loss + self._dice_weight * dice_raw

        breakdown = {
            "loss_total": float(loss.item()),
            "loss_pvc_raw": float(pvc_raw.item()),
            "loss_pvc_weighted": float((self._pvc_weight * pvc_raw).item()),
            "loss_dice_raw": float(dice_raw.item()),
            "loss_dice_weighted": float((self._dice_weight * dice_raw).item()),
            **pvc_component_values,
        }

        return loss.squeeze(), breakdown
