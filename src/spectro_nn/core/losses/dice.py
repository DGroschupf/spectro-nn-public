"""Soft Dice loss for 3D volumetric regression tasks."""

from typing import Literal

import torch
from torch import Tensor, nn

from spectro_nn.core.labels import LESION_MAP_KIDNEY_LABELS, LESION_MIN_LABEL


class SoftDiceLoss(nn.Module):
    """Soft Dice loss on continuous (unthresholded) predictions.

    ``1 - (2 * sum(p * t) + eps) / (sum(p**2) + sum(t**2) + eps)``.

    Algebraically a scale-normalised MSE over the scored region, which penalises
    the region's recovery coefficient log-symmetrically. When a lesion map is
    given, the sums run over the kidney and lesion union only. See docs/methods.md,
    section 7.3, for the derivation and the choice of reduction.

    Attributes:
        eps: Smoothing constant against division by zero.
        reduction: ``"batch"`` pools every voxel of the batch into one ratio, so a
            sample's weight grows with the square of its activity.
            ``"per_sample"`` averages per-sample scores, skipping samples whose
            scored region is empty.
    """

    def __init__(
        self,
        eps: float = 1e-7,
        reduction: Literal["batch", "per_sample"] = "batch",
    ) -> None:
        super().__init__()
        self.eps = eps
        self.reduction: Literal["batch", "per_sample"] = reduction

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        lesion_map: Tensor | None = None,
    ) -> Tensor:
        """Return soft Dice loss.

        Args:
            prediction: Predicted volume of any shape (typically B, C, D, H, W).
            target:     Ground-truth volume with the same shape as prediction.
            lesion_map: Optional multi-label lesion map (B, D, H, W) or
                (B, 1, D, H, W); label 1/2 = left/right kidney, >= 3 =
                individual lesions. When given, restricts the Dice overlap to
                the kidney/lesion union region. None falls back to whole-volume
                overlap.

        Returns:
            Scalar loss; 0 for identical volumes, 1 for orthogonal ones, and
            up to 2 when prediction and target are anti-correlated (the
            network output is unbounded, so negative predictions can occur).
        """
        region_mask = self._region_mask(prediction, lesion_map)

        if self.reduction == "per_sample":
            return self._forward_per_sample(prediction, target, region_mask)

        # Joint scale: keeps the sums in range; the ratio itself is unchanged.
        scale = torch.maximum(
            prediction.abs().max(),
            target.abs().max(),
        ).clamp(min=self.eps)
        pred_norm = prediction / scale
        tgt_norm = target / scale

        if region_mask is not None:
            if region_mask.sum() < 1:
                return prediction.new_zeros(())
            pred_norm = pred_norm * region_mask
            tgt_norm = tgt_norm * region_mask

        pred_flat = pred_norm.reshape(-1)
        tgt_flat = tgt_norm.reshape(-1)

        intersection = (pred_flat * tgt_flat).sum()
        denominator = pred_flat.pow(2).sum() + tgt_flat.pow(2).sum()

        return 1.0 - (2.0 * intersection + self.eps) / (denominator + self.eps)

    def _forward_per_sample(
        self,
        prediction: Tensor,
        target: Tensor,
        region_mask: Tensor | None,
    ) -> Tensor:
        """Mean of the per-batch-element Dice, ignoring empty-region samples.

        The joint scale is taken per sample here. It cancels out of each ratio
        either way, so this only keeps a cold sample off the bottom of the
        autocast dtype's range.
        """
        reduce_dims = tuple(range(1, prediction.ndim))

        scale = torch.maximum(
            prediction.abs().amax(dim=reduce_dims, keepdim=True),
            target.abs().amax(dim=reduce_dims, keepdim=True),
        ).clamp(min=self.eps)
        pred_norm = prediction / scale
        tgt_norm = target / scale

        if region_mask is not None:
            pred_norm = pred_norm * region_mask
            tgt_norm = tgt_norm * region_mask

        intersection = (pred_norm * tgt_norm).sum(dim=reduce_dims)
        denominator = pred_norm.pow(2).sum(dim=reduce_dims) + tgt_norm.pow(2).sum(
            dim=reduce_dims
        )
        per_sample = 1.0 - (2.0 * intersection + self.eps) / (denominator + self.eps)

        if region_mask is None:
            return per_sample.mean()

        # A sample with no kidney/lesion voxels scores exactly 0 through the
        # eps/eps branch; averaging those in would dilute the term for the
        # samples that do carry a region, so they are dropped instead.
        populated = region_mask.sum(dim=reduce_dims) > 0
        if not bool(populated.any()):
            return prediction.new_zeros(())
        return per_sample[populated].mean()

    def _region_mask(
        self, prediction: Tensor, lesion_map: Tensor | None
    ) -> Tensor | None:
        """Build the kidney/lesion union mask from a lesion map, or None."""
        if lesion_map is None:
            return None

        lesion_5d = lesion_map.unsqueeze(1) if lesion_map.ndim == 4 else lesion_map
        lesion_5d = lesion_5d[
            :, :, : prediction.shape[2], : prediction.shape[3], : prediction.shape[4]
        ]
        kidney_active = (lesion_5d == LESION_MAP_KIDNEY_LABELS[0]) | (
            lesion_5d == LESION_MAP_KIDNEY_LABELS[1]
        )
        lesion_active = lesion_5d >= LESION_MIN_LABEL
        return (kidney_active | lesion_active).float().expand_as(prediction)
