"""Partial volume correction (PVC) loss for nuclear medicine imaging.

Components:
    - L1 Loss: Voxel-wise accuracy with body/background weighting
    - L2 Loss: Squared-error twin of each L1 region term (off by default)
    - Boundary RMSE: RMSE in the configurable-width penumbra shell around organs
    - Gradient: Spatial gradient difference loss
    - RC: Recovery coefficient loss per organ
    - Activity Conservation: Global activity conservation loss
    - Masked Gradient: Gradient loss inside body mask
    - Metabolic Fidelity: correlation + calibration against the target (body)
    - Focal Frequency: focus-weighted spectrum distance over the patch
    - Ring RC: ``|log RC|`` of the tissue ring just outside the lesions
    - Ring Overshoot: overshoot averaged over that ring alone
    - Transport: multi-scale earth mover's distance over the body
    - Lesion Balance: counts created or deleted around each lesion
"""

import inspect
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from spectro_nn.core.filters import (
    PERI_LESION_RING_STEPS,
    gaussblurred_gradient_l1,
    peri_lesion_ring,
    separable_max_pool3d,
)
from spectro_nn.core.labels import (
    LESION_MAP_KIDNEY_LABELS,
    LESION_MIN_LABEL,
    TOTALSEG_KIDNEY_LABELS,
    TOTALSEG_NON_KIDNEY_TARGET_LABELS,
)
from spectro_nn.core.losses.lesion_balance import lesion_balance_loss
from spectro_nn.core.losses.loss_spec import PVCLossSpec
from spectro_nn.core.losses.transport import (
    TRANSPORT_SIGMAS,
    TRANSPORT_TOTAL_WEIGHT,
    transport_loss,
)


@dataclass
class LossComponents:
    """Container for individual loss components."""

    total: float
    l1_body: float
    l1_other: float
    boundary_rmse: float
    gradient: float = 0.0
    gaussblurred_gradient: float = 0.0
    rc: float = 0.0
    activity_conservation: float = 0.0
    masked_gradient: float = 0.0
    l1_kidney: float = 0.0
    l1_lesion: float = 0.0
    l2_body: float = 0.0
    l2_other: float = 0.0
    l2_kidney: float = 0.0
    l2_lesion: float = 0.0
    false_hotspot: float = 0.0
    metabolic_fidelity: float = 0.0
    focal_frequency: float = 0.0
    ring_rc: float = 0.0
    ring_overshoot: float = 0.0
    transport: float = 0.0
    lesion_balance: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for logging."""
        return {
            "loss_total": self.total,
            "loss_l1_body": self.l1_body,
            "loss_l1_other": self.l1_other,
            "loss_boundary_rmse": self.boundary_rmse,
            "loss_gradient": self.gradient,
            "loss_gaussblurred_gradient": self.gaussblurred_gradient,
            "loss_rc": self.rc,
            "loss_activity_conservation": self.activity_conservation,
            "loss_masked_gradient": self.masked_gradient,
            "loss_l1_kidney": self.l1_kidney,
            "loss_l1_lesion": self.l1_lesion,
            "loss_l2_body": self.l2_body,
            "loss_l2_other": self.l2_other,
            "loss_l2_kidney": self.l2_kidney,
            "loss_l2_lesion": self.l2_lesion,
            "loss_false_hotspot": self.false_hotspot,
            "loss_metabolic_fidelity": self.metabolic_fidelity,
            "loss_focal_frequency": self.focal_frequency,
            "loss_ring_rc": self.ring_rc,
            "loss_ring_overshoot": self.ring_overshoot,
            "loss_transport": self.transport,
            "loss_lesion_balance": self.lesion_balance,
        }


# Paper's stability constant for the metabolic-fidelity moments (eq. 12).
_FIDELITY_EPS = 1e-6
# A body target whose sd is below this fraction of its mean is flat: the
# metabolic-fidelity term leaves that sample out (see its docstring).
_FIDELITY_FLAT_CV = 1e-3
_SPATIAL_DIMS = (-3, -2, -1)
# A ring whose mean target is below this (normalised units) has no reference
# level to recover; the ring-RC term leaves that sample out.
_RING_MIN_TARGET_MEAN = 1e-6
# Floor of the ring RC before the log, so an all-zero prediction stays finite.
_RING_MIN_RC = 1e-3

# Sentinel to detect when selected_indices was not provided by the caller,
# because None is a valid explicit value meaning "use the internal default".
_SENTINEL: list[int] | None = None


class PVCLoss(nn.Module):
    """Partial Volume Correction Loss for Nuclear Medicine Imaging.

    Combines multiple components to optimise activity concentration prediction:

    1. **L1 Body Loss**: Mean absolute error inside the body mask.
    2. **L1 Other Loss**: Mean absolute error outside the body mask.
    3. **Boundary RMSE**: RMSE in the configurable-width penumbra shell around organs.

    Can be instantiated either from a :class:`PVCLossSpec` (recommended) or
    directly with scalar keyword arguments.

    Attributes:
        weight_l1_body: Weight for L1 loss inside body.
        weight_l1_other: Weight for L1 loss outside body.
        weight_boundary_rmse: Weight for boundary RMSE loss.
        boundary_width: Half-width of the morphological dilation/erosion kernel
            used to build the penumbra shell (voxels). Shell thickness = 2 *
            boundary_width + 1. Must be >= 1.
        selected_indices: Organ label indices used for boundary RMSE computation.
        boundary_shell: Where the boundary RMSE is scored when a lesion map is
            given. ``"seg_and_lesion_map"`` intersects the shell of the
            ``selected_indices`` organs with the shell of the lesion map's
            kidneys and lesions, so a lesion inside a bone is scored only where
            its edge meets the bone surface. ``"lesion_map"`` scores the whole
            shell of the kidneys and lesions. Without a lesion map both use the
            organ shell.
        weight_ring_rc: Weight for ``|log RC|`` of the peri-lesion tissue ring.
        weight_ring_overshoot: Weight for the overshoot above the target,
            averaged over the voxels of the same ring.
        ring_steps: Width of that ring in 6-connected dilation steps.
        weight_transport: Weight for the multi-scale earth mover's distance
            over the body (:func:`~spectro_nn.core.losses.transport.transport_loss`).
        transport_sigmas: Gaussian scales of that term in voxels.
        transport_total_weight: Weight of the net activity error in it.
        weight_lesion_balance: Weight for the relative count imbalance of each
            lesion's neighbourhood, the lesion plus its ``ring_steps`` ring
            (:mod:`spectro_nn.core.losses.lesion_balance`).
    """

    # Default organ label indices used when selected_indices is not provided.
    _DEFAULT_SELECTED_INDICES: ClassVar[list[int]] = [
        *TOTALSEG_KIDNEY_LABELS,
        *TOTALSEG_NON_KIDNEY_TARGET_LABELS,
    ]

    @classmethod
    def from_config(cls, config: PVCLossSpec) -> "PVCLoss":
        """Construct a PVCLoss from anything shaped like a PVCLossConfig.

        Every ``__init__`` parameter is read off *config* by name; the field
        names of ``PVCLossConfig`` mirror them.
        """
        names = list(inspect.signature(cls.__init__).parameters)[1:]
        return cls(**{name: getattr(config, name) for name in names})

    def __init__(
        self,
        weight_l1_body: float = 1.0,
        weight_l1_other: float = 0.1,
        region_normalized_l1: bool = True,
        weight_boundary_rmse: float = 0.0,
        weight_gradient: float = 0.0,
        weight_gaussblurred_gradient: float = 0.0,
        gauss_gradient_sigma: float = 1.0,
        weight_rc: float = 0.0,
        weight_activity_conservation: float = 0.0,
        weight_masked_gradient: float = 0.0,
        weight_l1_kidney: float = 0.0,
        weight_l1_lesion: float = 0.0,
        weight_l2_body: float = 0.0,
        weight_l2_other: float = 0.0,
        weight_l2_kidney: float = 0.0,
        weight_l2_lesion: float = 0.0,
        weight_false_hotspot: float = 0.0,
        weight_metabolic_fidelity: float = 0.0,
        weight_focal_frequency: float = 0.0,
        focal_frequency_alpha: float = 1.0,
        weight_ring_rc: float = 0.0,
        weight_ring_overshoot: float = 0.0,
        ring_steps: int = PERI_LESION_RING_STEPS,
        weight_transport: float = 0.0,
        transport_sigmas: Sequence[float] = TRANSPORT_SIGMAS,
        transport_total_weight: float = TRANSPORT_TOTAL_WEIGHT,
        weight_lesion_balance: float = 0.0,
        boundary_width: int = 1,
        selected_indices: list[int] | None = _SENTINEL,
        boundary_shell: Literal[
            "seg_and_lesion_map", "lesion_map"
        ] = "seg_and_lesion_map",
    ) -> None:
        super().__init__()

        self.weight_l1_body = weight_l1_body
        self.weight_l1_other = weight_l1_other
        self.region_normalized_l1 = region_normalized_l1
        self.weight_boundary_rmse = weight_boundary_rmse
        self.weight_gradient = weight_gradient
        self.weight_gaussblurred_gradient = weight_gaussblurred_gradient
        self.gauss_gradient_sigma = gauss_gradient_sigma
        self.weight_rc = weight_rc
        self.weight_activity_conservation = weight_activity_conservation
        self.weight_masked_gradient = weight_masked_gradient
        self.weight_l1_kidney = weight_l1_kidney
        self.weight_l1_lesion = weight_l1_lesion
        self.weight_l2_body = weight_l2_body
        self.weight_l2_other = weight_l2_other
        self.weight_l2_kidney = weight_l2_kidney
        self.weight_l2_lesion = weight_l2_lesion
        self.weight_false_hotspot = weight_false_hotspot
        self.weight_metabolic_fidelity = weight_metabolic_fidelity
        self.weight_focal_frequency = weight_focal_frequency
        self.focal_frequency_alpha = focal_frequency_alpha
        self.weight_ring_rc = weight_ring_rc
        self.weight_ring_overshoot = weight_ring_overshoot
        self.ring_steps = ring_steps
        self.weight_transport = weight_transport
        self.transport_sigmas = tuple(transport_sigmas)
        self.transport_total_weight = transport_total_weight
        self.weight_lesion_balance = weight_lesion_balance
        self.boundary_width = boundary_width
        self.selected_indices: list[int] = (
            self._DEFAULT_SELECTED_INDICES
            if selected_indices is None
            else selected_indices
        )
        self._selected_set: set[int] = set(self.selected_indices)
        self.boundary_shell = boundary_shell

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_lesion_map_boundary(self, lesion_map: Tensor) -> Tensor:
        """Boundary shell from the lesion map via morphological dilation/erosion.

        Binarizes the lesion map over the kidney (labels 1/2) and lesion
        (labels >= 3) regions (union), then applies max-pool dilation minus
        erosion to extract the penumbra shell.

        Args:
            lesion_map: Lesion map (B, 1, D, H, W) with integer labels.

        Returns:
            Float binary boundary mask (B, 1, D, H, W).
        """
        kidney_active = (lesion_map == LESION_MAP_KIDNEY_LABELS[0]) | (
            lesion_map == LESION_MAP_KIDNEY_LABELS[1]
        )
        lesion_active = lesion_map >= LESION_MIN_LABEL
        region_binary = (kidney_active | lesion_active).float()
        if region_binary.sum() < 1:
            return torch.zeros_like(lesion_map)
        return self._compute_boundary_mask(region_binary, self.boundary_width)

    def _compute_boundary_mask(
        self, organ_binary: Tensor, boundary_width: int
    ) -> Tensor:
        """Build a penumbra shell around organ regions via max-pool dilation/erosion.

        Args:
            organ_binary: Float binary mask of selected organs (B, 1, D, H, W).
            boundary_width: Width of the boundary region (in voxels).

        Returns:
            Float binary boundary mask (B, 1, D, H, W).
        """
        dilated = separable_max_pool3d(organ_binary, boundary_width)
        eroded = 1.0 - separable_max_pool3d(1.0 - organ_binary, boundary_width)
        return dilated - eroded

    def _compute_boundary_rmse(
        self,
        pred: Tensor,
        target: Tensor,
        boundary_mask: Tensor,
    ) -> Tensor:
        """Compute RMSE within the boundary (penumbra) zone.

        Args:
            pred:          Predicted volume (B, C, D, H, W).
            target:        Target volume (B, C, D, H, W).
            boundary_mask: Float binary boundary mask (B, 1, D, H, W).

        Returns:
            Scalar boundary RMSE.
        """
        n_boundary = boundary_mask.sum()
        if n_boundary < 1:
            return pred.new_tensor(0.0)
        sq_error = ((pred - target) ** 2) * boundary_mask
        return torch.sqrt(sq_error.sum() / n_boundary + 1e-8)

    @staticmethod
    def _ensure_single_channel_5d(
        tensor: Tensor,
        name: str,
    ) -> Tensor:
        """Normalize seg/body-mask tensors to shape (B, 1, D, H, W).

        Accepts either 4D (B, D, H, W) or 5D (B, 1, D, H, W) input.
        """
        if tensor.ndim == 4:
            return tensor.unsqueeze(1)
        if tensor.ndim == 5 and tensor.shape[1] == 1:
            return tensor
        msg = (
            f"{name} must have shape (B, D, H, W) or (B, 1, D, H, W), "
            f"got shape={tuple(tensor.shape)}"
        )
        raise ValueError(msg)

    @staticmethod
    def _align_to_shared_spatial_shape(
        pred: Tensor,
        target: Tensor,
        seg_5d: Tensor,
        body_mask_5d: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Crop all tensors to shared spatial overlap to avoid broadcast errors."""
        min_depth = min(
            pred.shape[2],
            target.shape[2],
            seg_5d.shape[2],
            body_mask_5d.shape[2],
        )
        min_height = min(
            pred.shape[3],
            target.shape[3],
            seg_5d.shape[3],
            body_mask_5d.shape[3],
        )
        min_width = min(
            pred.shape[4],
            target.shape[4],
            seg_5d.shape[4],
            body_mask_5d.shape[4],
        )

        if min_depth <= 0 or min_height <= 0 or min_width <= 0:
            msg = "All tensors must have non-zero spatial dimensions"
            raise ValueError(msg)

        return (
            pred[:, :, :min_depth, :min_height, :min_width],
            target[:, :, :min_depth, :min_height, :min_width],
            seg_5d[:, :, :min_depth, :min_height, :min_width],
            body_mask_5d[:, :, :min_depth, :min_height, :min_width],
        )

    # ------------------------------------------------------------------
    # Component helpers
    # ------------------------------------------------------------------

    def _boundary_loss(
        self,
        pred: Tensor,
        target: Tensor,
        organ_binary: Tensor,
        lesion_map: Tensor | None,
    ) -> Tensor:
        if self.weight_boundary_rmse <= 0:
            return pred.new_tensor(0.0)
        if lesion_map is None:
            boundary_mask = self._compute_boundary_mask(
                organ_binary, self.boundary_width
            )
            return self._compute_boundary_rmse(pred, target, boundary_mask)
        lesion_5d = self._ensure_single_channel_5d(
            lesion_map, name="lesion_map"
        ).float()
        lesion_5d = lesion_5d[:, :, : pred.shape[2], : pred.shape[3], : pred.shape[4]]
        lesion_edge = self._compute_lesion_map_boundary(lesion_5d)
        if self.boundary_shell == "lesion_map":
            return self._compute_boundary_rmse(pred, target, lesion_edge)
        organ_edge = self._compute_boundary_mask(organ_binary, self.boundary_width)
        boundary_mask = (organ_edge * lesion_edge).clamp(0.0, 1.0)
        return self._compute_boundary_rmse(pred, target, boundary_mask)

    def _gradient_losses(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.weight_gradient <= 0 and self.weight_masked_gradient <= 0:
            return pred.new_tensor(0.0), pred.new_tensor(0.0)
        pred_dz = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
        pred_dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
        pred_dx = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
        tgt_dz = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
        tgt_dy = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
        tgt_dx = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
        gradient_loss = (
            functional.l1_loss(pred_dz, tgt_dz)
            + functional.l1_loss(pred_dy, tgt_dy)
            + functional.l1_loss(pred_dx, tgt_dx)
        ) / 3.0
        if self.weight_masked_gradient <= 0:
            return gradient_loss, pred.new_tensor(0.0)
        bm = body_mask_5d[:, :, :, :, :-1]
        return gradient_loss, functional.l1_loss(pred_dx * bm, tgt_dx * bm)

    def _gaussblurred_gradient_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """Gradient-difference L1 on Gaussian-smoothed volumes.

        The plain gradient loss also matches the high-frequency scanner noise;
        blurring both volumes first (sigma ``gauss_gradient_sigma``) leaves only
        structural edges, so this term teaches boundary shape without learning
        the noise texture.
        """
        if self.weight_gaussblurred_gradient <= 0:
            return pred.new_tensor(0.0)
        return gaussblurred_gradient_l1(pred, target, self.gauss_gradient_sigma)

    def _rc_loss(
        self,
        pred: Tensor,
        target: Tensor,
        seg_5d: Tensor,
        organ_binary: Tensor,
    ) -> Tensor:
        if self.weight_rc <= 0 or organ_binary.sum() < 1:
            return pred.new_tensor(0.0)
        rc_terms: list[Tensor] = []
        for label in self.selected_indices:
            mask = (seg_5d == label).float()
            if mask.sum() < 1:
                continue
            rc = (pred * mask).sum() / ((target * mask).sum() + 1e-8)
            rc_terms.append(torch.abs(rc - 1.0))
        return torch.stack(rc_terms).mean() if rc_terms else pred.new_tensor(0.0)

    def _activity_conservation_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
    ) -> Tensor:
        if self.weight_activity_conservation <= 0:
            return pred.new_tensor(0.0)
        body_pred = (pred * body_mask_5d).sum()
        body_tgt = (target * body_mask_5d).sum()
        return torch.abs(body_pred - body_tgt) / (body_tgt.abs() + 1e-8)

    @staticmethod
    def _region_l1_loss(pred: Tensor, target: Tensor, region_mask: Tensor) -> Tensor:
        """Mean absolute error within *region_mask*.

        Unlike the body/other L1 terms (which average over the whole volume),
        this normalises by the number of voxels in the region so small lesions
        are not diluted by the surrounding background.

        Args:
            pred:        Predicted volume (B, C, D, H, W).
            target:      Target volume (B, C, D, H, W).
            region_mask: Float binary mask (B, 1, D, H, W).

        Returns:
            Scalar region L1; 0.0 when the region is empty in this batch.
        """
        n_voxels = region_mask.sum()
        if n_voxels < 1:
            return pred.new_tensor(0.0)
        return (torch.abs(pred - target) * region_mask).sum() / n_voxels

    @staticmethod
    def _region_l2_loss(pred: Tensor, target: Tensor, region_mask: Tensor) -> Tensor:
        """Mean squared error within *region_mask*.

        The squared-error twin of :meth:`_region_l1_loss`, normalised the same
        way (by region voxel count, not volume size) so an L1 and an L2 weight
        on the same region are on a comparable scale.

        Args:
            pred:        Predicted volume (B, C, D, H, W).
            target:      Target volume (B, C, D, H, W).
            region_mask: Float binary mask (B, 1, D, H, W).

        Returns:
            Scalar region L2; 0.0 when the region is empty in this batch.
        """
        n_voxels = region_mask.sum()
        if n_voxels < 1:
            return pred.new_tensor(0.0)
        return (((pred - target) ** 2) * region_mask).sum() / n_voxels

    def _lesion_map_l2_losses(
        self,
        pred: Tensor,
        target: Tensor,
        lesion_map: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Kidney and lesion L2 on the same masks as :meth:`_lesion_map_l1_losses`.

        Returns:
            Tuple ``(kidney_l2, lesion_l2)``; either term is 0.0 when its weight
            is disabled, the lesion map is absent, or the region is empty.
        """
        kidney_l2 = pred.new_tensor(0.0)
        lesion_l2 = pred.new_tensor(0.0)
        if lesion_map is None or (
            self.weight_l2_kidney <= 0 and self.weight_l2_lesion <= 0
        ):
            return kidney_l2, lesion_l2

        lesion_5d = self._ensure_single_channel_5d(
            lesion_map, name="lesion_map"
        ).float()
        lesion_5d = lesion_5d[:, :, : pred.shape[2], : pred.shape[3], : pred.shape[4]]

        if self.weight_l2_kidney > 0:
            kidney_labels = torch.tensor(
                LESION_MAP_KIDNEY_LABELS,
                device=lesion_5d.device,
                dtype=lesion_5d.dtype,
            )
            kidney_mask = torch.isin(lesion_5d, kidney_labels).float()
            kidney_l2 = self._region_l2_loss(pred, target, kidney_mask)

        if self.weight_l2_lesion > 0:
            lesion_mask = (lesion_5d >= LESION_MIN_LABEL).float()
            lesion_l2 = self._region_l2_loss(pred, target, lesion_mask)

        return kidney_l2, lesion_l2

    def _masked_mean(self, errors: Tensor, region_mask: Tensor) -> Tensor:
        """Mean of *errors* over *region_mask*.

        With ``region_normalized_l1`` the mean is taken over the region's own
        voxels, so the term measures the per-voxel error inside the region
        regardless of how much of the patch the region covers. The legacy mode
        divides by the whole patch instead: a patch that is 30 % body then
        weights the body term at 30 % of a patch that is all body — an
        effective loss weight that changes from batch to batch.
        Kept only to reproduce runs whose weights were searched under it.
        """
        masked = errors * region_mask
        if not self.region_normalized_l1:
            return masked.mean()
        n_voxels = region_mask.sum()
        if n_voxels < 1:
            return errors.new_tensor(0.0)
        return masked.sum() / n_voxels

    def _body_l1_losses(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        inv_body: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Body / outside-body L1 (see :meth:`_masked_mean` for the denominator)."""
        errors = torch.abs(pred - target)
        return self._masked_mean(errors, body_mask_5d), self._masked_mean(
            errors, inv_body
        )

    def _body_l2_losses(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        inv_body: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Body / outside-body L2, normalised exactly like the L1 body terms."""
        l2_body = pred.new_tensor(0.0)
        l2_other = pred.new_tensor(0.0)
        if self.weight_l2_body <= 0 and self.weight_l2_other <= 0:
            return l2_body, l2_other
        errors = (pred - target) ** 2
        if self.weight_l2_body > 0:
            l2_body = self._masked_mean(errors, body_mask_5d)
        if self.weight_l2_other > 0:
            l2_other = self._masked_mean(errors, inv_body)
        return l2_body, l2_other

    def _false_hotspot_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        lesion_map: Tensor | None,
    ) -> Tensor:
        """Asymmetric penalty for spurious hot activity outside true organs.

        Penalises only positive overshoot inside the body where the lesion map
        is label 0 — neither a lesion (labels >= 3) nor a kidney (1/2). The
        kidneys used to be inside this mask, which made the term fight the
        kidney L1/L2 terms and the study's own kidney-RC objective: every
        recovered kidney peak was charged as a hallucinated hotspot. In
        non-organ tissue the asymmetry is the point — undershoot there is not
        a partial-volume failure, overshoot is invented uptake. The term is
        normalised by the selected voxel count, so the scale is comparable
        across crop sizes.
        """
        if self.weight_false_hotspot <= 0 or lesion_map is None:
            return pred.new_tensor(0.0)

        lesion_5d = self._ensure_single_channel_5d(
            lesion_map, name="lesion_map"
        ).float()
        lesion_5d = lesion_5d[:, :, : pred.shape[2], : pred.shape[3], : pred.shape[4]]
        other_body = (body_mask_5d > 0) & (lesion_5d == 0)
        n_voxels = other_body.sum()
        if n_voxels < 1:
            return pred.new_tensor(0.0)

        overshoot = functional.relu(pred - target)
        return (overshoot * other_body.float()).sum() / n_voxels

    def _ring_rc_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        lesion_map: Tensor | None,
    ) -> Tensor:
        """``|log RC|`` of the peri-lesion tissue ring, per sample, averaged.

        The ring is the body tissue within ``ring_steps`` 6-connected steps
        outside the lesions, kidneys and lesions excluded
        (:func:`~spectro_nn.core.filters.peri_lesion_ring`) — the marrow ring of
        the dosimetry. Its reference is background tissue, so a lesion's
        residual spill-out shows as ``RC > 1`` there. No other term sees it at
        its own scale: the body terms average it with the rest of the body
        (the ring is ~1 % of the body), and the boundary RMSE covers one voxel
        on either side of the lesion edge and only where that edge meets a
        segmented organ surface.

        Per sample, ``RC = sum(pred * ring) / sum(target * ring)`` — scale-free,
        so a late, low-activity time point weighs as much as an early one.
        Region-mean, not per voxel: the dose of the marrow next to a lesion is
        what the ring decides, and noise inside it averages out. The log makes
        it two-sided and symmetric (RC 2 costs what RC 0.5 costs), so removing
        the background around a lesion is charged as well, and it keeps the
        term bounded: on the test split the ring RC of the uncorrected input
        runs from about 5 at 24 h to 15 at 72 h, where ``|1 - RC|`` would let a
        few late cases decide the gradient. Samples without a ring (no lesion
        in the crop) or without target activity in it are left out; 0 when
        none is left.
        """
        if self.weight_ring_rc <= 0 or lesion_map is None:
            return pred.new_tensor(0.0)
        ring = self._peri_lesion_ring(pred, body_mask_5d, lesion_map)
        n_voxels = ring.sum(dim=_SPATIAL_DIMS)
        pred_sum = (pred * ring).sum(dim=_SPATIAL_DIMS)
        target_sum = (target * ring).sum(dim=_SPATIAL_DIMS)
        valid = (n_voxels >= 1) & (target_sum > _RING_MIN_TARGET_MEAN * n_voxels)
        if not bool(valid.any()):
            return pred.new_tensor(0.0)
        rc = (pred_sum[valid] / target_sum[valid]).clamp_min(_RING_MIN_RC)
        return torch.log(rc).abs().mean()

    def _ring_overshoot_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        lesion_map: Tensor | None,
    ) -> Tensor:
        """Overshoot above the target, averaged over the peri-lesion ring alone.

        The false-hotspot term with its region ``O`` (body tissue that is
        neither kidney nor lesion) narrowed to the ring ``R`` of
        :meth:`_ring_rc_loss`::

            (1 / |R|) * sum_R ReLU(pred - target)

        ``R`` is a subset of ``O``, so the false-hotspot term already charges
        these voxels, but with ``1 / |O|``. The lesion recovery terms charge a
        lesion voxel with ``1 / |L|``. On 160^3 val crops that hold a lesion,
        ``|O| / |R|`` has a median of 95 and ``|R| / |L|`` of 6.7, so safe's
        weights (lesion L1 0.43, false hotspot 1.18) make a ring voxel cost
        about 1/230 of a lesion voxel. Where the network cannot place the
        lesion edge exactly, raising an uncertain edge voxel to the lesion
        level then pays: if it belongs to the ring the cost is small, if it
        belongs to the lesion the gain is large. That is spill-in of lesion
        activity into the ring. Averaging over ``R`` alone lifts the weight of
        a ring voxel to ``weight / |R|``.

        One-sided, as the false-hotspot term: undershoot in the ring is left
        to the body terms, so the term cannot be lowered by pulling the whole
        prediction below the target (the global level drop of the two-sided,
        scale-free ring-RC term at 168 h). In normalised activity units, like
        the region L1 terms it is weighed against. Summed over the batch and
        divided by the ring voxels of the batch, as the false-hotspot and
        region L1 terms are; 0 when no crop holds a ring.
        """
        if self.weight_ring_overshoot <= 0 or lesion_map is None:
            return pred.new_tensor(0.0)
        ring = self._peri_lesion_ring(pred, body_mask_5d, lesion_map)
        n_voxels = ring.sum()
        if n_voxels < 1:
            return pred.new_tensor(0.0)
        return (functional.relu(pred - target) * ring).sum() / n_voxels

    def _transport_loss(
        self, pred: Tensor, target: Tensor, body_mask_5d: Tensor
    ) -> Tensor:
        """Multi-scale earth mover's distance between prediction and target.

        Per sample over the body voxels, normalised by the sample's target
        activity, then averaged over the samples (see
        :mod:`spectro_nn.core.losses.transport`). Unlike the region terms it is
        not pooled over the batch: each crop weighs the same whatever its
        activity, so a 168 h crop counts as much as a 24 h one.
        """
        if self.weight_transport <= 0:
            return pred.new_tensor(0.0)
        return transport_loss(
            pred,
            target,
            body_mask_5d,
            sigmas=self.transport_sigmas,
            total_weight=self.transport_total_weight,
        )

    def _lesion_balance_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
        lesion_map: Tensor | None,
    ) -> Tensor:
        """Relative count imbalance of every lesion's neighbourhood, averaged.

        The neighbourhood is the lesion plus the ring of ``ring_steps`` steps
        nearer to it than to any other lesion; the signed sum of the error over
        it is divided by the lesion's reference counts (see
        :mod:`spectro_nn.core.losses.lesion_balance`). Activity moved inside
        the neighbourhood is free, activity created or deleted costs its size.
        Each lesion of the batch weighs the same; 0 when no crop holds a
        lesion of 1 ml or more.
        """
        if self.weight_lesion_balance <= 0 or lesion_map is None:
            return pred.new_tensor(0.0)
        return lesion_balance_loss(
            pred,
            target,
            self._lesion_5d(pred, lesion_map),
            body_mask_5d,
            steps=self.ring_steps,
        )

    def _lesion_5d(self, pred: Tensor, lesion_map: Tensor) -> Tensor:
        """Float lesion map as (B, 1, D, H, W), cropped to *pred*."""
        lesion_5d = self._ensure_single_channel_5d(
            lesion_map, name="lesion_map"
        ).float()
        return lesion_5d[:, :, : pred.shape[2], : pred.shape[3], : pred.shape[4]]

    def _peri_lesion_ring(
        self, pred: Tensor, body_mask_5d: Tensor, lesion_map: Tensor
    ) -> Tensor:
        """Float ring mask of :func:`peri_lesion_ring`, cropped to *pred*."""
        lesion_5d = self._lesion_5d(pred, lesion_map)
        return peri_lesion_ring(lesion_5d, body_mask_5d, self.ring_steps).to(pred.dtype)

    def _metabolic_fidelity_loss(
        self,
        pred: Tensor,
        target: Tensor,
        body_mask_5d: Tensor,
    ) -> Tensor:
        """Correlation + calibration against the target over body voxels.

        Grigas & Maskeliunas (2026), eq. 10-12, per sample then averaged::

            (1 - r) + |mu_t - mu_p| / (sd_t + eps) + |log((sd_t + eps) / (sd_p + eps))|

        One deliberate change: the bias is divided by the TARGET's spread, not
        the prediction's. Dividing by sd_p lets the network shrink that term by
        inflating its own output variance, and makes it explode for a net that
        starts near-constant (no global residual) — a z-scored bias against
        the fixed target has neither failure. The log term still charges any
        spread mismatch in both directions.

        Moments are mask-weighted sums rather than boolean indexing, so the
        term never syncs with the host. Samples with fewer than two body
        voxels are left out of the average; a batch with none returns 0.

        So are samples whose target is flat inside the body (coefficient of
        variation at most ``_FIDELITY_FLAT_CV``). The phantom targets are
        piecewise constant, so a crop that holds neither kidney nor lesion —
        the legs of a long whole-body volume — has sd_t = 0: correlation is
        undefined there and the bias term divides by eps, which measured
        ~7e4 on such a crop and, through gradient clipping, turned the whole
        step into this term. A flat target carries no pattern to correlate
        with; its level stays charged by the voxel-wise terms.
        """
        if self.weight_metabolic_fidelity <= 0:
            return pred.new_tensor(0.0)
        dims = (1, 2, 3, 4)
        pred = pred.float()
        target = target.float()
        weights = body_mask_5d.float().expand_as(pred)
        count = weights.sum(dim=dims)
        n = count.clamp_min(1.0)
        broadcast = (-1, 1, 1, 1, 1)

        pred_mean = (pred * weights).sum(dim=dims) / n
        target_mean = (target * weights).sum(dim=dims) / n
        pred_dev = (pred - pred_mean.view(broadcast)) * weights
        target_dev = (target - target_mean.view(broadcast)) * weights
        # eps**2 inside the root keeps d(sd)/d(var) finite on a flat volume.
        pred_sd = torch.sqrt(pred_dev.square().sum(dim=dims) / n + _FIDELITY_EPS**2)
        target_sd = torch.sqrt(target_dev.square().sum(dim=dims) / n + _FIDELITY_EPS**2)
        covariance = (pred_dev * target_dev).sum(dim=dims) / n

        correlation = covariance / (pred_sd * target_sd)
        bias = (target_mean - pred_mean).abs() / (target_sd + _FIDELITY_EPS)
        spread = torch.log((target_sd + _FIDELITY_EPS) / (pred_sd + _FIDELITY_EPS))
        per_sample = (1.0 - correlation) + bias + spread.abs()

        # target_sd is sqrt(var + eps**2), so a constant target sits at eps;
        # the 2 * eps floor also catches an all-zero one.
        informative = (
            target_sd > _FIDELITY_FLAT_CV * target_mean.abs() + 2 * _FIDELITY_EPS
        )
        valid = ((count >= 2) & informative).float()
        return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)

    def _focal_frequency_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """3D focal frequency loss (Jiang et al. 2021) over the whole patch.

        Squared distance between the orthonormal 3D spectra, each frequency
        weighted by its own distance to the power ``focal_frequency_alpha``,
        normalised to [0, 1] per sample and channel and held constant (no
        gradient) — so the frequencies the network currently gets most wrong
        dominate. ``alpha = 0`` is plain spectral MSE, which Parseval makes
        exactly the patch MSE.

        The FFT is linear, so one transform of the residual replaces two. It
        runs in float32: ``torch.fft`` has no half-precision kernels and the
        loss sees autocast activations under bf16 training.
        """
        if self.weight_focal_frequency <= 0:
            return pred.new_tensor(0.0)
        residual = pred.float() - target.float()
        spectrum = torch.fft.fftn(residual, dim=_SPATIAL_DIMS, norm="ortho")
        distance = spectrum.real.square() + spectrum.imag.square()
        with torch.no_grad():
            focus = distance.pow(self.focal_frequency_alpha / 2.0)
            peak = focus.amax(dim=_SPATIAL_DIMS, keepdim=True)
            focus = torch.where(peak > 0, focus / peak, torch.zeros_like(focus))
        return (focus * distance).mean()

    def _lesion_map_l1_losses(
        self,
        pred: Tensor,
        target: Tensor,
        lesion_map: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Kidney and lesion L1 derived from the multi-label lesion map.

        Args:
            pred:       Predicted volume (B, C, D, H, W).
            target:     Target volume (B, C, D, H, W).
            lesion_map: Multi-label lesion map (B, 1, D, H, W) or (B, D, H, W);
                label 1/2 = left/right kidney, >= 3 = individual lesions.

        Returns:
            Tuple ``(kidney_l1, lesion_l1)``; either term is 0.0 when its weight
            is disabled, the lesion map is absent, or the region is empty.
        """
        kidney_l1 = pred.new_tensor(0.0)
        lesion_l1 = pred.new_tensor(0.0)
        if lesion_map is None or (
            self.weight_l1_kidney <= 0 and self.weight_l1_lesion <= 0
        ):
            return kidney_l1, lesion_l1

        lesion_5d = self._ensure_single_channel_5d(
            lesion_map, name="lesion_map"
        ).float()
        lesion_5d = lesion_5d[:, :, : pred.shape[2], : pred.shape[3], : pred.shape[4]]

        if self.weight_l1_kidney > 0:
            kidney_labels = torch.tensor(
                LESION_MAP_KIDNEY_LABELS,
                device=lesion_5d.device,
                dtype=lesion_5d.dtype,
            )
            kidney_mask = torch.isin(lesion_5d, kidney_labels).float()
            kidney_l1 = self._region_l1_loss(pred, target, kidney_mask)

        if self.weight_l1_lesion > 0:
            lesion_mask = (lesion_5d >= LESION_MIN_LABEL).float()
            lesion_l1 = self._region_l1_loss(pred, target, lesion_mask)

        return kidney_l1, lesion_l1

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        seg: Tensor,
        body_mask: Tensor,
        lesion_map: Tensor | None = None,
    ) -> tuple[Tensor, LossComponents]:
        """Compute the combined PVC loss.

        Args:
            pred:      Predicted volume (B, C, D, H, W).
            target:    Ground-truth volume (B, C, D, H, W).
            seg:       Integer segmentation labels as (B, D, H, W) or
                (B, 1, D, H, W).
            body_mask: Binary body mask as (B, D, H, W) or
                (B, 1, D, H, W).
            lesion_map: Optional multi-label lesion map (B, 1, D, H, W) or
                (B, D, H, W) with label 1/2 = left/right kidney and >= 3 =
                individual lesions. When provided, drives the kidney and lesion
                region L1 terms, and refines the boundary RMSE mask so emphasis
                concentrates on voxels at both segmentation and lesion-map
                region boundaries.

        Returns:
            Tuple of ``(total_loss, components)`` where *total_loss* is the
            weighted scalar for backpropagation and *components* holds each
            individual term for logging.
        """
        if pred.ndim != 5 or target.ndim != 5:
            msg = (
                "pred and target must have shape (B, C, D, H, W), "
                f"got pred={tuple(pred.shape)}, target={tuple(target.shape)}"
            )
            raise ValueError(msg)
        if pred.shape[:2] != target.shape[:2]:
            msg = (
                "pred and target must share batch/channel dimensions, "
                f"got pred={tuple(pred.shape)}, target={tuple(target.shape)}"
            )
            raise ValueError(msg)

        seg_5d = self._ensure_single_channel_5d(seg, name="seg")
        body_mask_5d = self._ensure_single_channel_5d(
            body_mask,
            name="body_mask",
        ).float()
        pred, target, seg_5d, body_mask_5d = self._align_to_shared_spatial_shape(
            pred,
            target,
            seg_5d,
            body_mask_5d,
        )

        if pred.shape[0] != seg_5d.shape[0] or pred.shape[0] != body_mask_5d.shape[0]:
            msg = (
                "pred, seg, and body_mask must share batch dimension, "
                f"got pred={tuple(pred.shape)}, seg={tuple(seg_5d.shape)}, "
                f"body_mask={tuple(body_mask_5d.shape)}"
            )
            raise ValueError(msg)

        inv_body = 1.0 - body_mask_5d
        l1_body, l1_other = self._body_l1_losses(pred, target, body_mask_5d, inv_body)

        selected_t = torch.tensor(
            self.selected_indices, device=seg_5d.device, dtype=seg_5d.dtype
        )
        organ_binary = torch.isin(seg_5d, selected_t).float()
        if organ_binary.sum() < 1:
            warnings.warn(
                "PVCLoss: no voxels found for any selected organ label in this batch.",
                RuntimeWarning,
                stacklevel=2,
            )

        boundary_loss = self._boundary_loss(pred, target, organ_binary, lesion_map)
        gradient_loss, masked_gradient_loss = self._gradient_losses(
            pred, target, body_mask_5d
        )
        gaussblurred_gradient_loss = self._gaussblurred_gradient_loss(pred, target)
        rc_loss = self._rc_loss(pred, target, seg_5d, organ_binary)
        activity_conservation_loss = self._activity_conservation_loss(
            pred, target, body_mask_5d
        )
        kidney_l1_loss, lesion_l1_loss = self._lesion_map_l1_losses(
            pred, target, lesion_map
        )
        kidney_l2_loss, lesion_l2_loss = self._lesion_map_l2_losses(
            pred, target, lesion_map
        )
        l2_body, l2_other = self._body_l2_losses(pred, target, body_mask_5d, inv_body)
        false_hotspot_loss = self._false_hotspot_loss(
            pred, target, body_mask_5d, lesion_map
        )
        metabolic_fidelity_loss = self._metabolic_fidelity_loss(
            pred, target, body_mask_5d
        )
        focal_frequency_loss = self._focal_frequency_loss(pred, target)
        ring_rc_loss = self._ring_rc_loss(pred, target, body_mask_5d, lesion_map)
        ring_overshoot_loss = self._ring_overshoot_loss(
            pred, target, body_mask_5d, lesion_map
        )
        transport = self._transport_loss(pred, target, body_mask_5d)
        lesion_balance = self._lesion_balance_loss(
            pred, target, body_mask_5d, lesion_map
        )

        total_loss = (
            self.weight_l1_body * l1_body
            + self.weight_l1_other * l1_other
            + self.weight_boundary_rmse * boundary_loss
            + self.weight_gradient * gradient_loss
            + self.weight_gaussblurred_gradient * gaussblurred_gradient_loss
            + self.weight_rc * rc_loss
            + self.weight_activity_conservation * activity_conservation_loss
            + self.weight_masked_gradient * masked_gradient_loss
            + self.weight_l1_kidney * kidney_l1_loss
            + self.weight_l1_lesion * lesion_l1_loss
            + self.weight_l2_body * l2_body
            + self.weight_l2_other * l2_other
            + self.weight_l2_kidney * kidney_l2_loss
            + self.weight_l2_lesion * lesion_l2_loss
            + self.weight_false_hotspot * false_hotspot_loss
            + self.weight_metabolic_fidelity * metabolic_fidelity_loss
            + self.weight_focal_frequency * focal_frequency_loss
            + self.weight_ring_rc * ring_rc_loss
            + self.weight_ring_overshoot * ring_overshoot_loss
            + self.weight_transport * transport
            + self.weight_lesion_balance * lesion_balance
        )

        # One host round-trip for every scalar: each ``.item()`` is a device
        # sync, and this runs every training step.
        terms = torch.stack(
            [
                total_loss.detach(),
                l1_body.detach(),
                l1_other.detach(),
                boundary_loss.detach(),
                gradient_loss.detach(),
                gaussblurred_gradient_loss.detach(),
                rc_loss.detach(),
                activity_conservation_loss.detach(),
                masked_gradient_loss.detach(),
                kidney_l1_loss.detach(),
                lesion_l1_loss.detach(),
                l2_body.detach(),
                l2_other.detach(),
                kidney_l2_loss.detach(),
                lesion_l2_loss.detach(),
                false_hotspot_loss.detach(),
                metabolic_fidelity_loss.detach().to(total_loss.dtype),
                focal_frequency_loss.detach().to(total_loss.dtype),
                ring_rc_loss.detach().to(total_loss.dtype),
                ring_overshoot_loss.detach().to(total_loss.dtype),
                transport.detach().to(total_loss.dtype),
                lesion_balance.detach().to(total_loss.dtype),
            ]
        ).tolist()
        components = LossComponents(
            total=terms[0],
            l1_body=terms[1],
            l1_other=terms[2],
            boundary_rmse=terms[3],
            gradient=terms[4],
            gaussblurred_gradient=terms[5],
            rc=terms[6],
            activity_conservation=terms[7],
            masked_gradient=terms[8],
            l1_kidney=terms[9],
            l1_lesion=terms[10],
            l2_body=terms[11],
            l2_other=terms[12],
            l2_kidney=terms[13],
            l2_lesion=terms[14],
            false_hotspot=terms[15],
            metabolic_fidelity=terms[16],
            focal_frequency=terms[17],
            ring_rc=terms[18],
            ring_overshoot=terms[19],
            transport=terms[20],
            lesion_balance=terms[21],
        )

        return total_loss, components
