"""Separable 3D Gaussian blur and blurred-gradient similarity.

Shared by the gauss-blurred gradient *loss* (``PVCLoss``) and the matching
*metric* (``compute_gaussblurred_gradient``). Smoothing both volumes before
comparing their spatial gradients suppresses high-frequency noise, so the term
matches structural edges (organ/lesion boundaries) instead of fitting the
scanner noise texture the plain gradient loss chases.
"""

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional

from spectro_nn.core.labels import LESION_MAP_KIDNEY_LABELS, LESION_MIN_LABEL

#: Width of the peri-lesion ring in 6-connected dilation steps. The same three
#: steps as the dosimetry's marrow ring (``LESION_MARGIN_ITERS`` in
#: ``core.dosimetry.rois``), so the loss, the objective and the thesis's marrow
#: numbers describe the same voxels.
PERI_LESION_RING_STEPS = 3


def gaussian_kernel1d(
    sigma: float,
    radius: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return a normalised 1D Gaussian kernel of length ``2 * radius + 1``."""
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()


def gaussian_blur3d(
    volume: Tensor,
    sigma: float = 1.0,
    truncate: float = 2.0,
    padding: Literal["replicate", "zeros"] = "replicate",
) -> Tensor:
    """Separable 3D Gaussian blur over the spatial dims of a (B, C, D, H, W) volume.

    Applies three depthwise 1D convolutions (one per spatial axis); the
    smoothed volume keeps the input's shape.

    Args:
        volume:   Input volume (B, C, D, H, W).
        sigma:    Gaussian standard deviation in voxels. ``<= 0`` returns the
            input unchanged (blur disabled).
        truncate: Kernel radius as a multiple of ``sigma`` (radius =
            ``round(truncate * sigma)``, clamped to >= 1).
        padding:  ``replicate`` repeats the border voxels outward, so a smoothed
            image has no dark borders. ``zeros`` treats everything outside the
            volume as empty: the blur then never adds mass, and keeps all of
            it away from the border (the transport loss blurs a signed
            difference, where replicated border voxels would be invented
            activity).

    Returns:
        Blurred volume with the same shape and dtype as ``volume``.
    """
    if sigma <= 0.0:
        return volume

    radius = max(1, int(truncate * sigma + 0.5))
    channels = volume.shape[1]
    kernel = gaussian_kernel1d(sigma, radius, volume.device, volume.dtype)
    length = kernel.numel()

    # (axis, replicate-pad tuple) for depth, height, width. F.pad pads the last
    # three dims in (W, H, D) pair order.
    axis_specs = (
        (2, (0, 0, 0, 0, radius, radius)),
        (3, (0, 0, radius, radius, 0, 0)),
        (4, (radius, radius, 0, 0, 0, 0)),
    )
    blurred = volume
    for axis, pad in axis_specs:
        weight_shape = [1, 1, 1, 1, 1]
        weight_shape[axis] = length
        weight = kernel.view(weight_shape).expand(channels, 1, -1, -1, -1).contiguous()
        if padding == "zeros":
            # conv3d pads with zeros itself, without a padded copy.
            zero_pad = [0, 0, 0]
            zero_pad[axis - 2] = radius
            blurred = functional.conv3d(
                blurred, weight, padding=tuple(zero_pad), groups=channels
            )
        else:
            blurred = functional.conv3d(
                functional.pad(blurred, pad, mode="replicate"),
                weight,
                groups=channels,
            )
    return blurred


def gaussblurred_gradient_l1(
    prediction: Tensor,
    target: Tensor,
    sigma: float = 1.0,
    truncate: float = 2.0,
) -> Tensor:
    """L1 difference of spatial gradients after Gaussian smoothing.

    Both volumes are blurred with the same Gaussian, then the mean L1 distance
    between their forward-difference gradients along the depth, height, and width
    axes is returned. Lower is better; identical (pre-blur) inputs give 0.

    Args:
        prediction: Predicted volume (B, C, D, H, W).
        target:     Ground-truth volume with the same shape.
        sigma:      Gaussian standard deviation in voxels (see ``gaussian_blur3d``).
        truncate:   Kernel radius multiple (see ``gaussian_blur3d``).

    Returns:
        Scalar gradient-difference loss.
    """
    pred_b = gaussian_blur3d(prediction, sigma, truncate)
    tgt_b = gaussian_blur3d(target, sigma, truncate)

    pred_dz = pred_b[:, :, 1:, :, :] - pred_b[:, :, :-1, :, :]
    pred_dy = pred_b[:, :, :, 1:, :] - pred_b[:, :, :, :-1, :]
    pred_dx = pred_b[:, :, :, :, 1:] - pred_b[:, :, :, :, :-1]
    tgt_dz = tgt_b[:, :, 1:, :, :] - tgt_b[:, :, :-1, :, :]
    tgt_dy = tgt_b[:, :, :, 1:, :] - tgt_b[:, :, :, :-1, :]
    tgt_dx = tgt_b[:, :, :, :, 1:] - tgt_b[:, :, :, :, :-1]

    return (
        functional.l1_loss(pred_dz, tgt_dz)
        + functional.l1_loss(pred_dy, tgt_dy)
        + functional.l1_loss(pred_dx, tgt_dx)
    ) / 3.0


def separable_max_pool3d(volume: Tensor, radius: int) -> Tensor:
    """Cubic-window 3D max-pool as three 1D passes, one per spatial axis.

    Identical output to ``max_pool3d(kernel_size=2 * radius + 1, stride=1,
    padding=radius)`` — a max over a box is separable — at ``3 * (2r + 1)``
    taps per voxel instead of ``(2r + 1) ** 3``. At the radius the Dice window
    uses (8) that is 51 taps against 4913, which is the difference between a
    minute and a fraction of a second per volume on CPU.

    Args:
        volume: Input volume (B, C, D, H, W).
        radius: Half-width of the window. ``<= 0`` returns the input unchanged.

    Returns:
        Max-pooled volume with the same shape as ``volume``.
    """
    if radius <= 0:
        return volume
    kernel = 2 * radius + 1
    axes = (
        ((kernel, 1, 1), (radius, 0, 0)),
        ((1, kernel, 1), (0, radius, 0)),
        ((1, 1, kernel), (0, 0, radius)),
    )
    out = volume
    for kernel_size, padding in axes:
        out = functional.max_pool3d(
            out, kernel_size=kernel_size, stride=1, padding=padding
        )
    return out


def cross_dilate3d(mask: Tensor, steps: int) -> Tensor:
    """Binary dilation with the 6-connected element, repeated ``steps`` times.

    Each step takes the maximum over a voxel and its six face neighbours, so
    ``steps`` steps reach every voxel within city-block distance ``steps`` —
    the voxels of ``core.dosimetry.rois._dilate_mask`` on ``(B, C, D, H, W)``
    tensors. Max-pooling pads with ``-inf``, so nothing wraps around an edge.

    Args:
        mask: Float mask (B, C, D, H, W), 1 inside.
        steps: Number of dilation steps; ``<= 0`` returns the input unchanged.

    Returns:
        Dilated float mask with the same shape.
    """
    out = mask
    for _ in range(max(0, steps)):
        out = _cross_max3d(out)
    return out


def _cross_max3d(volume: Tensor) -> Tensor:
    """Maximum over a voxel and its six face neighbours (one dilation step)."""
    return torch.maximum(
        torch.maximum(
            functional.max_pool3d(volume, (3, 1, 1), stride=1, padding=(1, 0, 0)),
            functional.max_pool3d(volume, (1, 3, 1), stride=1, padding=(0, 1, 0)),
        ),
        functional.max_pool3d(volume, (1, 1, 3), stride=1, padding=(0, 0, 1)),
    )


def peri_lesion_ring(
    lesion_map: Tensor, body: Tensor, steps: int = PERI_LESION_RING_STEPS
) -> Tensor:
    """Body tissue within ``steps`` 6-connected steps outside any lesion.

    The shell where a lesion's residual spill-out lands. Lesion voxels (labels
    ``>= LESION_MIN_LABEL``) and kidney voxels (labels 1/2) are left out: both
    have their own target activity, so only tissue whose reference is the
    background remains.

    Args:
        lesion_map: Lesion label map (B, 1, D, H, W).
        body: Body mask with the same layout, > 0 inside.
        steps: Ring width in dilation steps.

    Returns:
        Boolean ring mask (B, 1, D, H, W); all False without lesions.
    """
    lesion = lesion_map >= LESION_MIN_LABEL
    kidney = (lesion_map == LESION_MAP_KIDNEY_LABELS[0]) | (
        lesion_map == LESION_MAP_KIDNEY_LABELS[1]
    )
    grown = cross_dilate3d(lesion.float(), steps) > 0
    return grown & ~lesion & ~kidney & (body > 0)


def peri_lesion_neighbourhoods(
    lesion_map: Tensor, body: Tensor, steps: int = PERI_LESION_RING_STEPS
) -> Tensor:
    """Label of the nearest lesion for every lesion voxel and ring voxel.

    The neighbourhood of lesion ``l`` is the lesion itself plus the part of
    :func:`peri_lesion_ring` that is closer to it (in 6-connected steps) than
    to any other lesion; a ring voxel within reach of two lesions at the same
    distance goes to the higher label. The neighbourhoods are disjoint, so
    counts shifted between two lesions' rings are not counted twice.

    Args:
        lesion_map: Lesion label map (B, 1, D, H, W); labels ``>=
            LESION_MIN_LABEL`` are lesions, 1 and 2 are the kidneys.
        body: Body mask with the same layout, > 0 inside.
        steps: Ring width in dilation steps.

    Returns:
        Float label map (B, 1, D, H, W): the lesion's label inside its
        neighbourhood, 0 elsewhere (outside the body, in a kidney, or out of
        reach of every lesion).
    """
    lesion = lesion_map >= LESION_MIN_LABEL
    kidney = (lesion_map == LESION_MAP_KIDNEY_LABELS[0]) | (
        lesion_map == LESION_MAP_KIDNEY_LABELS[1]
    )
    labels = torch.where(lesion, lesion_map, torch.zeros_like(lesion_map))
    for _ in range(max(0, steps)):
        labels = torch.where(labels > 0, labels, _cross_max3d(labels))
    keep = (labels > 0) & ~kidney & (body > 0)
    return torch.where(keep, labels, torch.zeros_like(labels))
