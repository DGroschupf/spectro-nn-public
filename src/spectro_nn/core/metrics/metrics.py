"""Tensor-based evaluation metrics for 3D medical image restoration."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

from spectro_nn.core.filters import gaussblurred_gradient_l1, separable_max_pool3d


def compute_vaa(
    prediction: Tensor,
    target: Tensor,
    relative_tolerance: float = 0.05,
    body_mask: Tensor | None = None,
) -> Tensor:
    """Return the percentage of voxels with ``|pred - target| / |target| < tol``.

    Only voxels with ``|target| > 1e-8`` (inside ``body_mask`` when given) count.
    See docs/evaluation_metrics.md (VAA).

    Returns:
        Percentage in ``[0, 100]``; NaN when no voxel counts. Not measured is never
        the best score.

    Raises:
        ValueError: If ``relative_tolerance`` is not strictly positive.
    """
    if relative_tolerance <= 0.0:
        raise ValueError(f"relative_tolerance must be > 0, got {relative_tolerance!r}")

    if body_mask is not None:
        relevant_mask = (target.abs() > 1e-8) & (body_mask > 0).expand_as(target)
    else:
        relevant_mask = target.abs() > 1e-8
    n_relevant = relevant_mask.sum()

    if n_relevant == 0:
        return prediction.new_tensor(float("nan"))

    rel_error = (prediction - target).abs() / (target.abs() + 1e-8)
    within_tolerance = (rel_error < relative_tolerance) & relevant_mask
    return 100.0 * within_tolerance.sum().float() / n_relevant.float()


def compute_nmae_body(
    prediction: Tensor,
    target: Tensor,
    body_mask: Tensor,
) -> Tensor:
    """Return ``mean(|pred - target|) / (mean(|target|) + eps)`` inside the body.

    A ratio of means, not a mean of per-voxel ratios. See
    docs/evaluation_metrics.md (NMAE).

    Returns:
        Scalar in ``[0, inf)``; NaN when ``body_mask`` selects no voxel, so an
        unmeasured region drops out of a cohort mean.
    """
    mask_bool = (body_mask > 0).expand_as(prediction)
    n = mask_bool.sum()

    if n == 0:
        return prediction.new_tensor(float("nan"))

    pred_roi = prediction[mask_bool]
    target_roi = target[mask_bool]
    mae = (pred_roi - target_roi).abs().mean()
    target_mean = target_roi.abs().mean()
    return mae / (target_mean + 1e-8)


def _as_float64(values: Tensor) -> Tensor:
    """Cast to float64, moving off Apple's MPS first (Metal has no float64)."""
    if values.device.type == "mps":
        values = values.cpu()
    return values.double()


def _region_values(
    prediction: Tensor, target: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor] | None:
    """Masked voxel values of both volumes in float64, or None when empty.

    Float64 because the moments below are sums over millions of body voxels,
    where float32 loses the digits a correlation near 1 is made of.
    """
    mask_bool = (mask > 0).expand_as(prediction)
    if mask_bool.sum() == 0:
        return None
    return _as_float64(prediction[mask_bool]), _as_float64(target[mask_bool])


def compute_pearson_region(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """Pearson correlation between prediction and target over the masked voxels.

    Blind to scale and offset by construction: a prediction at twice the true
    activity scores 1.0. Read it next to :func:`compute_ccc_region`, which is
    not — the gap between the two is the calibration error.

    Returns:
        Scalar in [-1, 1]; nan when the mask is empty or either volume is
        constant over it (the correlation is undefined, not zero).
    """
    values = _region_values(prediction, target, mask)
    if values is None:
        return prediction.new_tensor(float("nan"))
    pred_roi, target_roi = values
    pred_dev = pred_roi - pred_roi.mean()
    target_dev = target_roi - target_roi.mean()
    denominator = torch.sqrt(pred_dev.square().sum() * target_dev.square().sum())
    if denominator == 0:
        return prediction.new_tensor(float("nan"))
    return ((pred_dev * target_dev).sum() / denominator).to(prediction.dtype)


def compute_ccc_region(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """Lin's concordance correlation coefficient over the masked voxels.

    CCC = 2 cov(p, t) / (var(p) + var(t) + (mean(p) - mean(t))^2), with
    population moments. 1 only when the prediction equals the target voxel
    for voxel; correlation, a global bias and a spread mismatch all pull it
    down — the one number for "right pattern AND right uptake level".

    Returns:
        Scalar in [-1, 1]; nan when the mask is empty or both volumes are
        constant and equal over it.
    """
    values = _region_values(prediction, target, mask)
    if values is None:
        return prediction.new_tensor(float("nan"))
    pred_roi, target_roi = values
    pred_mean = pred_roi.mean()
    target_mean = target_roi.mean()
    covariance = ((pred_roi - pred_mean) * (target_roi - target_mean)).mean()
    denominator = (
        (pred_roi - pred_mean).square().mean()
        + (target_roi - target_mean).square().mean()
        + (pred_mean - target_mean).square()
    )
    if denominator == 0:
        return prediction.new_tensor(float("nan"))
    return (2.0 * covariance / denominator).to(prediction.dtype)


def compute_wasserstein_region(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """Return the 1-Wasserstein distance of the masked values over ``mean(|target|)``.

    Compares the two value distributions and ignores where each value sits. See
    docs/evaluation_metrics.md (Normalized Wasserstein-1).

    Returns:
        Scalar in ``[0, inf)``; NaN when the mask is empty.
    """
    values = _region_values(prediction, target, mask)
    if values is None:
        return prediction.new_tensor(float("nan"))
    pred_roi, target_roi = values
    distance = (torch.sort(pred_roi).values - torch.sort(target_roi).values).abs()
    return (distance.mean() / (target_roi.abs().mean() + 1e-8)).to(prediction.dtype)


def compute_background_leakage(
    prediction: Tensor,
    target: Tensor,
    body_mask: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Return predicted activity outside the body, relative to the in-body target.

    ``mean(|pred[~body]|) / (mean(|target[body]|) + eps)``, ideal 0. See
    docs/evaluation_metrics.md (Background leakage).

    Returns:
        Scalar ``>= 0``; 0.0 without out-of-body voxels, NaN when the in-body
        target is about 0.
    """
    body_bool = (body_mask > 0).expand_as(prediction)
    outside = ~body_bool

    n_outside = outside.sum()
    if n_outside == 0:
        return prediction.new_tensor(0.0)

    ref = target[body_bool].abs().mean() if body_bool.any() else target.new_tensor(0.0)
    if ref < eps:
        return prediction.new_tensor(float("nan"))

    leak = prediction[outside].abs().mean()
    return leak / (ref + eps)


def compute_false_hotspot(
    prediction: Tensor,
    target: Tensor,
    non_lesion_mask: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Return the positive overshoot inside ``non_lesion_mask``, relative to target.

    ``mean(relu(pred - target)[mask]) / (mean(|target[mask]|) + eps)``, ideal 0.
    See docs/evaluation_metrics.md (False hotspot).

    Returns:
        Scalar ``>= 0``; 0.0 for an empty mask, NaN when the target there is
        about 0.
    """
    mask_bool = (non_lesion_mask > 0).expand_as(prediction)
    n = mask_bool.sum()
    if n == 0:
        return prediction.new_tensor(0.0)

    ref = target[mask_bool].abs().mean()
    if ref < eps:
        return prediction.new_tensor(float("nan"))

    overshoot = functional.relu(prediction - target)[mask_bool].mean()
    return overshoot / (ref + eps)


def compute_cnr_region(
    image: Tensor,
    region_mask: Tensor,
    background_mask: Tensor,
) -> Tensor:
    """Return ``abs(mean(region) - mean(background)) / std(background)`` of ``image``.

    Returns:
        Scalar ``>= 0``; NaN when either mask is empty or the background standard
        deviation is about 0.
    """
    region_bool = region_mask.bool().view(-1)
    bg_bool = background_mask.bool().view(-1)
    image_flat = image.view(-1)

    if region_bool.sum() == 0 or bg_bool.sum() == 0:
        return image.new_tensor(float("nan"))

    image_region = image_flat[region_bool]
    image_bg = image_flat[bg_bool]

    std_bg = image_bg.std()
    if std_bg < 1e-12:
        return image.new_tensor(float("nan"))

    return ((image_region.mean() - image_bg.mean()).abs() / (std_bg + 1e-8)).clamp(
        min=0.0
    )


def compute_contrast_ratio(
    image: Tensor,
    region_mask: Tensor,
    background_mask: Tensor,
) -> Tensor:
    """Region-to-background mean activity ratio (noise-blind contrast).

    ``C = mean(image[region]) / mean(image[background])``

    Unlike CNR, the denominator is background *activity*, not its noise, so this
    is not gamed by oversmoothing the background. It measures the separation of
    activity levels a partial-volume effect smears out.

    Args:
        image:           Activity map to measure contrast on (any shape).
        region_mask:     Boolean or float mask selecting the signal region.
        background_mask: Boolean or float mask selecting the background.

    Returns:
        Scalar contrast ratio. NaN if either region is empty or the background
        mean is near zero.
    """
    region_bool = region_mask.bool().view(-1)
    bg_bool = background_mask.bool().view(-1)
    image_flat = image.view(-1)

    if region_bool.sum() == 0 or bg_bool.sum() == 0:
        return image.new_tensor(float("nan"))

    mean_bg = image_flat[bg_bool].mean()
    if mean_bg.abs() < 1e-8:
        return image.new_tensor(float("nan"))

    return image_flat[region_bool].mean() / mean_bg


def compute_contrast_recovery(
    prediction: Tensor,
    target: Tensor,
    region_mask: Tensor,
    background_mask: Tensor,
) -> Tensor:
    """Return ``contrast_ratio(pred) / contrast_ratio(target)``, ideal 1.

    Invariant to a global activity rescale. See docs/evaluation_metrics.md
    (Contrast and contrast recovery).

    Returns:
        Scalar; NaN when either contrast is undefined or the target contrast is
        about 0.
    """
    c_pred = compute_contrast_ratio(prediction, region_mask, background_mask)
    c_tgt = compute_contrast_ratio(target, region_mask, background_mask)
    if torch.isnan(c_pred) or torch.isnan(c_tgt) or c_tgt.abs() < 1e-8:
        return prediction.new_tensor(float("nan"))
    return c_pred / c_tgt


def count_rescale_factor(
    image: Tensor,
    reference: Tensor,
    mask: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Scale factor that matches ``image``'s summed counts to ``reference``.

    Returns ``sum(reference) / sum(image)`` (optionally restricted to ``mask``),
    so ``image * factor`` has the same total activity as ``reference``. Returns
    ``1.0`` when the image sum is ~0 (nothing to rescale).

    Args:
        image:     Volume to be rescaled (e.g. the prediction).
        reference: Volume whose total counts to match (e.g. the input image).
        mask:      Optional region the sums are taken over (bool or float).
        eps:       Guard against division by a near-zero image sum.
    """
    if mask is not None:
        mask_f = mask.float()
        ref_sum = (reference * mask_f).sum()
        img_sum = (image * mask_f).sum()
    else:
        ref_sum = reference.sum()
        img_sum = image.sum()
    if img_sum.abs() < eps:
        return image.new_tensor(1.0)
    return ref_sum / img_sum


def padded_bbox(mask: Tensor, pad: int) -> tuple[slice, slice, slice] | None:
    """Spatial bounding box of ``mask > 0``, grown by ``pad`` and clipped.

    Taken over every batch and channel entry of a (..., D, H, W) mask, so one
    box serves the whole tensor. ``None`` when the mask is empty.
    """
    occupied = (mask > 0).reshape(-1, *mask.shape[-3:]).any(dim=0)
    box = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        hits = torch.nonzero(occupied.any(dim=others)).flatten()
        if hits.numel() == 0:
            return None
        start = max(int(hits[0]) - pad, 0)
        stop = min(int(hits[-1]) + pad + 1, occupied.shape[axis])
        box.append(slice(start, stop))
    return box[0], box[1], box[2]


def dilate_mask(mask: Tensor, radius: int = 2) -> Tensor:
    """Morphological dilation of a binary mask via 3D max-pooling.

    Only the mask's bounding box grown by ``radius`` is pooled: no voxel
    outside it has a mask voxel within reach, and inside it the pooling
    window never needs anything beyond the box but zeros, which cannot win a
    max over the window's own non-negative centre. The result is identical to
    pooling the whole volume, at a fraction of the cost for a kidney- or
    lesion-sized mask (a 46 x 35 x 70 box instead of 213 x 204 x 204 voxels).

    Args:
        mask:   Float or bool mask (B, 1, D, H, W).
        radius: Dilation radius in voxels. Kernel size = 2 * radius + 1.

    Returns:
        Dilated float mask (B, 1, D, H, W) with values in {0.0, 1.0}.
    """
    mask_f = mask.float()
    if radius <= 0:
        return mask_f.clamp(0.0, 1.0)
    out = torch.zeros_like(mask_f)
    box = padded_bbox(mask_f, radius)
    if box is not None:
        region = (..., *box)
        out[region] = separable_max_pool3d(mask_f[region], radius).clamp(0.0, 1.0)
    return out


# Margin (voxels) kept between the uniform background region and every hot
# structure or the skin. 5 voxels = 20 mm on the 4 mm grid, about one
# reconstructed FWHM of 177Lu SPECT, so spill-out has died down before the
# region starts and the spread left in it is noise.
BACKGROUND_COV_MARGIN_VOXELS = 5

# Below this many voxels a standard deviation is not a noise measurement.
BACKGROUND_COV_MIN_VOXELS = 100


def uniform_background_mask(
    body_mask: Tensor,
    structure_mask: Tensor,
    margin: int = BACKGROUND_COV_MARGIN_VOXELS,
) -> Tensor:
    """Body voxels at least ``margin`` voxels from any structure and the skin.

    ``erode(body, margin) & ~dilate(structures, margin)``, both with a cubic
    window. The erosion is the dilation of the complement; ``max_pool3d`` pads
    with -inf, so the volume border does not erode the body — where the field
    of view cuts through the patient there is no skin edge to stay away from.

    Args:
        body_mask:      Body mask (B, 1, D, H, W); > 0 = body.
        structure_mask: Every labelled hot structure (kidneys, lesions).
        margin:         Distance in voxels; 0 returns ``body & ~structures``.

    Returns:
        Boolean mask (B, 1, D, H, W).
    """
    body = body_mask > 0
    structures = structure_mask > 0
    result = torch.zeros(
        torch.broadcast_shapes(body.shape, structures.shape),
        dtype=torch.bool,
        device=body.device,
    )
    # Only body voxels can be in the region, and every pooling window around
    # one stays inside the body's box grown by the margin — so pooling that
    # box gives the whole-volume answer. The complement of the body fills the
    # whole volume, so dilate_mask's own cropping cannot help it.
    box = padded_bbox(body, margin)
    if box is None:
        return result
    region = (..., *box)
    body_box = body[region]
    outside_dilated = dilate_mask((~body_box).float(), margin).bool()
    structures_dilated = dilate_mask(structures[region].float(), margin).bool()
    result[region] = body_box & ~outside_dilated & ~structures_dilated
    return result


def compute_background_cov(
    image: Tensor,
    background_mask: Tensor,
    min_voxels: int = BACKGROUND_COV_MIN_VOXELS,
) -> Tensor:
    """Return ``std(image[region]) / mean(image[region])`` over a uniform background.

    Use the region from :func:`uniform_background_mask`. Reference-free: the ratio
    of the prediction's and the input's COV is the noise reduction. See
    docs/evaluation_metrics.md (Background COV).

    Returns:
        Scalar ``>= 0``, ideal 0; NaN when the region has fewer than
        ``min_voxels`` voxels or a non-positive mean.
    """
    mask_bool = (background_mask > 0).expand_as(image)
    if int(mask_bool.sum()) < max(min_voxels, 2):
        return image.new_tensor(float("nan"))

    # float64: a std over millions of near-equal values is a small difference
    # of large sums.
    values = _as_float64(image[mask_bool])
    mean = values.mean()
    if mean <= 1e-8:
        return image.new_tensor(float("nan"))
    # Population std (correction=0), so the bias/noise split of the docstring
    # is an identity, not an approximation in 1/n.
    return (values.std(correction=0) / mean).to(image.device, image.dtype)


def compute_recovery_coefficient(
    prediction: Tensor,
    target: Tensor,
    organ_mask: Tensor,
) -> Tensor:
    """Recovery Coefficient (RC) for an organ region.

    RC = mean(prediction[organ]) / mean(target[organ]).
    Ideal value is 1.0 (perfect recovery).

    Args:
        prediction: Predicted volume (B, C, D, H, W).
        target:     Ground-truth volume with same shape.
        organ_mask: Boolean or float mask; > 0 = organ region.

    Returns:
        Scalar RC. Returns nan if the organ region is empty or target sum
        is near zero (< 1e-8).
    """
    mask_bool = organ_mask.bool()
    if mask_bool.sum() == 0:
        return prediction.new_tensor(float("nan"))

    pred_vals = prediction[mask_bool.expand_as(prediction)]
    target_vals = target[mask_bool.expand_as(target)]

    if target_vals.sum() < 1e-8:
        return prediction.new_tensor(float("nan"))

    pred_mean = pred_vals.mean()
    target_mean = target_vals.mean()

    return pred_mean / (target_mean + 1e-8)


def compute_voxelwise_rc(
    prediction: Tensor,
    target: Tensor,
    organ_mask: Tensor,
    floor_fraction: float = 0.05,
) -> Tensor:
    """Mean per-voxel recovery ratio ``pred / target`` over an organ region.

    The region-mean RC (:func:`compute_recovery_coefficient`) divides two means,
    so a clipped hot core is averaged away by the surrounding bulk and the RC
    still reads ~1. This averages the ratio *at each voxel* instead, so a voxel
    where the peak is capped (pred ≪ target) pulls the value down directly —
    exactly the failure a saturating output activation / unit-range clip
    produces.

    Only voxels with ``target > floor_fraction * max(target[organ])`` are
    counted, so near-zero voxels (whose ratio is noise) do not dominate.

    Args:
        prediction:     Predicted volume (B, C, D, H, W).
        target:         Ground-truth volume with the same shape.
        organ_mask:     Boolean or float mask; > 0 = organ region.
        floor_fraction: Relative activity floor (fraction of the region's peak
            target) below which a voxel is excluded.

    Returns:
        Scalar mean voxel ratio. Ideal 1.0. nan if the region is empty or no
        voxel clears the floor.
    """
    mask_bool = organ_mask.bool()
    if mask_bool.sum() == 0:
        return prediction.new_tensor(float("nan"))

    expanded = mask_bool.expand_as(target)
    target_vals = target[expanded]
    pred_vals = prediction[expanded]

    target_max = target_vals.max()
    if target_max < 1e-8:
        return prediction.new_tensor(float("nan"))

    keep = target_vals > (floor_fraction * target_max)
    if keep.sum() == 0:
        return prediction.new_tensor(float("nan"))

    ratio = pred_vals[keep] / (target_vals[keep] + 1e-8)
    return ratio.mean()


def compute_hotcore_rc(
    prediction: Tensor,
    target: Tensor,
    organ_mask: Tensor,
    hot_quantile: float = 0.99,
) -> Tensor:
    """Region RC restricted to the hottest target voxels (the "hot core").

    ``RC = mean(pred[hot]) / mean(target[hot])`` where ``hot`` is the subset of
    the organ region whose target is at or above its ``hot_quantile`` quantile.
    This measures recovery of the peak uptake specifically — the part a
    unit-range clip or a bounded output activation destroys while the whole-
    region mean RC stays near 1.

    Args:
        prediction:   Predicted volume (B, C, D, H, W).
        target:       Ground-truth volume with the same shape.
        organ_mask:   Boolean or float mask; > 0 = organ region.
        hot_quantile: Quantile of the region's target defining the hot core
            (0.99 = top 1% of region voxels).

    Returns:
        Scalar hot-core RC. Ideal 1.0. nan if the region is empty or its target
        sum is near zero.
    """
    mask_bool = organ_mask.bool()
    if mask_bool.sum() == 0:
        return prediction.new_tensor(float("nan"))

    expanded = mask_bool.expand_as(target)
    target_vals = target[expanded]
    pred_vals = prediction[expanded]

    if target_vals.sum() < 1e-8:
        return prediction.new_tensor(float("nan"))

    threshold = _quantile(target_vals, hot_quantile)

    hot = target_vals >= threshold
    if hot.sum() == 0:
        return prediction.new_tensor(float("nan"))

    return pred_vals[hot].mean() / (target_vals[hot].mean() + 1e-8)


def compute_gaussblurred_gradient(
    prediction: Tensor,
    target: Tensor,
    sigma: float = 1.0,
    truncate: float = 2.0,
) -> Tensor:
    """Gauss-blurred spatial-gradient agreement (lower is better, 0 = ideal).

    Mirrors the ``gaussblurred_gradient`` training-loss term: both volumes are
    Gaussian-smoothed to suppress high-frequency noise, then the mean L1 distance
    between their forward-difference gradients is returned. Reported as an
    evaluation metric so the noise-robust edge fidelity the loss optimises is
    also measurable at validation time.

    Args:
        prediction: Predicted volume (B, C, D, H, W).
        target:     Ground-truth volume with the same shape.
        sigma:      Gaussian standard deviation in voxels.
        truncate:   Kernel radius as a multiple of ``sigma``.

    Returns:
        Scalar blurred-gradient L1 distance.
    """
    return gaussblurred_gradient_l1(prediction, target, sigma, truncate)


# Fixed-threshold VOI rule for the Dice prediction mask: a predicted voxel
# counts as "hot" once it reaches this fraction of the volume's robust maximum.
# 0.4 mirrors the clinical 40 %-of-SUVmax lesion delineation rule (EANM: 41 %).
DICE_THRESHOLD_FRACTION: float = 0.4

# Quantile used as a stand-in for max() when thresholding, so that a single hot
# voxel cannot set the threshold for the whole volume. >= 1.0 uses the true max.
DICE_ROBUST_MAX_QUANTILE: float = 0.999

# Radius (voxels) of the neighbourhood around a region that Dice is scored in.
# Both the threshold and the overlap are confined to it, so a hotter structure
# elsewhere in the body cannot be swept into the predicted mask -- without this
# a dim lesion scores near zero purely because the kidneys are brighter. Large
# enough that a prediction spilling past the region is still counted against it.
DICE_WINDOW_DILATION: int = 8

# torch.quantile rejects inputs above this size, so larger volumes take the
# rank-select path instead.
_QUANTILE_MAX_ELEMENTS: int = 16_777_216


def _quantile(values: Tensor, quantile: float) -> float:
    """``quantile`` of ``values``, exact and deterministic at any size.

    ``torch.quantile`` interpolates but caps its input at
    ``_QUANTILE_MAX_ELEMENTS``; above that the nearest-rank value via
    ``kthvalue`` is used instead of a random subsample, so the same volume
    always yields the same threshold.
    """
    flat = values.float().contiguous().view(-1)
    if flat.numel() > _QUANTILE_MAX_ELEMENTS:
        k = max(1, min(flat.numel(), round(quantile * flat.numel())))
        return float(flat.kthvalue(k).values.item())
    return float(torch.quantile(flat, quantile).item())


def _robust_max(values: Tensor, quantile: float) -> float:
    """``values``' maximum, or its ``quantile`` when a robust stand-in is asked for."""
    flat = values.float().contiguous().view(-1)
    if flat.numel() == 0:
        return 0.0
    if quantile >= 1.0:
        return float(flat.max().item())
    return _quantile(flat, quantile)


def _dice_window(
    region_bool: Tensor,
    body_bool: Tensor | None,
    dilation: int,
    exclude_bool: Tensor | None = None,
) -> Tensor:
    """Float mask of the neighbourhood Dice is scored in, shaped like the region.

    ``exclude_bool`` removes other labelled VOIs from the neighbourhood. The
    region's own voxels are never excluded, even where the two masks overlap.
    """
    if dilation <= 0:
        window = (
            torch.ones_like(region_bool, dtype=torch.float32)
            if body_bool is None
            else body_bool.float()
        )
    else:
        as_5d = region_bool.float()
        squeezed = as_5d.ndim < 5
        if squeezed:
            as_5d = as_5d.reshape(1, 1, *as_5d.shape[-3:])
        dilated = dilate_mask(as_5d, dilation)
        window = dilated.reshape(region_bool.shape) if squeezed else dilated
        if body_bool is not None:
            window = window * body_bool.float()
    if exclude_bool is not None:
        keep = ~(exclude_bool.bool() & ~region_bool)
        window = window * keep.to(window.dtype)
    return window


def _is_enclosed_by(region_bool: Tensor, exclude_bool: Tensor) -> bool:
    """True when most of ``region_bool``'s immediate boundary is excluded VOI.

    Checks the one-voxel shell around the region, not the dilated scoring
    window: a lesion sitting *inside* a kidney has a shell made entirely of
    kidney, while a kidney that merely *contains* a lesion has a shell of
    ordinary soft tissue and stays measurable.
    """
    as_5d = region_bool.float()
    squeezed = as_5d.ndim < 5
    if squeezed:
        as_5d = as_5d.reshape(1, 1, *as_5d.shape[-3:])
    shell = (dilate_mask(as_5d, 1) - as_5d).clamp(0.0, 1.0)
    shell = shell.reshape(region_bool.shape) if squeezed else shell
    shell_bool = shell > 0.5
    total = shell_bool.sum()
    if total == 0:
        return False
    enclosed = (shell_bool & exclude_bool.expand_as(shell_bool)).sum()
    return bool((enclosed.float() / total.float()) > 0.5)


def compute_dice_map(
    prediction: Tensor,
    region_active: Tensor,
    body_mask: Tensor | None = None,
    threshold_fraction: float = DICE_THRESHOLD_FRACTION,
    robust_max_quantile: float = DICE_ROBUST_MAX_QUANTILE,
    window_dilation: int = DICE_WINDOW_DILATION,
    exclude_mask: Tensor | None = None,
) -> Tensor:
    """Return the Dice overlap of the prediction's hot region with ``region_active``.

    The prediction is thresholded at ``threshold_fraction`` of its robust peak
    inside ``region_active`` (the 40 %-of-max VOI rule), and scoring is confined
    to a ``window_dilation`` neighbourhood of the region within ``body_mask``. See
    docs/evaluation_metrics.md (Dice) for the formula and why.

    Args:
        prediction: Predicted volume, any shape, on the target's intensity scale.
        region_active: Binary mask of the scored region, used as given.
        body_mask: Restricts region and scoring to body voxels when given.
        threshold_fraction: Fraction of the robust peak above which a voxel is hot.
        robust_max_quantile: Quantile standing in for the peak (``>= 1`` uses the
            true maximum).
        window_dilation: Radius in voxels of the scoring window; 0 scores the
            whole body.
        exclude_mask: Other labelled regions removed from the window, so a
            brighter neighbour cannot join the predicted mask. The region's own
            voxels are never excluded.

    Returns:
        Dice in ``[0, 1]``: 0.0 when the body or region is empty or the prediction
        is zero across the region; NaN when the window holds nothing outside the
        region, so no prediction could score below 1.
    """
    region = dice_region(
        region_active,
        prediction.shape,
        body_mask=body_mask,
        window_dilation=window_dilation,
        exclude_mask=exclude_mask,
    )
    return dice_score(
        prediction,
        region,
        threshold_fraction=threshold_fraction,
        robust_max_quantile=robust_max_quantile,
    )


@dataclass(frozen=True)
class DiceRegion:
    """The prediction-independent half of :func:`compute_dice_map`.

    Region, scoring window and enclosure depend on the ground-truth masks
    alone, and the window's dilation is the expensive part — so a caller
    scoring several volumes against one ground truth (a prediction and its
    input baseline) builds this once with :func:`dice_region` and hands it to
    :func:`dice_score` for each.
    """

    target_binary: Tensor
    region_bool: Tensor
    window: Tensor
    enclosed: bool


def dice_region(
    region_active: Tensor,
    shape: torch.Size,
    body_mask: Tensor | None = None,
    window_dilation: int = DICE_WINDOW_DILATION,
    exclude_mask: Tensor | None = None,
) -> DiceRegion | None:
    """Masks :func:`dice_score` needs for ``region_active``; see compute_dice_map.

    ``shape`` is the shape of the volumes that will be scored — the body mask
    is broadcast to it, as ``compute_dice_map`` broadcasts it to the prediction.
    ``None`` when the body or the region is empty, which scores 0.0.
    """
    target_binary = (region_active > 0.5).float()

    body_bool: Tensor | None = None
    if body_mask is not None:
        body_bool = (body_mask > 0).expand(shape)
        if not bool(body_bool.any()):
            return None
        target_binary = target_binary * body_bool.float()

    region_bool = target_binary > 0.5
    if not bool(region_bool.any()):
        return None

    exclude_bool = None if exclude_mask is None else exclude_mask > 0.5
    window = _dice_window(region_bool, body_bool, window_dilation, exclude_bool)
    # An ENCLOSED region has no measurable Dice. When the region's own boundary
    # shell is another labelled VOI — a lesion inside a kidney — the two ways
    # this metric could see an error are both shut off: the threshold is a
    # fraction of the prediction's OWN peak inside the region, so replacing the
    # lesion's activity with the kidney's rescales the threshold with it and
    # still scores 1.0; and spill into the enclosing organ lands in the
    # excluded part of the window, so over-segmentation is invisible too.
    # Measured on an 80-cubed phantom, perfect / erased / 50%-under-recovered /
    # 2x-smeared all score exactly 1.0. That is not agreement, it is an absent
    # measurement, so report nan and let the patient drop out of the cohort
    # (recovery of the activity itself is what the RC metrics are for) rather
    # than contribute a confident number carrying no information.
    enclosed = exclude_bool is not None and _is_enclosed_by(region_bool, exclude_bool)
    return DiceRegion(
        target_binary=target_binary,
        region_bool=region_bool,
        window=window,
        enclosed=enclosed,
    )


def dice_score(
    prediction: Tensor,
    region: DiceRegion | None,
    threshold_fraction: float = DICE_THRESHOLD_FRACTION,
    robust_max_quantile: float = DICE_ROBUST_MAX_QUANTILE,
) -> Tensor:
    """Dice of ``prediction`` against a prepared :class:`DiceRegion`.

    Same value as :func:`compute_dice_map` with the arguments the region was
    built from.
    """
    if region is None:
        return prediction.new_tensor(0.0)
    robust_max = _robust_max(
        prediction.expand_as(region.region_bool)[region.region_bool],
        robust_max_quantile,
    )
    if robust_max <= 1e-8:
        # The prediction recovered nothing in the region, so it has no hot core
        # to threshold against. Without this guard the threshold would be 0.0,
        # marking every body voxel hot and reporting a spurious overlap.
        return prediction.new_tensor(0.0)
    if region.enclosed:
        return prediction.new_tensor(float("nan"))

    hot = prediction >= threshold_fraction * robust_max
    pred_binary = hot.float() * region.window

    intersection = (pred_binary * region.target_binary).sum()
    denominator = pred_binary.sum() + region.target_binary.sum()
    return (2.0 * intersection + 1e-7) / (denominator + 1e-7)
