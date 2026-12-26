"""Count (total-activity) renormalization: factor, bounds, feather, masking.

A single source of truth for the per-voxel multiplier that rescales a
prediction so its summed counts match a reference (the input image) over a
scope. Shared by pure inference (numpy) and the evaluator (torch, via squeezed
numpy) so the saved prediction and the scored prediction get an identical map.

The multiplier is:
  * a constant ``factor`` everywhere               (global apply), or
  * ``1 + (factor - 1) * w`` inside/around the body (in-scope apply), where
    ``w`` feathers from 1 at the body surface to 0 over ``feather_voxels``, and
    is additionally multiplied by ``w`` when values should fade to zero outside.

A degenerate (~0 prediction sum) or out-of-bounds factor yields an all-ones map
(no-op) so a broken prediction is never silently scaled to look plausible.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_EPS = 1e-8


def feather_weight(mask: np.ndarray, feather_voxels: float) -> np.ndarray:
    """Weight map: 1.0 inside ``mask``, smoothly tapering to 0.0 outside.

    ``feather_voxels == 0`` returns the hard mask. Otherwise the weight falls
    from 1 at the surface to 0 at ``feather_voxels`` away with a smootherstep,
    so there is no kink at either end.
    """
    if feather_voxels <= 0.0:
        return mask.astype(np.float32)
    from scipy.ndimage import distance_transform_edt

    dist = distance_transform_edt(~mask).astype(np.float32)
    w = np.clip(1.0 - dist / float(feather_voxels), 0.0, 1.0)
    return (w * w * w * (w * (w * 6.0 - 15.0) + 10.0)).astype(np.float32)


def _scope_mask(
    pred_shape: tuple[int, ...],
    body: np.ndarray | None,
    scope: str,
    body_mask_key: str,
) -> np.ndarray:
    """Boolean mask the count sum is taken over (body or whole volume)."""
    if scope == "body":
        if body is not None:
            return np.squeeze(np.asarray(body)) > 0
        logger.warning(
            "renorm scope=body but body mask '%s' is absent; using whole volume.",
            body_mask_key,
        )
    return np.ones(pred_shape, dtype=bool)


def count_rescale_multiplier(
    pred: np.ndarray,
    reference: np.ndarray,
    body: np.ndarray | None,
    *,
    scope: str,
    apply_in_scope: bool,
    feather_voxels: float,
    zero_outside: bool,
    factor_bounds: tuple[float, float],
    body_mask_key: str = "body_mask",
) -> np.ndarray:
    """Per-voxel multiplier so ``pred * map`` matches ``reference`` counts.

    Returns an all-ones map (no-op) when the factor is degenerate (~0 prediction
    sum) or falls outside ``factor_bounds``. ``pred``/``reference``/``body`` are
    squeezed to a common spatial shape.
    """
    pred = np.squeeze(np.asarray(pred, dtype=np.float32))
    ref = np.squeeze(np.asarray(reference, dtype=np.float32))

    mask = _scope_mask(pred.shape, body, scope, body_mask_key)
    pred_sum = float(pred[mask].sum())
    ref_sum = float(ref[mask].sum())
    if abs(pred_sum) < _EPS:
        logger.warning("prediction sum ~0 in renorm scope; skipping rescale.")
        return np.ones_like(pred)

    factor = ref_sum / pred_sum
    lo, hi = factor_bounds
    if not (lo <= factor <= hi):
        logger.warning(
            "count-renorm factor %.3f outside [%.2f, %.2f] — likely a broken "
            "prediction rather than a global bias; skipping rescale.",
            factor,
            lo,
            hi,
        )
        return np.ones_like(pred)

    logger.info(
        "count-renorm factor=%.4f scope=%s apply_in_scope=%s feather=%.1f "
        "zero_outside=%s",
        factor,
        scope,
        apply_in_scope,
        feather_voxels,
        zero_outside,
    )
    if not apply_in_scope:
        return np.full_like(pred, factor)

    # In-scope application: full factor inside the body, tapering to 1.0 over the
    # feather band so the out-of-body scale is continuous with the skin.
    w = feather_weight(mask, feather_voxels)
    multiplier = 1.0 + (factor - 1.0) * w
    if zero_outside:
        multiplier = multiplier * w
    return multiplier.astype(np.float32)
