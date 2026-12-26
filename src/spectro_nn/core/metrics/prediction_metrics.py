"""Metrics over an already-saved prediction volume.

Torch math only: no file I/O, no aggregation policy, no CLI. Used by the
``eval-preds`` workflow, which recomputes metrics from stored NPZs rather than
re-running the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from spectro_nn.core.dosimetry.grid import VOXEL_VOLUME_ML
from spectro_nn.core.labels import TOTALSEG_BONE_LABELS, TOTALSEG_KIDNEY_LABELS
from spectro_nn.core.metrics.metrics import DiceRegion


def _to_5d(arr: np.ndarray) -> np.ndarray:
    """Ensure array is (1, 1, D, H, W) and C-contiguous."""
    while arr.ndim < 5:
        arr = arr[np.newaxis]
    return np.ascontiguousarray(arr)


@dataclass(frozen=True)
class LesionMapRegions:
    """Masks the lesion-map block derives from ``lesion_maps``.

    Labels: 1/2 = left/right kidney, >= 3 = individual lesions. Every mask is
    boolean — each metric that reads one binarizes it anyway.
    """

    lesion_5d: torch.Tensor
    background: torch.Tensor
    """Uniform tissue a margin away from every structure (background COV)."""
    kidney: torch.Tensor
    kidney_bg: torch.Tensor
    kidney_ring_bg: torch.Tensor
    """Body minus the kidneys dilated by the CNR radius."""
    lesion: torch.Tensor
    lesion_bg: torch.Tensor
    lesion_ring_bg: torch.Tensor
    other: torch.Tensor
    """Body voxels with lesion-map label 0: the objective's false-positive area."""
    has_lesions: bool
    dice: dict[str, DiceRegion | None]
    """Per-region Dice masks, keyed ``kidney`` / ``lesion`` / ``map``; a region
    absent from the map has no entry and scores NaN."""
    lesion_labels: tuple[tuple[float, int], ...]
    """``(label, voxel count)`` of every individual lesion, in label order."""
    kidney_labels: tuple[tuple[str, float], ...]
    """``(block name, label)`` of each kidney present in the map."""


@dataclass(frozen=True)
class SampleRegions:
    """Every mask one sample's metrics read, built once by :func:`sample_regions`.

    They depend on the ground-truth masks alone, never on the scored volume,
    so the prediction and its input baseline share one set — and the
    dilations behind them, the bulk of the work, run once per sample.
    """

    body_5d: torch.Tensor
    body_bool: torch.Tensor
    body_np_bool: np.ndarray
    whole_volume: torch.Tensor
    kidney_seg: torch.Tensor
    kidney_seg_bg: torch.Tensor
    bone_seg: torch.Tensor
    lesion_map: LesionMapRegions | None


def sample_regions(
    tgt: torch.Tensor,
    body_5d: torch.Tensor,
    body_np_sq: np.ndarray,
    seg_5d: torch.Tensor,
    seg: torch.Tensor,
    lesion_t: torch.Tensor | None,
    cnr_dilation_radius: int,
) -> SampleRegions:
    """Build the masks :func:`volume_metrics` scores every volume of a sample in."""
    body_bool = body_5d > 0
    kidney_seg = torch.isin(
        seg_5d, torch.tensor(TOTALSEG_KIDNEY_LABELS, dtype=seg.dtype)
    )
    bone_seg = torch.isin(seg_5d, torch.tensor(TOTALSEG_BONE_LABELS, dtype=seg.dtype))
    return SampleRegions(
        body_5d=body_5d,
        body_bool=body_bool,
        body_np_bool=body_np_sq > 0,
        whole_volume=torch.ones_like(tgt).bool(),
        kidney_seg=kidney_seg,
        kidney_seg_bg=body_bool & ~kidney_seg,
        bone_seg=bone_seg,
        lesion_map=(
            None
            if lesion_t is None
            else lesion_map_regions(
                tgt.shape, body_bool, body_5d, lesion_t, cnr_dilation_radius
            )
        ),
    )


def lesion_map_regions(
    shape: torch.Size,
    body_bool: torch.Tensor,
    body_5d: torch.Tensor,
    lesion_t: torch.Tensor,
    cnr_dilation_radius: int,
) -> LesionMapRegions:
    """The lesion-map half of :func:`sample_regions`."""
    from spectro_nn.core.metrics import (
        dice_region,
        dilate_mask,
        uniform_background_mask,
    )

    lesion_5d = lesion_t.unsqueeze(1) if lesion_t.ndim == 4 else lesion_t
    kidney = (lesion_t == 1) | (lesion_t == 2)
    lesion = lesion_t >= 3
    has_kidney = bool(kidney.any())
    has_lesions = bool(lesion.any())
    # Ring-exclusion CNR, matching Evaluator._fill_kidney_region_metrics
    # exactly: signal = the ORIGINAL mask, background = body minus the dilated
    # mask so partial-volume spillover in the buffer ring stays out of the
    # background std. Passing the dilated mask as the signal instead pulled the
    # region mean down toward the ring's intermediate activity and reported a
    # 3-9x smaller CNR under the same key name as the evaluator's — and the
    # divergence grew with the radius, so two eval-preds runs at different
    # --cnr-dilation-radius were not comparable to each other either.
    kidney_ring = dilate_mask(kidney, cnr_dilation_radius).bool()
    lesion_ring = dilate_mask(lesion, cnr_dilation_radius).bool()

    # Per-region Dice, each thresholded against its own region peak (see
    # ``Evaluator._region_blocks``): the kidneys are far hotter than most
    # lesions, so a threshold taken from the union is set by kidney and small
    # lesions never clear it. NaN when the region is absent, so the patient
    # drops out of the cohort mean instead of scoring 0.
    # Each region's window excludes the other one — see Evaluator._region_blocks
    # and compute_dice_map's exclude_mask. Without it a lesion inside a kidney
    # scored the same whether the prediction was perfect or had erased it.
    dice: dict[str, DiceRegion | None] = {}
    for name, region, other, present in (
        ("kidney", kidney, lesion, has_kidney),
        ("lesion", lesion, kidney, has_lesions),
    ):
        if present:
            dice[name] = dice_region(
                region.float(), shape, body_mask=body_5d, exclude_mask=other.float()
            )
    dice["map"] = dice_region((kidney | lesion).float(), shape, body_mask=body_5d)

    labels, counts = torch.unique(lesion_5d[lesion_5d > 2], return_counts=True)
    return LesionMapRegions(
        lesion_5d=lesion_5d,
        background=uniform_background_mask(body_5d, lesion_t > 0),
        kidney=kidney,
        kidney_bg=body_bool & ~kidney,
        kidney_ring_bg=body_bool & ~kidney_ring,
        lesion=lesion,
        lesion_bg=body_bool & ~lesion,
        lesion_ring_bg=body_bool & ~lesion_ring,
        other=body_bool & (lesion_t == 0),
        has_lesions=has_lesions,
        dice=dice,
        lesion_labels=tuple(
            (float(label), int(count))
            for label, count in zip(labels.tolist(), counts.tolist(), strict=True)
        ),
        kidney_labels=tuple(
            (name, label)
            for name, label in (("kidney_left", 1.0), ("kidney_right", 2.0))
            if bool((lesion_5d == label).any())
        ),
    )


def volume_metrics(
    pred: torch.Tensor, tgt: torch.Tensor, regions: SampleRegions
) -> dict[str, float]:
    """Compute all scalar metrics for one (volume, target) pair. Returns flat dict."""
    from skimage.metrics import structural_similarity

    from spectro_nn.core.metrics import (
        compute_background_leakage,
        compute_ccc_region,
        compute_cnr_region,
        compute_gaussblurred_gradient,
        compute_hotcore_rc,
        compute_nmae_body,
        compute_pearson_region,
        compute_recovery_coefficient,
        compute_vaa,
        compute_voxelwise_rc,
        compute_wasserstein_region,
    )

    body_5d, body_bool = regions.body_5d, regions.body_bool
    m: dict[str, float] = {}

    p_sq = pred.numpy().squeeze()
    t_sq = tgt.numpy().squeeze()
    dr = float(t_sq.max() - t_sq.min()) or 1.0
    # One pass: with full=True skimage returns the same mean SSIM it would
    # return alone, alongside the map the body mean is taken from.
    mssim, ssim_map = structural_similarity(p_sq, t_sq, data_range=dr, full=True)  # type: ignore[misc]
    m["ssim"] = float(mssim)
    mask_sq = regions.body_np_bool
    m["ssim_body"] = (
        float(ssim_map[mask_sq].mean()) if mask_sq.any() else float(ssim_map.mean())
    )

    m["vaa"] = float(
        compute_vaa(pred, tgt, relative_tolerance=0.05, body_mask=body_5d).item()
    )
    m["nmae_body"] = float(compute_nmae_body(pred, tgt, body_5d).item())
    m["gaussblurred_gradient"] = float(compute_gaussblurred_gradient(pred, tgt).item())
    m["pearson_body"] = float(compute_pearson_region(pred, tgt, body_5d).item())
    m["ccc_body"] = float(compute_ccc_region(pred, tgt, body_5d).item())
    m["wasserstein_body"] = float(compute_wasserstein_region(pred, tgt, body_5d).item())
    m["background_leakage"] = float(
        compute_background_leakage(pred, tgt, body_5d).item()
    )

    whole_volume = regions.whole_volume
    m["rc_global"] = float(compute_recovery_coefficient(pred, tgt, whole_volume).item())
    # The error-side counterpart of rc_global, and what
    # objective_weights.global_nmae charges. Present here so a run scored by
    # `spectro eval-preds` carries the same term as one scored by the
    # evaluator: without it the two paths' metrics.json for one model differ
    # by a term, and objective_service.common_term_weights then drops it for
    # every run in the comparison.
    m["nmae_global"] = float(compute_nmae_body(pred, tgt, whole_volume).item())
    m["rc_body"] = float(compute_recovery_coefficient(pred, tgt, body_bool).item())
    m["rc_body_voxel"] = float(compute_voxelwise_rc(pred, tgt, body_bool).item())
    m["rc_body_hotcore"] = float(compute_hotcore_rc(pred, tgt, body_bool).item())
    m["rc_kidney"] = float(
        compute_recovery_coefficient(pred, tgt, regions.kidney_seg).item()
    )
    m["rc_bone"] = float(
        compute_recovery_coefficient(pred, tgt, regions.bone_seg).item()
    )
    m["cnr_kidney_seg"] = float(
        compute_cnr_region(pred, regions.kidney_seg, regions.kidney_seg_bg).item()
    )

    # Dice requires the ground-truth lesion map (kidney + lesion regions); it is
    # omitted for this sample when no lesion map is present, matching the
    # skip-on-missing-optional-array pattern used for the other lesion-map
    # metrics below.
    if regions.lesion_map is not None:
        m.update(_lesion_map_volume_metrics(pred, tgt, regions.lesion_map))
        m.update(_per_lesion_map_blocks(pred, tgt, body_bool, regions.lesion_map))
        m["dice"] = m["dice_map"]

    return m


_NAN_LESION_MAP_KEYS = (
    "cnr_map_lesion",
    "cnr_map_lesion_dilation",
    "cnr_match_lesion",
    "contrast_lesion",
    "contrast_recovery_lesion",
    "false_hotspot",
    "overshoot_other",
    "rc_map_lesion",
    "rc_map_lesion_voxel",
    "rc_map_lesion_hotcore",
    "nmae_map_lesion",
    "cnr_map_combined",
)


def _lesion_map_volume_metrics(
    pred: torch.Tensor, tgt: torch.Tensor, regions: LesionMapRegions
) -> dict[str, float]:
    """Kidney/lesion region metrics from the multi-label lesion map."""
    from spectro_nn.core.metrics import (
        compute_background_cov,
        compute_cnr_region,
        compute_contrast_ratio,
        compute_contrast_recovery,
        compute_false_hotspot,
        compute_hotcore_rc,
        compute_nmae_body,
        compute_recovery_coefficient,
        compute_voxelwise_rc,
        dice_score,
    )

    m: dict[str, float] = {}
    # Noise: COV of the prediction over the uniform tissue, a margin away from
    # every labelled structure and the skin. Matches Evaluator._background_cov.
    m["background_cov"] = float(compute_background_cov(pred, regions.background).item())
    kidney, kidney_bg = regions.kidney, regions.kidney_bg
    cnr_kidney = compute_cnr_region(pred, kidney, kidney_bg)
    m["cnr_map_kidney"] = float(cnr_kidney.item())
    # Signal = the ORIGINAL mask; see lesion_map_regions on the ring.
    m["cnr_map_kidney_dilation"] = float(
        compute_cnr_region(pred, kidney, regions.kidney_ring_bg).item()
    )
    m["rc_map_kidney"] = float(compute_recovery_coefficient(pred, tgt, kidney).item())
    m["rc_map_kidney_voxel"] = float(compute_voxelwise_rc(pred, tgt, kidney).item())
    m["rc_map_kidney_hotcore"] = float(compute_hotcore_rc(pred, tgt, kidney).item())
    m["nmae_map_kidney"] = float(compute_nmae_body(pred, tgt, kidney).item())

    cnr_kidney_target = compute_cnr_region(tgt, kidney, kidney_bg)
    m["cnr_match_kidney"] = float((cnr_kidney - cnr_kidney_target).abs().item())
    m["contrast_kidney"] = float(compute_contrast_ratio(pred, kidney, kidney_bg).item())
    m["contrast_recovery_kidney"] = float(
        compute_contrast_recovery(pred, tgt, kidney, kidney_bg).item()
    )

    if regions.has_lesions:
        lesion, lesion_bg = regions.lesion, regions.lesion_bg
        cnr_lesion = compute_cnr_region(pred, lesion, lesion_bg)
        m["cnr_map_lesion"] = float(cnr_lesion.item())
        m["cnr_map_lesion_dilation"] = float(
            compute_cnr_region(pred, lesion, regions.lesion_ring_bg).item()
        )
        m["rc_map_lesion"] = float(
            compute_recovery_coefficient(pred, tgt, lesion).item()
        )
        m["rc_map_lesion_voxel"] = float(compute_voxelwise_rc(pred, tgt, lesion).item())
        m["rc_map_lesion_hotcore"] = float(compute_hotcore_rc(pred, tgt, lesion).item())
        m["nmae_map_lesion"] = float(compute_nmae_body(pred, tgt, lesion).item())
        cnr_lesion_target = compute_cnr_region(tgt, lesion, lesion_bg)
        m["cnr_match_lesion"] = float((cnr_lesion - cnr_lesion_target).abs().item())
        m["contrast_lesion"] = float(
            compute_contrast_ratio(pred, lesion, lesion_bg).item()
        )
        m["contrast_recovery_lesion"] = float(
            compute_contrast_recovery(pred, tgt, lesion, lesion_bg).item()
        )
        m["false_hotspot"] = float(compute_false_hotspot(pred, tgt, lesion_bg).item())
        # The objective's false-positive term: overshoot where the lesion map
        # is label 0 — kidneys excluded, unlike ``false_hotspot`` above.
        m["overshoot_other"] = float(
            compute_false_hotspot(pred, tgt, regions.other).item()
        )

        cnr_k = m.get("cnr_map_kidney", float("nan"))
        cnr_l = m["cnr_map_lesion"]
        m["cnr_map_combined"] = (
            (cnr_k + cnr_l) / 2.0
            if not (np.isnan(cnr_k) or np.isnan(cnr_l))
            else float("nan")
        )
    else:
        for k in _NAN_LESION_MAP_KEYS:
            m[k] = float("nan")

    for name in ("kidney", "lesion"):
        m[f"dice_{name}"] = (
            float(dice_score(pred, regions.dice[name]).item())
            if name in regions.dice
            else float("nan")
        )
    m["dice_map"] = float(dice_score(pred, regions.dice["map"]).item())
    return m


def single_lesion_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    body_bool: torch.Tensor,
    lesion_mask: torch.Tensor,
    n_voxels: int,
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> dict[str, float]:
    """Compute metrics for one individual lesion label.

    ``volume_ml`` and the ``*_smaller_{1,5,10}ml`` size buckets use the shared
    SPECT grid (``core.dosimetry.grid.VOXEL_VOLUME_ML``) so the evaluator, the
    ``eval-preds`` path and the dosimetry CLI all agree on what a millilitre is.
    """
    from spectro_nn.core.metrics import (
        compute_cnr_region,
        compute_nmae_body,
        compute_recovery_coefficient,
    )

    lesion_volume_ml = n_voxels * voxel_volume_ml

    rc_lesion = compute_recovery_coefficient(pred, target, lesion_mask.bool())
    nmae_lesion = compute_nmae_body(pred, target, lesion_mask)
    cnr_lesion = compute_cnr_region(pred, lesion_mask, body_bool & ~lesion_mask.bool())

    metrics: dict[str, float] = {
        "rc_lesionmap": float(rc_lesion.item()),
        "nmae_map": float(nmae_lesion.item()),
        "cnr_map": float(cnr_lesion.item()),
        "volume_ml": round(lesion_volume_ml, 2),
    }
    for size_threshold in [1.0, 5.0, 10.0]:
        if lesion_volume_ml < size_threshold:
            metrics[f"rc_lesionmap_smaller_{size_threshold}ml"] = float(
                rc_lesion.item()
            )
            metrics[f"nmae_smaller_{size_threshold}ml"] = float(nmae_lesion.item())
            metrics[f"cnr_smaller_{size_threshold}ml"] = float(cnr_lesion.item())
    return metrics


def _per_lesion_map_blocks(
    pred: torch.Tensor,
    target: torch.Tensor,
    body_bool: torch.Tensor,
    regions: LesionMapRegions,
) -> dict[str, float]:
    """Return flat per-organ blocks metrics (left/right kidney, individual lesions).

    Each organ's mask is rebuilt here rather than kept in ``regions``: one
    full-volume mask per lesion, for dozens of lesions, is gigabytes.
    """
    from spectro_nn.core.metrics import (
        compute_nmae_body,
        compute_recovery_coefficient,
    )

    lesion_5d = regions.lesion_5d
    m: dict[str, float] = {}

    for name, label in regions.kidney_labels:
        kidney_mask = (lesion_5d == label).float()
        rc = compute_recovery_coefficient(pred, target, kidney_mask.bool())
        nmae = compute_nmae_body(pred, target, kidney_mask)
        m[f"{name}_rc_lesionmap"] = float(rc.item())
        m[f"{name}_nmae_map"] = float(nmae.item())

    for lesion_idx, (label, n_voxels) in enumerate(regions.lesion_labels, 1):
        lesion_mask = (lesion_5d == label).float()
        lesion_metrics = single_lesion_metrics(
            pred, target, body_bool, lesion_mask, n_voxels
        )
        for k, v in lesion_metrics.items():
            m[f"lesion_{lesion_idx}_{k}"] = v
    return m
