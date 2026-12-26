"""ROI masks and shape metrics for red-bone-marrow and kidney dosimetry.

Pure geometry over label volumes: which voxels form each ROI, the activity
they hold, and the surface/volume descriptors used to read a partial-volume
effect. No file I/O and no fitting (see ``core.dosimetry.curves``). The ROIs
are one per lesion (plus a ``_margin3`` sibling with its dilation ring), the
kidneys, lesion-bearing marrow with the lesion removed (``_margin3`` also
removes the ring), clean vertebrae and the red-marrow unions. The full
catalogue: docs/cli/dosimetry.md (ROI construction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spectro_nn.core.dosimetry.grid import (
    VOXEL_SPACING_MM,
    VOXEL_VOLUME_ML,
)
from spectro_nn.core.labels import LESION_MIN_LABEL

# ``lesion_map`` labels: 1/2 are left/right kidney, >= 3 are lesions
# (spectro_nn.core.labels; re-exported here for the dosimetry callers).


KIDNEY_LABEL_NAMES: dict[int, str] = {1: "kidney_left", 2: "kidney_right"}


# TotalSegmentator ``segmentation`` labels for the kidneys (same convention as
# spectro_nn.core.labels.TOTALSEG_KIDNEY_LABELS) — used when there is no
# ``lesion_map`` to fall back on, e.g. real patient data with no lesion
# annotations at all.
TOTALSEG_KIDNEY_LABEL_NAMES: dict[int, str] = {2: "kidney_right", 3: "kidney_left"}


# 6-connectivity dilation steps used for the ``*_margin3`` marrow siblings.
LESION_MARGIN_ITERS = 3


# TotalSegmentator marrow-bearing bones: sacrum (25) + vertebrae S1..C1 (26-50).
# Deliberately excludes skull/femur/humerus (mostly yellow marrow in adults, and
# the labels cover the whole bone including the shaft) and ribs/sternum/scapula
# (one to two voxels thick at this grid, so partial-volume effects dominate).
_VERTEBRA_ORDER = (
    "S1",
    "L5",
    "L4",
    "L3",
    "L2",
    "L1",
    "T12",
    "T11",
    "T10",
    "T9",
    "T8",
    "T7",
    "T6",
    "T5",
    "T4",
    "T3",
    "T2",
    "T1",
    "C7",
    "C6",
    "C5",
    "C4",
    "C3",
    "C2",
    "C1",
)


MARROW_LABEL_NAMES: dict[int, str] = {
    25: "sacrum",
    **{26 + i: f"vertebrae_{name}" for i, name in enumerate(_VERTEBRA_ORDER)},
}


MARROW_BONE_LABELS: tuple[int, ...] = tuple(sorted(MARROW_LABEL_NAMES))


# The union of every marrow bone in the segmentation — the patient-level red
# marrow. The lesion-bearing subset is a *separate* ROI whose name carries the
# bones it covers (``red_bone_marrow_l4``), so the two can never be confused:
# before, the aggregate was the lesion-bearing union under this name, which on a
# single-lesion patient made ``red_bone_marrow`` a byte-identical copy of one
# vertebra.
AGGREGATE_ROI = "red_bone_marrow"


MARGIN_SUFFIX = f"_margin{LESION_MARGIN_ITERS}"


CLEAN_VERTEBRAE_PREFIX = "clean_vertebrae_"


ALL_CLEAN_VERTEBRAES = "all_clean_vertebraes"


KIDNEYS_ROI = "kidneys"


def _dilate_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Binary-dilate a 3D bool mask with a 6-connected element, without wraparound."""
    out = mask
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            out
            | padded[2:, 1:-1, 1:-1]
            | padded[:-2, 1:-1, 1:-1]
            | padded[1:-1, 2:, 1:-1]
            | padded[1:-1, :-2, 1:-1]
            | padded[1:-1, 1:-1, 2:]
            | padded[1:-1, 1:-1, :-2]
        )
    return out


def _bone_short_name(bone: str) -> str:
    """``vertebrae_L4`` -> ``l4``, ``sacrum`` -> ``sacrum``."""
    return bone.removeprefix("vertebrae_").lower()


def lesion_bearing_roi_name(bones: list[str]) -> str:
    """ROI key for the union of *bones*, e.g. ``red_bone_marrow_l4``."""
    return "_".join([AGGREGATE_ROI, *(_bone_short_name(b) for b in bones)])


def _add_marrow_pair(
    masks: dict[str, np.ndarray],
    name: str,
    bone: np.ndarray,
    lesion_all: np.ndarray,
    lesion_margin: np.ndarray,
) -> None:
    """Add a marrow ROI and its ring-removed ``_margin{n}`` sibling.

    Every lesion voxel is subtracted, not just the lesion inside this bone: a
    neighbouring lesion spills in as well.
    """
    masks[name] = bone & ~lesion_all
    masks[f"{name}{MARGIN_SUFFIX}"] = bone & ~lesion_margin


@dataclass(frozen=True)
class RoiSet:
    """ROI masks, the marrow bones found, and the aggregate ROI keys."""

    masks: dict[str, np.ndarray]
    lesion_bearing_bones: list[str]
    marrow_bones: list[str]
    lesion_bearing_roi: str | None = None
    whole_marrow_roi: str | None = None


def _lesion_masks(lesion_map: np.ndarray) -> dict[str, np.ndarray]:
    """One mask per ``lesion_map`` label >= ``LESION_MIN_LABEL``.

    Each lesion also gets a ``_margin{LESION_MARGIN_ITERS}`` sibling: the
    lesion mask dilated by ``LESION_MARGIN_ITERS`` voxels, representing the
    lesion plus its surrounding ring.
    """
    labels = sorted(int(v) for v in np.unique(lesion_map) if v >= LESION_MIN_LABEL)
    masks: dict[str, np.ndarray] = {}
    for lbl in labels:
        name = f"lesion_{lbl - LESION_MIN_LABEL + 1}"
        mask = lesion_map == lbl
        masks[name] = mask
        masks[f"{name}{MARGIN_SUFFIX}"] = _dilate_mask(mask, LESION_MARGIN_ITERS)
    return masks


def _kidney_masks(lesion_map: np.ndarray) -> dict[str, np.ndarray]:
    """One mask per kidney label present in ``lesion_map`` (1=left, 2=right)."""
    return {
        name: mask
        for label, name in KIDNEY_LABEL_NAMES.items()
        if (mask := lesion_map == label).any()
    }


def _totalseg_kidney_masks(segmentation: np.ndarray) -> dict[str, np.ndarray]:
    """Kidney masks from TotalSegmentator ``segmentation`` labels 2/3.

    Fallback for data with no ``lesion_map`` (e.g. real patient scans with no
    lesion annotations at all) — the only source of kidney anatomy left.
    """
    return {
        name: mask
        for label, name in TOTALSEG_KIDNEY_LABEL_NAMES.items()
        if (mask := segmentation == label).any()
    }


def _marrow_roi_set(
    seg: np.ndarray,
    lesion_all: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[str], list[str], str | None]:
    """Marrow masks, bones present, lesion-bearing bones, lesion-bearing ROI key.

    Also emits ``clean_vertebrae_*`` for every bone that does **not** overlap
    a lesion, and ``all_clean_vertebraes`` as their union.
    """
    lesion_margin = (
        _dilate_mask(lesion_all, LESION_MARGIN_ITERS)
        if lesion_all.any()
        else lesion_all
    )
    masks: dict[str, np.ndarray] = {}
    present: list[str] = []
    bearing: list[str] = []
    whole = np.zeros_like(lesion_all)
    bearing_union = np.zeros_like(lesion_all)
    clean_union = np.zeros_like(lesion_all)

    for label in MARROW_BONE_LABELS:
        bone = seg == label
        if not bone.any():
            continue
        name = MARROW_LABEL_NAMES[label]
        present.append(name)
        whole |= bone
        if (bone & lesion_all).any():
            bearing.append(name)
            bearing_union |= bone
            _add_marrow_pair(masks, f"{name}_marrow", bone, lesion_all, lesion_margin)
        else:
            # Non-lesion-bearing bone: emit as clean_vertebrae_X.
            clean_name = f"{CLEAN_VERTEBRAE_PREFIX}{_bone_short_name(name)}"
            masks[clean_name] = bone
            clean_union |= bone

    # Aggregate of all non-lesion-bearing vertebrae.
    if clean_union.any():
        masks[ALL_CLEAN_VERTEBRAES] = clean_union

    bearing_roi = lesion_bearing_roi_name(bearing) if bearing else None
    if bearing_roi is not None:
        _add_marrow_pair(masks, bearing_roi, bearing_union, lesion_all, lesion_margin)
    if present:
        _add_marrow_pair(masks, AGGREGATE_ROI, whole, lesion_all, lesion_margin)

    return masks, present, bearing, bearing_roi


def build_roi_masks(data: dict[str, np.ndarray]) -> RoiSet:
    """Build lesion ROIs, per-bone marrow ROIs and the two marrow aggregates.

    Per-bone marrow ROIs are emitted only for bones that overlap at least one
    lesion voxel. ``red_bone_marrow`` spans every marrow bone the segmentation
    holds — the patient-level red marrow — and is built whether or not a lesion
    exists; ``red_bone_marrow_{bones}`` covers the lesion-bearing subset.

    With no ``lesion_map`` (real patient data with no lesion annotations),
    kidney masks fall back to TotalSegmentator labels in ``segmentation`` and
    every lesion-dependent ROI (lesions themselves, per-bone/lesion-bearing
    marrow) is skipped — only kidneys, the whole-body ``red_bone_marrow``
    aggregate and the ``clean_vertebrae_*`` set (every bone is lesion-free)
    remain.
    """
    masks: dict[str, np.ndarray]
    if "lesion_map" in data:
        lm = data["lesion_map"]
        lesion_all = lm >= LESION_MIN_LABEL
        masks = _lesion_masks(lm)
        kidney_masks = _kidney_masks(lm)
        masks.update(kidney_masks)
        # Union of both kidneys when at least one is present.
        kidney_list = list(kidney_masks.values())
        if kidney_list:
            kidneys = kidney_list[0]
            for km in kidney_list[1:]:
                kidneys = kidneys | km
            masks[KIDNEYS_ROI] = kidneys
    else:
        seg_for_shape = data["segmentation"]
        lesion_all = np.zeros(seg_for_shape.shape, dtype=bool)
        ts_kidney_masks = _totalseg_kidney_masks(seg_for_shape)
        masks = ts_kidney_masks
        kidney_list = list(ts_kidney_masks.values())
        if kidney_list:
            kidneys = kidney_list[0]
            for km in kidney_list[1:]:
                kidneys = kidneys | km
            masks[KIDNEYS_ROI] = kidneys

    present: list[str] = []
    bearing: list[str] = []
    bearing_roi: str | None = None
    seg = data.get("segmentation")
    if seg is not None:
        marrow_masks, present, bearing, bearing_roi = _marrow_roi_set(seg, lesion_all)
        masks.update(marrow_masks)

    if not masks:
        msg = (
            "no ROIs found: "
            + (
                f"the lesion map holds no label >= {LESION_MIN_LABEL} and "
                if "lesion_map" in data
                else "the segmentation holds no kidney label (2/3) and "
            )
            + "the segmentation holds none of the marrow bone labels "
            f"{list(MARROW_BONE_LABELS)}."
        )
        raise ValueError(msg)
    return RoiSet(
        masks=masks,
        lesion_bearing_bones=bearing,
        marrow_bones=present,
        lesion_bearing_roi=bearing_roi,
        whole_marrow_roi=AGGREGATE_ROI if present else None,
    )


def extract_roi_activities(
    data: dict[str, np.ndarray],
    roi_masks: dict[str, np.ndarray],
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> dict[str, dict[str, float]]:
    """Total activity per ROI for each available array.

    NPZ arrays hold activity *concentration* in Bq/mL, so the masked sum is
    scaled by the voxel volume to give an absolute activity in Bq — the unit
    the time-activity fit and the S-value dose both expect.
    """
    result: dict[str, dict[str, float]] = {}
    for roi, mask in roi_masks.items():
        entry: dict[str, float] = {
            "input": float(data["input"][mask].sum()) * voxel_volume_ml,
            "n_voxels": float(mask.sum()),
        }
        if "prediction" in data:
            entry["prediction"] = (
                float(data["prediction"][mask].sum()) * voxel_volume_ml
            )
        if "true" in data:
            entry["true"] = float(data["true"][mask].sum()) * voxel_volume_ml
        result[roi] = entry
    return result


def _surface_area_mm2(
    mask: np.ndarray,
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
) -> float:
    """Exposed voxel-face area in mm^2.

    For each True voxel, count how many of the 6 face-connected neighbours are
    either False or out-of-bounds. On this anisotropic grid the three face
    orientations have different areas — a face normal to axis *i* spans the
    other two spacings — so faces are weighted rather than counted.
    """
    dz, dy, dx = spacing
    area_z, area_y, area_x = dy * dx, dz * dx, dz * dy

    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    # For each axis-direction, count faces where the voxel is True but its
    # neighbour is False, weighted by that face's physical area.
    area = 0.0
    area += int((mask & ~padded[2:, 1:-1, 1:-1]).sum()) * area_z  # +z
    area += int((mask & ~padded[:-2, 1:-1, 1:-1]).sum()) * area_z  # -z
    area += int((mask & ~padded[1:-1, 2:, 1:-1]).sum()) * area_y  # +y
    area += int((mask & ~padded[1:-1, :-2, 1:-1]).sum()) * area_y  # -y
    area += int((mask & ~padded[1:-1, 1:-1, 2:]).sum()) * area_x  # +x
    area += int((mask & ~padded[1:-1, 1:-1, :-2]).sum()) * area_x  # -x
    return float(area)


def _voxel_corner_coords(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """The 8 physical corner points of every True voxel, in mm.

    A convex hull over voxel *centres* under-counts the occupied volume by half
    a voxel on each side, so ``volume / hull.volume`` exceeds 1 — which solidity
    can never do. A solid 3x3x3 cube scored 27/8 = 3.375. Hulling the corners
    instead makes the hull bound the same region the volume measures.
    """
    centers = np.argwhere(mask).astype(np.float64) * np.asarray(spacing)
    half = np.asarray(spacing) / 2.0
    offsets = (
        np.array(
            [[sz, sy, sx] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)],
            dtype=np.float64,
        )
        * half
    )
    return (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)


def compute_shape_metrics(
    mask: np.ndarray,
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
) -> dict[str, float | None]:
    """Compute shape complexity metrics for a 3D boolean mask.

    All metrics are computed in physical space (mm), not voxel-index space:
    ``spacing`` need not be isotropic (the default is, since the spectro grid
    now is — see ``VOXEL_SPACING_MM``), and index-space values would distort
    every one of these metrics on an anisotropic grid — a sphere reads as
    elongated along the fine axis, and unequal voxel faces get summed as if
    equal.

    Returns a dict with:
      - **sphericity**: surface area of a volume-equivalent sphere / actual
        surface area. 1.0 = perfect sphere. Face-counting overestimates the area
        of curved surfaces, so a digitized sphere scores below 1.
      - **surface_to_volume_ratio**: exposed surface area / volume (1/mm).
      - **solidity**: volume / convex-hull volume, in (0, 1]. 1.0 = convex.
      - **elongation**: 1 − sqrt(λ_min / λ_max) from PCA on voxel
        coordinates.  0.0 = isotropic, →1 = highly elongated.

    All values are ``None`` when the mask has too few voxels (< 4 for
    solidity, < 2 for the rest).
    """
    n_voxels = int(mask.sum())
    result: dict[str, float | None] = {
        "sphericity": None,
        "surface_to_volume_ratio": None,
        "solidity": None,
        "elongation": None,
    }
    if n_voxels < 2:
        return result

    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    volume = float(n_voxels) * voxel_volume_mm3
    surface = _surface_area_mm2(mask, spacing)

    # --- sphericity ---
    if surface > 0:
        # Sphericity = (pi^(1/3) * (6V)^(2/3)) / A
        result["sphericity"] = round(
            (np.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0)) / surface,
            4,
        )

    # --- surface-to-volume ratio ---
    result["surface_to_volume_ratio"] = round(surface / volume, 4)

    # --- solidity (volume / convex hull volume) ---
    if n_voxels >= 4:
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(_voxel_corner_coords(mask, spacing))
            if hull.volume > 0:
                # min() guards the last sliver of float error on convex shapes.
                result["solidity"] = round(min(volume / hull.volume, 1.0), 4)
        except Exception:  # noqa: BLE001
            pass  # degenerate geometry (coplanar etc.)

    # --- elongation: 1 - sqrt(lambda_min / lambda_max) ---
    coords = np.argwhere(mask).astype(np.float64) * np.asarray(spacing)
    centered = coords - coords.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = eigenvalues[eigenvalues > 0]
    if len(eigenvalues) >= 2:
        result["elongation"] = round(
            1.0 - float(np.sqrt(eigenvalues.min() / eigenvalues.max())),
            4,
        )

    return result


def compute_roi_shape_metrics(
    roi_masks: dict[str, np.ndarray],
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
) -> dict[str, dict[str, float | None]]:
    """Compute shape complexity metrics for every ROI mask."""
    return {
        roi: compute_shape_metrics(mask, spacing) for roi, mask in roi_masks.items()
    }
