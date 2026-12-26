"""Synthetic digital phantoms (activity map + density/CT) for the SIMIND chain.

Activities are drawn from the measured cohort's concentrations with the patient
pipeline's rule, and HU is the exact inverse of that pipeline's density fit.
``smi_map`` is int16 kBq/ml like SIMIND's source map, so late-timepoint values
quantise onto a few integers (the pre-rounding draws are in ``meta``).
Arrays are ``(z, y, x)`` with ``+z`` superior, ``+y`` anterior and ``+x``
patient-left. numpy only. Provenance and pitfalls: docs/synthetic_pretraining.md
(Digital phantoms for the SIMIND chain).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# --- tissue densities [g/cm3] ----------------------------------------------
RHO_AIR: float = 0.0
RHO_LUNG: float = 0.26
RHO_SOFT_TISSUE: float = 1.0
RHO_BONE: float = 1.45

# --- HU <-> density, the sibling pipeline's calibration ---------------------
# Copied from spectro's ``co_registration.config.HuFitParams`` (120 kVp, UHD,
# fit_parameters.xlsx). The phantom writes CT, the chain converts it back, so
# the two conversions have to be the same function or the density SIMIND
# transports is not the density asked for here.
HU_FIT_A: float = 0.00107580764068228
HU_FIT_B: float = 1.07372817404019
HU_FIT_C: float = 0.0005416465288365
HU_FIT_BEND: float = -52.9427892054967

# --- ``lesion_maps`` labels -------------------------------------------------
# The contract with the rest of the pipeline, duplicated from
# ``core.labels`` to keep this module import-free. Do not renumber.
LESION_MAP_BACKGROUND: int = 0
LESION_MAP_KIDNEY_LEFT: int = 1
LESION_MAP_KIDNEY_RIGHT: int = 2
LESION_MIN_LABEL: int = 3

# --- ``segmentation`` labels ------------------------------------------------
# TotalSegmentator IDs, so the pipeline's existing label tuples
# (``core.labels.TOTALSEG_KIDNEY_LABELS`` / ``TOTALSEG_BONE_LABELS``) select
# these voxels without a phantom special case. 0 keeps TotalSegmentator's
# meaning — *unlabelled*, which covers both air and generic soft tissue; use
# ``body_mask`` to tell those two apart.
SEG_UNLABELLED: int = 0
SEG_KIDNEY_RIGHT: int = 2
SEG_KIDNEY_LEFT: int = 3
SEG_LUNG_LEFT: int = 10  # lung_upper_lobe_left
SEG_LUNG_RIGHT: int = 12  # lung_upper_lobe_right
SEG_SACRUM: int = 25  # stands in for the whole pelvis block
SEG_VERTEBRA: int = 30  # one vertebra ID for the whole spine column

#: Lung activity as a fraction of the background concentration. ASSUMPTION:
#: the cohort reference measures background, kidney and bone metastases only,
#: so there is no value to match here. A quarter of background is the low-but-
#: nonzero level Lu-177 PSMA lungs show; it is a knob, not a measurement, and
#: at late timepoints int16 rounding erases it entirely.
LUNG_BACKGROUND_FRACTION: float = 0.25

_INT16_MAX: int = 32767

# Independent SeedSequence streams off the one seed, mirroring
# ``simind_prep``'s background stream: a rejected lesion placement consumes
# geometry draws, and without the split it would silently shift every activity
# value that follows.
_GEOMETRY_STREAM: int = 0x6E0
_ACTIVITY_STREAM: int = 0xAC7

# Anatomy, as fractions of the body ellipse or of the grid extent. Round
# numbers on purpose: they are a plausible torso, not a measured one.
_SPINE_RADIUS_MM: float = 14.0
_SPINE_POSTERIOR_FRAC: float = 0.62
_PELVIS_TOP_FRAC: float = 0.20
_LUNG_BOTTOM_FRAC: float = 0.67
_KIDNEY_CENTER_Z_FRAC: float = 0.45
_KIDNEY_POSTERIOR_FRAC: float = 0.30
_KIDNEY_LATERAL_FRAC: float = 0.38
#: Kidney semi-axis ratio (z, y, x): long craniocaudally, thin front to back.
_KIDNEY_AXIS_RATIO: tuple[float, float, float] = (3.7, 1.0, 2.0)
#: Placement attempts per lesion per tissue before giving up on that tissue.
_PLACEMENT_ATTEMPTS: int = 48

_Coords = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class ActivityStats:
    """Mean and half-width of one structure's concentration, in kBq/ml."""

    mean: float
    std: float

    def draw(self, rng: np.random.Generator) -> float:
        """One concentration, uniform on ``[max(0, mean - std), mean + std]``.

        Uniform and *not* Gaussian, matching ``simind_prep``: the interval is
        sampled with equal probability so a synthetic cohort spans the full
        measured spread instead of piling up on the mean, where the evaluator's
        SMI range masks would only ever see one bin.

        Rounded to an integer because ``smi_map`` is int16 kBq/ml — at t168 the
        background interval (0.93 to 2.57) therefore collapses onto {1, 2, 3},
        which is the quantisation the module docstring warns about and not a
        bug in the draw.
        """
        low = max(0.0, self.mean - self.std)
        return float(round(rng.uniform(low, self.mean + self.std)))


#: Measured Lu-177 PSMA concentrations per post-injection timepoint, from
#: spectro's ``configs/reference/activity_concentrations.yaml`` (n=5). The
#: reference's ``bone_metastases`` is this module's ``lesion``. Editing these
#: numbers makes a synthetic cohort that no longer matches the real one, which
#: is the one thing pretraining here must not do.
COHORT_ACTIVITY: dict[str, dict[str, ActivityStats]] = {
    "t24": {
        "background": ActivityStats(20.3136, 9.3464),
        "kidney": ActivityStats(418.3660, 130.9832),
        "lesion": ActivityStats(809.3794, 266.9634),
    },
    "t48": {
        "background": ActivityStats(8.4932, 3.9956),
        "kidney": ActivityStats(232.7717, 56.8917),
        "lesion": ActivityStats(653.8829, 177.3892),
    },
    "t72": {
        "background": ActivityStats(4.1070, 1.7603),
        "kidney": ActivityStats(133.6635, 23.9573),
        "lesion": ActivityStats(504.6831, 185.4685),
    },
    "t168": {
        "background": ActivityStats(1.7532, 0.8205),
        "kidney": ActivityStats(21.8683, 2.8977),
        "lesion": ActivityStats(182.4657, 70.7123),
    },
}


@dataclass(frozen=True)
class PhantomSpec:
    """What varies between phantoms, and the bounds each draw comes from.

    Every ``tuple[float, float]`` here is an inclusive ``(min, max)`` range
    drawn from per phantom — ``body_radius_frac`` included: both semi-axes of
    the torso ellipse are drawn from it independently, each expressed as a
    fraction of the corresponding grid extent (``shape * voxel_mm``). A caller
    that wants one fixed body passes the same number twice. Fractions above 0.5
    would put the body outside the field of view, so they are rejected rather
    than silently truncated at the grid edge.

    The activity defaults are the t24 cohort values; :func:`timepoint_spec`
    swaps in another timepoint.
    """

    shape: tuple[int, int, int]
    voxel_mm: tuple[float, float, float] = (4.0, 4.0, 4.0)
    background: ActivityStats = COHORT_ACTIVITY["t24"]["background"]
    kidney: ActivityStats = COHORT_ACTIVITY["t24"]["kidney"]
    lesion: ActivityStats = COHORT_ACTIVITY["t24"]["lesion"]
    n_lesions: tuple[int, int] = (1, 5)
    lesion_diameter_mm: tuple[float, float] = (8.0, 25.0)
    body_radius_frac: tuple[float, float] = (0.30, 0.42)
    kidney_volume_ml: tuple[float, float] = (120.0, 200.0)

    def __post_init__(self) -> None:
        _validate_grid(self)
        _validate_ranges(self)

    @property
    def voxel_ml(self) -> float:
        """Volume of one voxel in ml; mm^3 / 1000."""
        dz, dy, dx = self.voxel_mm
        return dz * dy * dx / 1000.0


@dataclass(frozen=True)
class Phantom:
    """One phantom: everything ``phantom_prep`` stages, plus its provenance."""

    smi_map: np.ndarray  # int16, kBq/ml
    ct: np.ndarray  # int16, HU
    rho_map: np.ndarray  # float32, g/cm3
    lesion_maps: np.ndarray  # int16 labels
    segmentation: np.ndarray  # int16 organ labels
    body_mask: np.ndarray  # uint8 0/1
    voxel_mm: tuple[float, float, float]
    meta: dict[str, Any]


@dataclass(frozen=True)
class LesionPlacement:
    """One accepted lesion: where it sits, how big, and in which tissue.

    ``tissue`` is ``"bone"`` when the centre landed in the skeleton — a bone
    metastasis, which is what the cohort's lesions are — and ``"soft"`` when
    the skeleton had no room left and it was placed in soft tissue instead.
    Training on a cohort where every lesion is soft-tissue would be a different
    problem, so the fallback count is recorded in ``meta`` rather than hidden.
    """

    center_vox: tuple[int, int, int]
    diameter_mm: float
    tissue: str


def _validate_grid(spec: PhantomSpec) -> None:
    if len(spec.shape) != 3 or any(n < 1 for n in spec.shape):
        msg = f"shape must be three positive voxel counts, got {spec.shape!r}"
        raise ValueError(msg)
    if len(spec.voxel_mm) != 3 or any(v <= 0.0 for v in spec.voxel_mm):
        msg = f"voxel_mm must be three positive spacings, got {spec.voxel_mm!r}"
        raise ValueError(msg)


def _validate_ranges(spec: PhantomSpec) -> None:
    lo, hi = spec.body_radius_frac
    if not 0.0 < lo <= hi <= 0.5:
        msg = (
            "body_radius_frac must satisfy 0 < min <= max <= 0.5 (0.5 is the "
            f"field of view), got {spec.body_radius_frac!r}"
        )
        raise ValueError(msg)
    if not 0 <= spec.n_lesions[0] <= spec.n_lesions[1]:
        msg = f"n_lesions must be an ordered non-negative range, got {spec.n_lesions!r}"
        raise ValueError(msg)
    for name in ("lesion_diameter_mm", "kidney_volume_ml"):
        low, high = getattr(spec, name)
        if not 0.0 < low <= high:
            msg = f"{name} must satisfy 0 < min <= max, got {(low, high)!r}"
            raise ValueError(msg)


def timepoint_spec(
    timepoint: str,
    shape: tuple[int, int, int],
    voxel_mm: tuple[float, float, float] = (4.0, 4.0, 4.0),
) -> PhantomSpec:
    """A spec carrying the measured activities of one post-injection timepoint.

    Raises on an unknown timepoint rather than falling back to t24: a cohort
    silently generated at the wrong decay stage looks entirely plausible.
    """
    stats = COHORT_ACTIVITY.get(timepoint)
    if stats is None:
        msg = (
            f"Unknown timepoint {timepoint!r}; expected one of "
            f"{sorted(COHORT_ACTIVITY)}"
        )
        raise ValueError(msg)
    return PhantomSpec(
        shape=shape,
        voxel_mm=voxel_mm,
        background=stats["background"],
        kidney=stats["kidney"],
        lesion=stats["lesion"],
    )


def density_to_hu(rho: np.ndarray) -> np.ndarray:
    """Invert the pipeline's bilinear HU->density fit, exactly.

    The forward direction (``spectro.transforms.hu_conversion``) is

        rho = a*HU + b                              for HU <  bend
        rho = a*bend + b + c*(HU - bend)            for HU >= bend

    two straight lines meeting at ``bend``, so the inverse is the same two
    lines meeting at ``rho_bend = a*bend + b``. Writing CT this way means a
    downstream HU->density conversion returns the density asked for, up to the
    int16 rounding of HU — one HU unit is 1.1e-3 g/cm3, so the round trip is
    good to about 5e-4 g/cm3.
    """
    rho_bend = HU_FIT_A * HU_FIT_BEND + HU_FIT_B
    return np.where(
        rho < rho_bend,
        (rho - HU_FIT_B) / HU_FIT_A,
        HU_FIT_BEND + (rho - rho_bend) / HU_FIT_C,
    )


def hu_to_density(ct: np.ndarray) -> np.ndarray:
    """The forward fit, for round-trip checks and for reading a phantom's CT."""
    return np.where(
        ct < HU_FIT_BEND,
        HU_FIT_A * ct + HU_FIT_B,
        HU_FIT_A * HU_FIT_BEND + HU_FIT_B + HU_FIT_C * (ct - HU_FIT_BEND),
    )


def _axis_mm(n: int, spacing: float) -> np.ndarray:
    """Voxel-centre coordinates in mm, with the origin at the grid centre."""
    return (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) * spacing


def _coords_mm(
    shape: tuple[int, int, int], voxel_mm: tuple[float, float, float]
) -> _Coords:
    """Broadcastable (z, y, x) coordinate axes; never a full meshgrid."""
    return (
        _axis_mm(shape[0], voxel_mm[0]).reshape(-1, 1, 1),
        _axis_mm(shape[1], voxel_mm[1]).reshape(1, -1, 1),
        _axis_mm(shape[2], voxel_mm[2]).reshape(1, 1, -1),
    )


def _ellipsoid_radius(
    coords: _Coords,
    center_mm: tuple[float, float, float],
    semi_axes_mm: tuple[float, float, float],
) -> np.ndarray:
    """Normalised radius: ``<= 1`` is inside. ``inf`` on an axis = a cylinder."""
    z, y, x = coords
    cz, cy, cx = center_mm
    az, ay, ax = semi_axes_mm
    return np.sqrt(((z - cz) / az) ** 2 + ((y - cy) / ay) ** 2 + ((x - cx) / ax) ** 2)


def _n_smallest(values: np.ndarray, count: int) -> np.ndarray:
    """Mask of the ``count`` smallest finite entries.

    Growing an organ to an exact voxel count, rather than thresholding an
    ellipsoid at radius 1, is what lets the rasterised volume match the drawn
    volume to within half a voxel. A plain threshold is off by the surface
    layer — several percent at 4 mm, tens of ml on a kidney — which would put
    the realised volume outside the range the caller asked for.
    """
    flat = values.ravel()
    n = min(count, int(np.isfinite(flat).sum()))
    mask = np.zeros(flat.size, dtype=bool)
    if n > 0:
        mask[np.argpartition(flat, n - 1)[:n]] = True
    return mask.reshape(values.shape)


@dataclass(frozen=True)
class _Anatomy:
    """The organ masks a phantom is painted onto."""

    body: np.ndarray
    spine: np.ndarray
    pelvis: np.ndarray
    lung_left: np.ndarray
    lung_right: np.ndarray
    kidney_left: np.ndarray
    kidney_right: np.ndarray
    meta: dict[str, Any]

    @property
    def bone(self) -> np.ndarray:
        return self.spine | self.pelvis

    @property
    def lung(self) -> np.ndarray:
        return self.lung_left | self.lung_right

    @property
    def kidneys(self) -> np.ndarray:
        return self.kidney_left | self.kidney_right


def _body_mask(
    spec: PhantomSpec, coords: _Coords, frac_y: float, frac_x: float
) -> tuple[np.ndarray, tuple[float, float]]:
    """Elliptical-cylinder torso spanning the full z extent."""
    ay = frac_y * spec.shape[1] * spec.voxel_mm[1]
    ax = frac_x * spec.shape[2] * spec.voxel_mm[2]
    radius = _ellipsoid_radius(coords, (0.0, 0.0, 0.0), (np.inf, ay, ax))
    return radius <= 1.0, (ay, ax)


def _bone_masks(
    spec: PhantomSpec, coords: _Coords, body: np.ndarray, semi: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Spine column and pelvis block, both clipped to the body."""
    ay, ax = semi
    extent_z = spec.shape[0] * spec.voxel_mm[0]
    spine = (
        _ellipsoid_radius(
            coords,
            (0.0, -_SPINE_POSTERIOR_FRAC * ay, 0.0),
            (np.inf, _SPINE_RADIUS_MM, _SPINE_RADIUS_MM),
        )
        <= 1.0
    )
    pelvis = np.zeros_like(spine)
    for sign in (-1.0, 1.0):
        pelvis |= (
            _ellipsoid_radius(
                coords,
                (
                    (_PELVIS_TOP_FRAC / 2.0 - 0.5) * extent_z,
                    -0.20 * ay,
                    sign * 0.45 * ax,
                ),
                (_PELVIS_TOP_FRAC / 2.0 * extent_z, 0.35 * ay, 0.22 * ax),
            )
            <= 1.0
        )
    return spine & body, pelvis & body


def _lung_masks(
    spec: PhantomSpec,
    coords: _Coords,
    body: np.ndarray,
    bone: np.ndarray,
    semi: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Two lung regions in the upper third of z, outside the skeleton."""
    ay, ax = semi
    extent_z = spec.shape[0] * spec.voxel_mm[0]
    center_z = ((1.0 + _LUNG_BOTTOM_FRAC) / 2.0 - 0.5) * extent_z
    semi_z = (1.0 - _LUNG_BOTTOM_FRAC) / 2.0 * extent_z
    lungs = []
    for sign in (1.0, -1.0):  # patient-left (+x) first
        lungs.append(
            (
                _ellipsoid_radius(
                    coords,
                    (center_z, 0.10 * ay, sign * 0.45 * ax),
                    (semi_z, 0.60 * ay, 0.38 * ax),
                )
                <= 1.0
            )
            & body
            & ~bone
        )
    return lungs[0], lungs[1]


def kidney_semi_axes(volume_ml: float) -> tuple[float, float, float]:
    """Semi-axes in mm of an ellipsoid of ``volume_ml``, at the kidney ratio."""
    rz, ry, rx = _KIDNEY_AXIS_RATIO
    scale = (volume_ml * 1000.0 / ((4.0 / 3.0) * np.pi * rz * ry * rx)) ** (1.0 / 3.0)
    return scale * rz, scale * ry, scale * rx


def _kidney_mask(
    spec: PhantomSpec,
    coords: _Coords,
    allowed: np.ndarray,
    center_mm: tuple[float, float, float],
    volume_ml: float,
) -> np.ndarray:
    """An ellipsoidal kidney of exactly ``round(volume_ml / voxel_ml)`` voxels."""
    radius = _ellipsoid_radius(coords, center_mm, kidney_semi_axes(volume_ml))
    target = max(1, round(volume_ml / spec.voxel_ml))
    mask = _n_smallest(np.where(allowed, radius, np.inf), target)
    grown = int(mask.sum())
    if grown < target:
        logger.warning(
            "Kidney at %.0f ml needs %d voxels but only %d were free inside the "
            "body; the realised volume is short. Widen body_radius_frac or "
            "lower kidney_volume_ml.",
            volume_ml,
            target,
            grown,
        )
    return mask


def _build_anatomy(
    spec: PhantomSpec, coords: _Coords, rng: np.random.Generator
) -> _Anatomy:
    """Draw the torso, skeleton, lungs and both kidneys for one phantom."""
    frac_lo, frac_hi = spec.body_radius_frac
    frac_y = float(rng.uniform(frac_lo, frac_hi))
    frac_x = float(rng.uniform(frac_lo, frac_hi))
    body, semi = _body_mask(spec, coords, frac_y, frac_x)
    spine, pelvis = _bone_masks(spec, coords, body, semi)
    bone = spine | pelvis
    lung_left, lung_right = _lung_masks(spec, coords, body, bone, semi)

    ay, ax = semi
    extent_z = spec.shape[0] * spec.voxel_mm[0]
    center_z = (_KIDNEY_CENTER_Z_FRAC - 0.5) * extent_z
    allowed = body & ~bone & ~(lung_left | lung_right)
    volumes = {
        "left": float(rng.uniform(*spec.kidney_volume_ml)),
        "right": float(rng.uniform(*spec.kidney_volume_ml)),
    }
    kidneys: dict[str, np.ndarray] = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        kidneys[side] = _kidney_mask(
            spec,
            coords,
            allowed,
            (center_z, -_KIDNEY_POSTERIOR_FRAC * ay, sign * _KIDNEY_LATERAL_FRAC * ax),
            volumes[side],
        )
        allowed = allowed & ~kidneys[side]

    meta: dict[str, Any] = {
        "body_radius_frac": {"y": frac_y, "x": frac_x},
        "body_semi_axes_mm": {"y": semi[0], "x": semi[1]},
        "kidney_volume_ml_drawn": volumes,
        "kidney_volume_ml_realised": {
            side: float(mask.sum()) * spec.voxel_ml for side, mask in kidneys.items()
        },
    }
    return _Anatomy(
        body=body,
        spine=spine,
        pelvis=pelvis,
        lung_left=lung_left,
        lung_right=lung_right,
        kidney_left=kidneys["left"],
        kidney_right=kidneys["right"],
        meta=meta,
    )


def lesion_sphere_mask(
    placement: LesionPlacement,
    shape: tuple[int, int, int],
    voxel_mm: tuple[float, float, float],
) -> np.ndarray:
    """Rasterise one lesion sphere on the grid it was placed on."""
    z, y, x = _coords_mm(shape, voxel_mm)
    iz, iy, ix = placement.center_vox
    center = (float(z.ravel()[iz]), float(y.ravel()[iy]), float(x.ravel()[ix]))
    radius = placement.diameter_mm / 2.0
    return _ellipsoid_radius((z, y, x), center, (radius, radius, radius)) <= 1.0


def _try_place(
    rng: np.random.Generator,
    candidates: np.ndarray,
    diameter_mm: float,
    shape: tuple[int, int, int],
    voxel_mm: tuple[float, float, float],
    taken: np.ndarray,
) -> tuple[int, int, int] | None:
    """Sample centres until one whole sphere clears ``taken``, or give up."""
    if candidates.size == 0:
        return None
    for _ in range(_PLACEMENT_ATTEMPTS):
        flat = int(rng.choice(candidates))
        iz, iy, ix = np.unravel_index(flat, shape)
        center = (int(iz), int(iy), int(ix))
        sphere = lesion_sphere_mask(
            LesionPlacement(center, diameter_mm, "bone"), shape, voxel_mm
        )
        if not (sphere & taken).any():
            return center
    return None


def draw_lesion_placements(
    rng: np.random.Generator,
    spec: PhantomSpec,
    bone_mask: np.ndarray,
    soft_mask: np.ndarray,
    blocked: np.ndarray,
) -> list[LesionPlacement]:
    """Place non-overlapping lesion spheres, preferring bone.

    The cohort's lesions are bone metastases, so a centre is drawn from
    ``bone_mask`` first and only falls back to ``soft_mask`` when the skeleton
    has no room. The *sphere* is allowed to spill out of the bone into the
    surrounding tissue — a met that is clipped to the vertebra it grew in is
    the wrong shape — but it may not touch ``blocked`` (outside the body, the
    kidneys, the lungs) or an already-placed lesion, because both the
    ``lesion_maps`` label contract and the activity painting assume every
    structure owns its voxels outright.

    Returns fewer placements than drawn when nothing fits, which is a real
    outcome on a small grid with large lesions, not an error.
    """
    shape = (bone_mask.shape[0], bone_mask.shape[1], bone_mask.shape[2])
    wanted = int(rng.integers(spec.n_lesions[0], spec.n_lesions[1] + 1))
    taken = blocked.copy()
    tissues = (
        ("bone", np.flatnonzero(bone_mask & ~blocked)),
        ("soft", np.flatnonzero(soft_mask & ~blocked)),
    )
    placements: list[LesionPlacement] = []
    for _ in range(wanted):
        diameter = float(rng.uniform(*spec.lesion_diameter_mm))
        for tissue, candidates in tissues:
            center = _try_place(rng, candidates, diameter, shape, spec.voxel_mm, taken)
            if center is None:
                continue
            placement = LesionPlacement(center, diameter, tissue)
            placements.append(placement)
            taken |= lesion_sphere_mask(placement, shape, spec.voxel_mm)
            break
    if len(placements) < wanted:
        logger.warning(
            "Placed %d of %d lesions: no free sphere of the drawn diameter was "
            "found in %d attempts per tissue.",
            len(placements),
            wanted,
            _PLACEMENT_ATTEMPTS,
        )
    return placements


def _label_volumes(
    anatomy: _Anatomy, lesion_masks: list[np.ndarray], shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """``lesion_maps`` and ``segmentation``, in that order."""
    lesion_maps = np.full(shape, LESION_MAP_BACKGROUND, dtype=np.int16)
    lesion_maps[anatomy.kidney_left] = LESION_MAP_KIDNEY_LEFT
    lesion_maps[anatomy.kidney_right] = LESION_MAP_KIDNEY_RIGHT
    for index, mask in enumerate(lesion_masks):
        lesion_maps[mask] = LESION_MIN_LABEL + index

    segmentation = np.full(shape, SEG_UNLABELLED, dtype=np.int16)
    segmentation[anatomy.spine] = SEG_VERTEBRA
    segmentation[anatomy.pelvis] = SEG_SACRUM
    segmentation[anatomy.lung_left] = SEG_LUNG_LEFT
    segmentation[anatomy.lung_right] = SEG_LUNG_RIGHT
    segmentation[anatomy.kidney_left] = SEG_KIDNEY_LEFT
    segmentation[anatomy.kidney_right] = SEG_KIDNEY_RIGHT
    return lesion_maps, segmentation


def _density_volumes(
    anatomy: _Anatomy, shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """``rho_map`` (float32 g/cm3) and the CT (int16 HU) derived from it."""
    rho = np.full(shape, RHO_AIR, dtype=np.float32)
    rho[anatomy.body] = RHO_SOFT_TISSUE
    rho[anatomy.lung] = RHO_LUNG
    rho[anatomy.bone] = RHO_BONE
    ct = np.rint(density_to_hu(rho.astype(np.float64))).astype(np.int16)
    return rho, ct


def _paint_activity(
    spec: PhantomSpec,
    rng: np.random.Generator,
    anatomy: _Anatomy,
    lesion_masks: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Paint concentrations, then quantise to the int16 map SIMIND reads."""
    smi = np.zeros(anatomy.body.shape, dtype=np.float64)
    background = spec.background.draw(rng)
    kidney = spec.kidney.draw(rng)
    smi[anatomy.body] = background
    smi[anatomy.lung] = background * LUNG_BACKGROUND_FRACTION
    smi[anatomy.kidneys] = kidney

    # One draw per lesion, not one per phantom: a patient's metastases differ
    # from each other by more than the cohort's kidneys do, and a network that
    # only ever sees identical lesions in one volume learns that as a rule.
    lesion_values: list[float] = []
    for mask in lesion_masks:
        value = spec.lesion.draw(rng)
        smi[mask] = value
        lesion_values.append(value)

    peak = float(smi.max()) if smi.size else 0.0
    if peak > _INT16_MAX:
        logger.warning(
            "Activity of %.0f kBq/ml exceeds the int16 ceiling and is clipped "
            "to %d; the drawn value is in meta.",
            peak,
            _INT16_MAX,
        )
    quantised = np.clip(np.rint(smi), 0.0, float(_INT16_MAX)).astype(np.int16)
    meta = {
        "background_kbq_ml": background,
        "kidney_kbq_ml": kidney,
        "lung_kbq_ml": background * LUNG_BACKGROUND_FRACTION,
        "lung_background_fraction": LUNG_BACKGROUND_FRACTION,
        "lesion_kbq_ml": lesion_values,
    }
    return quantised, meta


def build_phantom(spec: PhantomSpec, seed: int) -> Phantom:
    """Build one phantom; the same ``seed`` gives a bit-identical volume.

    Draws come from two independent streams off ``seed`` — geometry and
    activity — so a lesion that needed extra placement attempts cannot shift
    the concentrations that follow it.

    ``smi_map`` is rounded to int16 kBq/ml, the dtype SIMIND's source map uses.
    At late timepoints that is destructive: a t168 background of 1.75 kBq/ml
    becomes 1, 2 or 3, and the lungs at a quarter of it round to 0. ``meta``
    keeps every pre-rounding draw, which is the only place the intended values
    survive.
    """
    coords = _coords_mm(spec.shape, spec.voxel_mm)
    geometry_rng = np.random.default_rng([seed, _GEOMETRY_STREAM])
    activity_rng = np.random.default_rng([seed, _ACTIVITY_STREAM])

    anatomy = _build_anatomy(spec, coords, geometry_rng)
    blocked = ~anatomy.body | anatomy.kidneys | anatomy.lung
    soft = anatomy.body & ~anatomy.bone & ~blocked
    placements = draw_lesion_placements(geometry_rng, spec, anatomy.bone, soft, blocked)
    lesion_masks = [
        lesion_sphere_mask(p, spec.shape, spec.voxel_mm) for p in placements
    ]

    smi_map, activity_meta = _paint_activity(spec, activity_rng, anatomy, lesion_masks)
    lesion_maps, segmentation = _label_volumes(anatomy, lesion_masks, spec.shape)
    rho_map, ct = _density_volumes(anatomy, spec.shape)

    meta: dict[str, Any] = {
        "seed": int(seed),
        "voxel_mm": tuple(float(v) for v in spec.voxel_mm),
        "shape": tuple(int(n) for n in spec.shape),
        **anatomy.meta,
        **activity_meta,
        "lesions": [
            {
                "label": LESION_MIN_LABEL + index,
                "center_vox": placement.center_vox,
                "diameter_mm": placement.diameter_mm,
                "tissue": placement.tissue,
                "n_voxels": int(mask.sum()),
                "activity_kbq_ml": activity_meta["lesion_kbq_ml"][index],
            }
            for index, (placement, mask) in enumerate(
                zip(placements, lesion_masks, strict=True)
            )
        ],
        "n_lesions_in_bone": sum(p.tissue == "bone" for p in placements),
    }
    return Phantom(
        smi_map=smi_map,
        ct=ct,
        rho_map=rho_map,
        lesion_maps=lesion_maps,
        segmentation=segmentation,
        body_mask=anatomy.body.astype(np.uint8),
        voxel_mm=spec.voxel_mm,
        meta=meta,
    )
