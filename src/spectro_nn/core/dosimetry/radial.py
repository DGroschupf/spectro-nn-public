"""Radial activity profiles around a ROI: where the partial-volume correction ends.

Every voxel gets a signed distance to the ROI surface in mm (negative inside),
expressed as ``r% = 100 * (R_eq + sd) / R_eq`` with ``R_eq`` the radius of the
volume-equivalent sphere, so 100 % is the surface and the outside is real
millimetres. Per shell, the mean concentration (Bq/mL, the shape signal) and
the total activity (Bq, whose running sum at 100 % equals the ROI activity)
are returned per source. The ``h/2`` dead zone either side of the surface
holds no voxel centre and is reported, not interpolated. Definitions:
docs/cli/dosimetry.md (Radial profile tab).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spectro_nn.core.dosimetry.grid import VOXEL_SPACING_MM

# Default binning of the radial coordinate, in percent of R_eq. 10 % bins out to
# 200 % cover the lesion and one full equivalent-radius of surrounding tissue —
# far enough for the spill ring at any realistic SPECT resolution.
DEFAULT_BIN_WIDTH_PCT = 10.0
DEFAULT_MAX_PCT = 200.0

# Shells thinner than this many voxels are reported as empty rather than as a
# mean over two or three voxels, which on SPECT noise is not a measurement.
DEFAULT_MIN_VOXELS = 5

# The radial coordinate is anchored on the ROI surface at exactly this value.
SURFACE_PCT = 100.0


def equivalent_radius_mm(n_voxels: float, voxel_volume_mm3: float) -> float:
    """Radius (mm) of the sphere with the same volume as *n_voxels* voxels."""
    volume_mm3 = float(n_voxels) * float(voxel_volume_mm3)
    return float((3.0 * volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0))


def signed_distance_mm(
    mask: np.ndarray,
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
) -> np.ndarray:
    """Signed distance to the mask surface in mm: negative inside, positive out.

    The surface sits at 0 by construction — see the module docstring for why the
    half-voxel shift is not optional.
    """
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(mask, dtype=bool)
    # scipy types the return as a union (it can hand back indices instead of
    # distances); with return_indices left off it is always the distance array.
    inside = np.asarray(distance_transform_edt(mask, sampling=spacing))
    outside = np.asarray(distance_transform_edt(~mask, sampling=spacing))
    half = min(spacing) / 2.0
    return np.where(mask, -(inside - half), outside - half).astype(np.float64)


def radial_coordinate_pct(
    mask: np.ndarray,
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
) -> tuple[np.ndarray, float]:
    """Per-voxel radial coordinate in percent of ``R_eq``, and ``R_eq`` itself.

    Raises ``ValueError`` on an empty mask — there is no radius to normalise by.
    """
    mask = np.asarray(mask, dtype=bool)
    n_voxels = int(mask.sum())
    if n_voxels == 0:
        msg = "cannot build a radial coordinate for an empty mask."
        raise ValueError(msg)
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    r_eq = equivalent_radius_mm(n_voxels, voxel_volume_mm3)
    sd = signed_distance_mm(mask, spacing)
    return SURFACE_PCT * (r_eq + sd) / r_eq, r_eq


def radial_bin_edges(
    bin_width_pct: float = DEFAULT_BIN_WIDTH_PCT,
    max_pct: float = DEFAULT_MAX_PCT,
) -> np.ndarray:
    """Bin edges from 0 to *max_pct*, with the ROI surface on an edge.

    ``max_pct`` is rounded up to a whole bin so the last shell is not a stub,
    and the width is chosen by the caller such that 100 % lands on an edge —
    when it does not, the 100 % bin straddles the surface and mixes lesion
    voxels with spill ring, which is the one thing this plot exists to separate.
    """
    if bin_width_pct <= 0:
        msg = f"bin_width_pct must be > 0, got {bin_width_pct}."
        raise ValueError(msg)
    if max_pct <= 0:
        msg = f"max_pct must be > 0, got {max_pct}."
        raise ValueError(msg)
    n_bins = int(np.ceil(max_pct / bin_width_pct))
    return np.arange(n_bins + 1, dtype=np.float64) * bin_width_pct


def surface_on_bin_edge(bin_width_pct: float) -> bool:
    """Whether 100 % falls on a bin edge for this width (see ``radial_bin_edges``)."""
    ratio = SURFACE_PCT / bin_width_pct
    return bool(np.isclose(ratio, round(ratio)))


@dataclass(frozen=True)
class RadialProfile:
    """One ROI's radial profile at one timepoint.

    ``bin_*`` arrays are parallel and one entry per shell; ``totals_bq`` and
    ``means_bq_ml`` map a source name to arrays of the same length.
    ``means_bq_ml`` carries NaN in shells holding fewer than ``min_voxels``
    voxels; ``totals_bq`` never does — see ``_shell_stats``.
    """

    bin_lo_pct: np.ndarray
    bin_hi_pct: np.ndarray
    bin_center_pct: np.ndarray
    n_voxels: np.ndarray
    volume_ml: np.ndarray
    totals_bq: dict[str, np.ndarray]
    means_bq_ml: dict[str, np.ndarray]
    r_eq_mm: float
    roi_n_voxels: int
    min_radius_pct: float
    dead_zone_pct: float = 0.0
    excluded_n_voxels: int = 0
    sources: tuple[str, ...] = field(default_factory=tuple)

    def cumulative_bq(self, source: str) -> np.ndarray:
        """Activity enclosed within each shell's outer edge (Bq).

        At the shell whose outer edge is 100 % this equals the ROI activity
        ``extract_roi_activities`` reports for the same timepoint.
        """
        return np.cumsum(self.totals_bq[source])


def _shell_stats(
    values: np.ndarray,
    bin_index: np.ndarray,
    n_bins: int,
    voxel_volume_ml: float,
    counts: np.ndarray,
    min_voxels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Total Bq and mean Bq/mL per shell for one source's concentration volume.

    ``min_voxels`` suppresses the *mean* only. A mean over three noisy voxels is
    not a measurement, but their sum is exactly the activity those three voxels
    hold — and the cumulative curve built from it is a dosimetric quantity that
    must not silently lose a shell.
    """
    sums = np.bincount(bin_index, weights=values, minlength=n_bins)[:n_bins]
    totals_bq = sums * voxel_volume_ml
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    means = np.where(counts < min_voxels, np.nan, means)
    return totals_bq, means


def radial_profile(
    volumes: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    exclude: np.ndarray | None = None,
    spacing: tuple[float, float, float] = VOXEL_SPACING_MM,
    bin_width_pct: float = DEFAULT_BIN_WIDTH_PCT,
    max_pct: float = DEFAULT_MAX_PCT,
    min_voxels: int = DEFAULT_MIN_VOXELS,
) -> RadialProfile:
    """Bin every volume in *volumes* by radial distance from *mask*'s surface.

    *volumes* maps a source name (``input`` / ``prediction`` / ``true``) to an
    activity *concentration* volume in Bq/mL, as the NPZ archives store it — the
    same convention ``extract_roi_activities`` assumes.

    *exclude* marks voxels that must not enter any shell — in practice the other
    lesions in the volume, so a neighbouring hot lesion is not read as this
    lesion's spill-out. Excluded voxels are dropped from the counts as well, so
    the shell mean stays a mean over the voxels actually measured.

    Every shell beyond the ROI's own extent is still reported: the point of the
    plot is what happens outside 100 %.
    """
    mask = np.asarray(mask, dtype=bool)
    radius_pct, r_eq = radial_coordinate_pct(mask, spacing)
    edges = radial_bin_edges(bin_width_pct, max_pct)
    n_bins = len(edges) - 1

    keep = radius_pct < edges[-1]
    excluded_n = 0
    if exclude is not None:
        exclude_arr = np.asarray(exclude, dtype=bool) & ~mask
        excluded_n = int((exclude_arr & keep).sum())
        keep &= ~exclude_arr

    # np.digitize with right=False puts x in the bin [edges[i-1], edges[i]);
    # minus one turns its 1-based answer into an index into the shells.
    bin_index = np.digitize(radius_pct[keep], edges) - 1
    bin_index = np.clip(bin_index, 0, n_bins - 1)
    counts = np.bincount(bin_index, minlength=n_bins)[:n_bins].astype(np.float64)

    voxel_volume_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
    totals: dict[str, np.ndarray] = {}
    means: dict[str, np.ndarray] = {}
    for source, volume in volumes.items():
        values = np.asarray(volume, dtype=np.float64)[keep]
        totals[source], means[source] = _shell_stats(
            values, bin_index, n_bins, voxel_volume_ml, counts, min_voxels
        )

    return RadialProfile(
        bin_lo_pct=edges[:-1],
        bin_hi_pct=edges[1:],
        bin_center_pct=(edges[:-1] + edges[1:]) / 2.0,
        n_voxels=counts,
        volume_ml=counts * voxel_volume_ml,
        totals_bq=totals,
        means_bq_ml=means,
        r_eq_mm=r_eq,
        roi_n_voxels=int(mask.sum()),
        min_radius_pct=float(radius_pct[mask].min()),
        dead_zone_pct=SURFACE_PCT * (min(spacing) / 2.0) / r_eq,
        excluded_n_voxels=excluded_n,
        sources=tuple(volumes),
    )


def crossover_pct(
    profile: RadialProfile,
    *,
    reference: str = "true",
    a: str = "prediction",
    b: str = "input",
    rtol: float = 0.01,
) -> float | None:
    """Radius (%) beyond which *a* stops being closer to *reference* than *b*.

    Walks outward from the ROI surface and returns the centre of the first shell
    at or beyond 100 % where ``|a - reference| > |b - reference|`` — the radius
    at which the prediction's advantage over the input runs out. ``None`` when
    the prediction never loses inside the profiled range, or when a source is
    missing.

    Two kinds of shell are skipped rather than scored. Shells with no admissible
    mean carry no measurement. And shells where *both* sources are already
    within ``rtol`` of the reference are a tie in the far background, where
    there is nothing left to be better at — without that floor, two sources
    sitting exactly on background activity read as the prediction losing, and
    the reported crossover lands out in the tail instead of at the edge of the
    correction.
    """
    if not {reference, a, b} <= set(profile.means_bq_ml):
        return None
    ref = profile.means_bq_ml[reference]
    err_a = np.abs(profile.means_bq_ml[a] - ref)
    err_b = np.abs(profile.means_bq_ml[b] - ref)
    floor = rtol * np.abs(ref)
    measured = np.isfinite(err_a) & np.isfinite(err_b)
    meaningful = np.maximum(err_a, err_b) > floor
    lost = (
        (profile.bin_center_pct >= SURFACE_PCT)
        & measured
        & meaningful
        & (err_a > err_b)
    )
    idx = np.flatnonzero(lost)
    return float(profile.bin_center_pct[idx[0]]) if idx.size else None
