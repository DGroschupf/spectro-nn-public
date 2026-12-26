"""Radial activity profiles for the Dosimetry page, straight from the NPZs.

The dosimetry JSON holds one aggregate number per ROI and timepoint, which
cannot answer "how far out does the prediction still beat the input" — that
needs the voxels. This service loads one timepoint NPZ, rebuilds the same ROI
masks ``spectro dosimetry`` used, and hands
``spectro_nn.core.dosimetry.radial`` the activity volumes.

Computing here rather than persisting into the JSON keeps the bin width and the
radius range interactive, and means every dosimetry result already on disk gets
the plot without a recompute. The cost is one distance transform per (NPZ, ROI,
binning), so the result is cached on exactly those inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from spectro_nn.core.dosimetry.radial import (
    DEFAULT_BIN_WIDTH_PCT,
    DEFAULT_MAX_PCT,
    DEFAULT_MIN_VOXELS,
    SURFACE_PCT,
    crossover_pct,
    radial_profile,
    surface_on_bin_edge,
)
from spectro_nn.core.dosimetry.rois import (
    LESION_MIN_LABEL,
    build_roi_masks,
)
from spectro_nn.io.dosimetry_npz import TRUE_SOURCE_AUTO, load_npz

__all__ = [
    "DEFAULT_BIN_WIDTH_PCT",
    "DEFAULT_MAX_PCT",
    "DEFAULT_MIN_VOXELS",
    "SURFACE_PCT",
    "band_summary",
    "profilable_rois",
    "profile_frame",
    "surface_on_bin_edge",
]

SOURCES: tuple[str, ...] = ("input", "prediction", "true")


def profilable_rois(payload: dict, margin_suffix: str) -> list[str]:
    """ROI names a radial profile is meaningful for, in display order.

    Lesions and kidneys only. The ``_margin{n}`` siblings are already-dilated
    copies, so their surface is not the lesion surface and their 100 % contour
    would sit three voxels out into the spill ring; the marrow ROIs are hollow
    shells with the lesion punched out, where "distance from the surface" has no
    single meaning. Both are excluded rather than offered and misread.
    """
    rois = payload.get("rois") or {}
    lesions = sorted(
        r for r in rois if r.startswith("lesion_") and not r.endswith(margin_suffix)
    )
    kidneys = sorted(r for r in rois if r == "kidneys" or r.startswith("kidney_"))
    return lesions + kidneys


@st.cache_data(show_spinner=False, max_entries=32)
def _profile_cached(
    path_str: str,
    mtime_ns: int,
    roi: str,
    true_source: str,
    voxel_size_mm: float,
    bin_width_pct: float,
    max_pct: float,
    min_voxels: int,
    exclude_other_lesions: bool,
) -> tuple[pd.DataFrame, dict]:
    """One NPZ, one ROI -> tidy per-shell frame plus the profile's metadata.

    ``mtime_ns`` carries no leading underscore on purpose — Streamlit drops
    underscore-prefixed arguments from the cache key, which would stop a
    regenerated NPZ from busting the entry.
    """
    path = Path(path_str)
    data = load_npz(path, true_source=true_source, require_lesion_map=False)
    masks = build_roi_masks(data).masks
    mask = masks.get(roi)
    if mask is None:
        msg = (
            f"ROI '{roi}' is not in {path.name} — its segmentation or lesion "
            f"map differs from the timepoint the result was indexed on. "
            f"Available: {sorted(masks)}"
        )
        raise KeyError(msg)

    exclude = None
    if exclude_other_lesions and "lesion_map" in data:
        exclude = (data["lesion_map"] >= LESION_MIN_LABEL) & ~mask

    spacing = (voxel_size_mm, voxel_size_mm, voxel_size_mm)
    volumes = {s: data[s] for s in SOURCES if s in data}
    profile = radial_profile(
        volumes,
        mask,
        exclude=exclude,
        spacing=spacing,
        bin_width_pct=bin_width_pct,
        max_pct=max_pct,
        min_voxels=min_voxels,
    )

    frames = [
        pd.DataFrame(
            {
                "radius_pct": profile.bin_center_pct,
                "bin_lo_pct": profile.bin_lo_pct,
                "bin_hi_pct": profile.bin_hi_pct,
                "n_voxels": profile.n_voxels,
                "shell_volume_ml": profile.volume_ml,
                "source": source,
                "activity_bq": profile.totals_bq[source],
                "conc_bq_ml": profile.means_bq_ml[source],
                "cumulative_bq": profile.cumulative_bq(source),
            }
        )
        for source in profile.sources
    ]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    meta = {
        "r_eq_mm": profile.r_eq_mm,
        "roi_n_voxels": profile.roi_n_voxels,
        "min_radius_pct": profile.min_radius_pct,
        "dead_zone_pct": profile.dead_zone_pct,
        "excluded_n_voxels": profile.excluded_n_voxels,
        "sources": list(profile.sources),
        "crossover_pct": crossover_pct(profile),
    }
    return frame, meta


def profile_frame(
    npz_path: Path,
    roi: str,
    *,
    true_source: str = TRUE_SOURCE_AUTO,
    voxel_size_mm: float = 4.0,
    bin_width_pct: float = DEFAULT_BIN_WIDTH_PCT,
    max_pct: float = DEFAULT_MAX_PCT,
    min_voxels: int = DEFAULT_MIN_VOXELS,
    exclude_other_lesions: bool = True,
) -> tuple[pd.DataFrame, dict, str | None]:
    """Cached radial profile for one ROI at one timepoint.

    Returns ``(frame, meta, error)``. On failure the frame is empty and *error*
    carries the message to render — the page draws several ROIs and timepoints
    in sequence and one unusable NPZ must not take the whole tab down.
    """
    try:
        mtime_ns = npz_path.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    try:
        frame, meta = _profile_cached(
            str(npz_path),
            mtime_ns,
            roi,
            true_source,
            float(voxel_size_mm),
            float(bin_width_pct),
            float(max_pct),
            int(min_voxels),
            bool(exclude_other_lesions),
        )
    except (KeyError, ValueError, OSError) as exc:
        return pd.DataFrame(), {}, str(exc)
    return frame, meta, None


def band_summary(frame: pd.DataFrame, lo_pct: float, hi_pct: float) -> pd.DataFrame:
    """Per-source totals over the shells whose centre falls inside the band.

    One row per source: the activity that band holds (Bq), its mean
    concentration weighted by shell volume (Bq/mL), and — when a ``true`` series
    is present — the percent error against it. This is the number behind the
    slider: pick 100–130 % and it reports how much activity each source puts in
    the spill ring.
    """
    if frame.empty:
        return pd.DataFrame()
    band = frame[(frame["radius_pct"] >= lo_pct) & (frame["radius_pct"] <= hi_pct)]
    if band.empty:
        return pd.DataFrame()
    rows = (
        band.groupby("source", as_index=False)
        .agg(
            activity_bq=("activity_bq", lambda s: float(np.nansum(s))),
            volume_ml=("shell_volume_ml", "sum"),
            n_voxels=("n_voxels", "sum"),
        )
        .assign(shells=len(band["radius_pct"].unique()))
    )
    # Shell volume is repeated per source, so the per-source sum is already the
    # band volume; dividing the band's activity by it gives the volume-weighted
    # mean concentration rather than a mean of shell means.
    rows["conc_bq_ml"] = np.where(
        rows["volume_ml"] > 0, rows["activity_bq"] / rows["volume_ml"], np.nan
    )
    truth = rows.loc[rows["source"] == "true", "activity_bq"]
    if not truth.empty and float(truth.iloc[0]) != 0.0:
        ref = float(truth.iloc[0])
        rows["pct_vs_true"] = (rows["activity_bq"] - ref) / ref * 100.0
    order = {s: i for i, s in enumerate(SOURCES)}
    return rows.sort_values("source", key=lambda c: c.map(order)).reset_index(drop=True)
