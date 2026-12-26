"""Dosimetry workflow: timepoint folder -> per-ROI cumulated activity.

Sequences the layers. Volumes come from ``io.dosimetry_npz``, ROI masks
and activities from ``core.dosimetry.rois``, fits and integrals from
``core.dosimetry.curves``; this module decides which ROIs to build, which
sources to run, and assembles the result dict the CLI prints and writes.

Raises ``FileNotFoundError`` / ``ValueError`` so the CLI can map them to exit
codes; the frontend service shells out to the same command.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from spectro_nn.core.dosimetry.curves import (
    _MIN_TIMEPOINTS,
    REF_MASS_RED_BONE_MARROW_G,
    S_VALUE_RED_BONE_MARROW_MGY_MBQ_S,
    HybridAuc,
    TacFit,
    dose_gy,
    fit_tac,
    hybrid_auc,
    roi_mass_g,
    s_value_gy_per_bq_s,
)
from spectro_nn.core.dosimetry.grid import (
    TISSUE_DENSITY_G_ML,
    VOXEL_SPACING_MM,
    VOXEL_VOLUME_ML,
)
from spectro_nn.core.dosimetry.rois import (
    AGGREGATE_ROI,
    LESION_MARGIN_ITERS,
    MARROW_BONE_LABELS,
    build_roi_masks,
    compute_roi_shape_metrics,
    extract_roi_activities,
)
from spectro_nn.io.dosimetry_npz import (
    TRUE_SOURCE_AUTO,
    _timepoint_from_path,
    load_npz,
    resolve_input_key,
    resolve_true_key,
)

logger = logging.getLogger(__name__)

SOURCES = ("input", "prediction", "true")


def _pct(val: float | None, ref: float | None) -> float | None:
    if val is None or ref is None or ref == 0.0:
        return None
    return (val - ref) / ref * 100.0


def _build_roi_time_acts(
    datasets: list[dict[str, np.ndarray]],
    timed: list[tuple[float, Path]],
    roi_masks_by_tp: list[dict[str, np.ndarray]],
    roi_names: list[str],
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> dict[str, list[dict[str, float]]]:
    """Per-ROI list of per-timepoint activity dicts.

    Each timepoint is masked with its *own* ROI masks (``roi_masks_by_tp[i]``,
    built from that timepoint's own segmentation) rather than one shared mask
    — real patient anatomy/segmentation can shift between acquisitions. A ROI
    absent from a given timepoint's masks (e.g. a bone out of that scan's
    field of view) simply contributes no data point there.
    """
    roi_time_acts: dict[str, list[dict[str, float]]] = {r: [] for r in roi_names}
    for data, roi_masks, (tp_h, _) in zip(
        datasets, roi_masks_by_tp, timed, strict=True
    ):
        roi_acts = extract_roi_activities(data, roi_masks, voxel_volume_ml)
        for roi, acts in roi_acts.items():
            roi_time_acts[roi].append({"timepoint_hours": tp_h, **acts})
    return roi_time_acts


def _record_fit(
    entry: dict,
    source: str,
    fit: TacFit | None,
    s_value: float | None,
    with_dose: bool,
) -> float | None:
    """Write one source's fit outputs into *entry*; return its usable AUC.

    Returns ``None`` whenever the cumulated activity must not be used — the fit
    did not converge, or it converged to something physically inadmissible (see
    :func:`_fit_reliability`). Callers gate the ``pct_diff_*`` comparisons on
    that, so a flagged fit cannot leak into a downstream number.
    """
    if fit is None:
        entry[f"fit_failed_{source}"] = True
        entry[f"a0_bq_{source}"] = None
        entry[f"eff_half_life_hours_{source}"] = None
        entry[f"r_squared_{source}"] = None
        entry[f"fit_unreliable_{source}"] = True
        entry[f"fit_unreliable_reason_{source}"] = "no_convergence"
        entry[f"cumulated_activity_{source}"] = None
        if with_dose:
            entry[f"dose_gy_{source}"] = None
        return None

    auc = fit.cumulated_activity_bq_s
    entry[f"fit_failed_{source}"] = False
    entry[f"a0_bq_{source}"] = fit.a0_bq
    entry[f"eff_half_life_hours_{source}"] = fit.eff_half_life_hours
    entry[f"r_squared_{source}"] = fit.r_squared
    entry[f"fit_unreliable_{source}"] = not fit.is_reliable
    entry[f"fit_unreliable_reason_{source}"] = fit.unreliable_reason
    entry[f"cumulated_activity_{source}"] = auc
    if with_dose:
        entry[f"dose_gy_{source}"] = dose_gy(auc, s_value) if auc is not None else None
    return auc


def _record_hybrid(
    entry: dict,
    source: str,
    hybrid: HybridAuc | None,
    s_value: float | None,
    with_dose: bool,
) -> float | None:
    """Write one source's hybrid AUC into *entry*; return it.

    Unlike the fitted AUC this is never suppressed — the whole point is that a
    flagged fit still leaves a usable number behind.
    """
    auc = hybrid.cumulated_activity_bq_s if hybrid is not None else None
    entry[f"cumulated_activity_hybrid_{source}"] = auc
    entry[f"hybrid_tail_half_life_hours_{source}"] = (
        hybrid.tail_half_life_hours if hybrid is not None else None
    )
    entry[f"hybrid_tail_source_{source}"] = (
        hybrid.tail_source if hybrid is not None else None
    )
    if with_dose:
        entry[f"dose_gy_hybrid_{source}"] = (
            dose_gy(auc, s_value) if auc is not None else None
        )
    return auc


def _record_pct_diffs(
    entry: dict, aucs: dict[str, float | None], suffix: str = ""
) -> None:
    """Write the three cross-source percent differences for one AUC flavour."""
    if "prediction" in aucs:
        entry[f"pct_diff_prediction_vs_input{suffix}"] = _pct(
            aucs["prediction"], aucs["input"]
        )
    if "true" in aucs:
        entry[f"pct_diff_input_vs_true{suffix}"] = _pct(aucs["input"], aucs["true"])
        if "prediction" in aucs:
            entry[f"pct_diff_prediction_vs_true{suffix}"] = _pct(
                aucs["prediction"], aucs["true"]
            )


def _roi_dosimetry(
    tp_data: list[dict[str, float]],
    sources: list[str],
    with_dose: bool,
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> dict:
    """Fit and integrate every source's time-activity curve for one ROI.

    ``tp_data`` carries its own ``timepoint_hours`` per entry rather than a
    separately-passed full timepoint list, since a ROI missing at some
    timepoints (segmentation drift between real-patient scans) has fewer
    entries than ``datasets`` has timepoints.
    """
    timepoints_hours = [e["timepoint_hours"] for e in tp_data]
    n_voxels = tp_data[0].get("n_voxels", 0.0)

    entry: dict = {
        "n_voxels": n_voxels,
        "volume_ml": round(n_voxels * voxel_volume_ml, 2),
        "timepoints": tp_data,
    }

    s_value: float | None = None
    if with_dose:
        mass = roi_mass_g(n_voxels, voxel_volume_ml)
        s_value = s_value_gy_per_bq_s(mass)
        entry["mass_g"] = round(mass, 4)
        entry["s_value_gy_per_bq_s"] = s_value

    aucs: dict[str, float | None] = {}
    hybrid_aucs: dict[str, float | None] = {}
    for source in sources:
        acts = [e[source] for e in tp_data]
        fit = fit_tac(timepoints_hours, acts)
        aucs[source] = _record_fit(entry, source, fit, s_value, with_dose)
        hybrid_aucs[source] = _record_hybrid(
            entry, source, hybrid_auc(timepoints_hours, acts, fit), s_value, with_dose
        )

    _record_pct_diffs(entry, aucs)
    _record_pct_diffs(entry, hybrid_aucs, "_hybrid")

    return entry


def compute_dosimetry(
    folder: Path,
    true_source: str = TRUE_SOURCE_AUTO,
    with_dose: bool = False,
    require_lesion_map: bool = True,
    voxel_size_mm: float = VOXEL_SPACING_MM[0],
) -> dict:
    """Fit per-ROI time-activity curves over one timepoint folder.

    ``true_source`` selects the ground-truth array (see ``load_npz``).
    ``with_dose`` additionally converts cumulated activity to absorbed dose
    with a mass-rescaled red-bone-marrow S-value. ``require_lesion_map=False``
    (real patient data) tolerates NPZs with no ``lesion_map`` — only kidney
    (from ``segmentation``) and whole-body marrow ROIs come back.
    ``voxel_size_mm`` is the isotropic grid spacing (mm) the NPZs were
    resampled to (``target_isotropic_spacing_mm`` in
    ``co_registration_default.yaml``); defaults to the current pipeline value.

    Raises ``FileNotFoundError`` for a missing/empty folder and ``ValueError``
    for unparseable filenames, missing arrays, or fewer than three timepoints.
    """
    spacing = (voxel_size_mm, voxel_size_mm, voxel_size_mm)
    voxel_volume_ml = voxel_size_mm**3 / 1000.0

    if not folder.is_dir():
        msg = f"folder not found: {folder}"
        raise FileNotFoundError(msg)

    npz_files = sorted(folder.glob("*.npz"))
    if not npz_files:
        msg = f"no .npz files found in {folder}"
        raise FileNotFoundError(msg)

    # Pair each file with its timepoint and sort chronologically.
    timed: list[tuple[float, Path]] = sorted(
        (_timepoint_from_path(f), f) for f in npz_files
    )
    timepoints_hours = [t for t, _ in timed]

    if len(timepoints_hours) < _MIN_TIMEPOINTS:
        msg = (
            f"at least {_MIN_TIMEPOINTS} timepoints required to fit a "
            "two-parameter mono-exponential time-activity curve, got "
            f"{len(timepoints_hours)}."
        )
        raise ValueError(msg)

    print(f"Found {len(timed)} timepoints: {timepoints_hours} h")

    datasets = [
        load_npz(p, true_source=true_source, require_lesion_map=require_lesion_map)
        for _, p in timed
    ]

    # Real patient scans are independent acquisitions: the segmentation (and
    # therefore the grid it sits on) can legitimately differ between
    # timepoints, unlike synthetic phantom data. Build each timepoint's ROI
    # masks from its *own* segmentation instead of reusing timepoint 0's for
    # everything — reusing them crashed on any grid mismatch and silently
    # mis-masked anatomy on any grid match that had merely shifted.
    roi_sets = [build_roi_masks(d) for d in datasets]
    roi_masks_by_tp = [rs.masks for rs in roi_sets]
    roi_set = roi_sets[0]
    # Canonical ROI name order: first-seen across timepoints, so a bone only
    # segmented at some timepoints still gets reported (fitted from whichever
    # timepoints actually have it).
    roi_names = list(dict.fromkeys(name for rs in roi_sets for name in rs.masks))
    print(f"ROIs: {roi_names}")
    if any(set(rs.masks) != set(roi_set.masks) for rs in roi_sets[1:]):
        print(
            "ROI set differs across timepoints (segmentation changed) — ROIs "
            "missing at a timepoint are fitted from the remaining ones."
        )
    if roi_set.marrow_bones:
        print(
            f"Marrow bones ({len(roi_set.marrow_bones)}): {roi_set.marrow_bones} "
            f"-> '{AGGREGATE_ROI}'"
        )
    if roi_set.lesion_bearing_bones:
        print(
            f"Lesion-bearing bones: {roi_set.lesion_bearing_bones} "
            f"-> '{roi_set.lesion_bearing_roi}'"
        )
    elif "segmentation" not in datasets[0]:
        print(
            "No 'segmentation' array — marrow ROIs are skipped, only lesion "
            "ROIs are reported."
        )
    else:
        print(
            "No marrow bone overlaps a lesion — per-bone marrow ROIs are "
            "skipped, whole-marrow and lesion ROIs are still reported."
        )

    # Shape complexity metrics (from first timepoint masks).
    shape_metrics = compute_roi_shape_metrics(roi_set.masks, spacing)

    has_prediction = all("prediction" in d for d in datasets)
    has_true = all("true" in d for d in datasets)
    true_key = resolve_true_key(datasets[0], true_source)
    if not has_true:
        missing = [
            p.name for (_, p), d in zip(timed, datasets, strict=True) if "true" not in d
        ]
        print(
            f"No ground truth ('{true_source}') in {missing} — "
            "true / pred-vs-true comparisons are omitted."
        )

    sources = [
        s
        for s, on in (
            ("input", True),
            ("prediction", has_prediction),
            ("true", has_true),
        )
        if on
    ]

    roi_time_acts = _build_roi_time_acts(
        datasets, timed, roi_masks_by_tp, roi_names, voxel_volume_ml
    )

    roi_results: dict[str, dict] = {
        roi: {
            **_roi_dosimetry(
                roi_time_acts[roi],
                sources,
                with_dose,
                voxel_volume_ml,
            ),
            "shape": shape_metrics.get(roi, {}),
        }
        for roi in roi_names
    }

    result = {
        "timepoints_hours": timepoints_hours,
        "source_folder": str(folder),
        "timepoint_files": [{"hours": t, "filename": p.name} for t, p in timed],
        "voxel_size_mm": voxel_size_mm,
        "true_source": true_source,
        "true_key": true_key,
        # Which array was used as the uncorrected baseline. Recorded because
        # the auto-resolver has more than one candidate and the choice moves
        # every pct_diff_*_vs_input number in this result.
        "input_key": resolve_input_key(datasets[0]),
        "has_prediction": has_prediction,
        "has_true": has_true,
        "marrow_bone_labels": list(MARROW_BONE_LABELS),
        "marrow_bones": roi_set.marrow_bones,
        "lesion_bearing_bones": roi_set.lesion_bearing_bones,
        "whole_marrow_roi": roi_set.whole_marrow_roi,
        "lesion_bearing_marrow_roi": roi_set.lesion_bearing_roi,
        "lesion_margin_iters": LESION_MARGIN_ITERS,
        "dose_enabled": with_dose,
        "rois": roi_results,
    }
    if with_dose:
        result["s_value_ref_mgy_mbq_s"] = S_VALUE_RED_BONE_MARROW_MGY_MBQ_S
        result["ref_mass_g"] = REF_MASS_RED_BONE_MARROW_G
        result["tissue_density_g_ml"] = TISSUE_DENSITY_G_ML
    return result
