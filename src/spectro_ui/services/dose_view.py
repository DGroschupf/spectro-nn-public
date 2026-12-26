"""Turn a dosimetry JSON into the tables the Dosimetry page charts.

The result file is a nested dict keyed by ROI, with every source (``input`` /
``prediction`` / ``true``) and every integration flavour (fitted / hybrid)
flattened into suffixed key names. Every chart on the page wants the same
data in tidy long form instead, so the reshaping lives here — one place to fix
a key name, and the page is left with layout only.

Pure pandas/dict work, no Streamlit: these functions are unit-testable.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

SOURCES: tuple[str, ...] = ("input", "prediction", "true")
"""Series a dosimetry result can carry, in the order charts should show them."""

FITTED_AUC = "cumulated_activity_bq_s"
HYBRID_AUC = "cumulated_activity_hybrid_bq_s"

_TP_RE = re.compile(r"(\d+(?:\.\d+)?)h", re.IGNORECASE)


def margin_suffix(payload: dict) -> str:
    """Suffix marking the dilated-lesion variants (``_margin3`` by default)."""
    return f"_margin{payload.get('lesion_margin_iters', 3)}"


def roi_kind(name: str, suffix: str) -> str:
    """Group ROIs so charts can separate lesions, kidneys and marrow."""
    if name.startswith("lesion_") and name.endswith(suffix):
        return "lesion (with margin)"
    if name.startswith("lesion_"):
        return "lesion"
    if name == "kidneys" or name.startswith("kidney_"):
        return "kidney"
    if name.startswith("clean_vertebrae_") or name == "all_clean_vertebraes":
        return "clean vertebra"
    if name.endswith(suffix):
        return "marrow (ring removed)"
    return "marrow"


def active_sources(payload: dict) -> list[str]:
    """The series actually present in this result."""
    present = {
        "input": True,
        "prediction": bool(payload.get("has_prediction")),
        "true": bool(payload.get("has_true")),
    }
    return [s for s in SOURCES if present[s]]


def roi_table(payload: dict) -> pd.DataFrame:
    """One row per (ROI, source): fit parameters, cumulated activity, dose."""
    suffix = margin_suffix(payload)
    rois: dict = payload.get("rois") or {}
    rows = [
        {
            "roi": roi,
            "kind": roi_kind(roi, suffix),
            "source": source,
            "n_voxels": r.get("n_voxels"),
            "volume_ml": r.get("volume_ml"),
            "a0_bq": r.get(f"a0_bq_{source}"),
            "eff_half_life_hours": r.get(f"eff_half_life_hours_{source}"),
            "r_squared": r.get(f"r_squared_{source}"),
            FITTED_AUC: r.get(f"cumulated_activity_{source}"),
            HYBRID_AUC: r.get(f"cumulated_activity_hybrid_{source}"),
            "hybrid_tail_source": r.get(f"hybrid_tail_source_{source}"),
            "dose_gy": r.get(f"dose_gy_{source}"),
            "fit_failed": bool(r.get(f"fit_failed_{source}")),
            "fit_unreliable": bool(r.get(f"fit_unreliable_{source}")),
            "fit_unreliable_reason": r.get(f"fit_unreliable_reason_{source}"),
        }
        for roi, r in rois.items()
        for source in active_sources(payload)
    ]
    df = pd.DataFrame(rows)
    if not payload.get("dose_enabled") and "dose_gy" in df.columns:
        df = df.drop(columns=["dose_gy"])
    return df


def lesion_table(roi_df: pd.DataFrame) -> pd.DataFrame:
    """Per-lesion voxel count and volume (one row per lesion, not per source)."""
    if roi_df.empty:
        return roi_df
    return (
        roi_df[roi_df["kind"] == "lesion"][["roi", "n_voxels", "volume_ml"]]
        .drop_duplicates()
        .sort_values("roi")
    )


def curve_table(payload: dict, run_label: str = "") -> pd.DataFrame:
    """Measured activity per (ROI, source, timepoint), optionally run-tagged."""
    rows: list[dict] = []
    for roi, r in (payload.get("rois") or {}).items():
        for tp in r.get("timepoints", []):
            for source in active_sources(payload):
                value = tp.get(source)
                if value is None:
                    continue
                row = {
                    "roi": roi,
                    "source": source,
                    "timepoint_hours": tp.get("timepoint_hours"),
                    "activity": value,
                }
                if run_label:
                    row["run"] = run_label
                rows.append(row)
    return pd.DataFrame(rows)


def auc_table(payload: dict, run_label: str, *, hybrid: bool = False) -> pd.DataFrame:
    """Cumulated activity per (ROI, source) for one result, tagged by run."""
    key = "cumulated_activity_hybrid" if hybrid else "cumulated_activity"
    rows = [
        {
            "run": run_label,
            "roi": roi,
            "kind": roi_kind(roi, margin_suffix(payload)),
            "source": source,
            "cumulated_activity_bq_s": r.get(f"{key}_{source}"),
        }
        for roi, r in (payload.get("rois") or {}).items()
        for source in active_sources(payload)
        if r.get(f"{key}_{source}") is not None
    ]
    return pd.DataFrame(rows)


def performance_table(payload: dict, *, hybrid: bool = False) -> pd.DataFrame:
    """Per-ROI percent differences, plus whether the prediction improved.

    ``improved`` is only defined where a ground truth exists: it says the
    prediction's cumulated activity landed closer to true than the input's did.
    """
    suffix = "_hybrid" if hybrid else ""
    rows: list[dict] = []
    for roi, r in (payload.get("rois") or {}).items():
        pred_vs_input = r.get(f"pct_diff_prediction_vs_input{suffix}")
        input_vs_true = r.get(f"pct_diff_input_vs_true{suffix}")
        pred_vs_true = r.get(f"pct_diff_prediction_vs_true{suffix}")
        if pred_vs_input is None and pred_vs_true is None:
            continue
        row = {
            "roi": roi,
            "kind": roi_kind(roi, margin_suffix(payload)),
            "pred_vs_input_%": pred_vs_input,
            "input_vs_true_%": input_vs_true,
            "pred_vs_true_%": pred_vs_true,
        }
        if input_vs_true is not None and pred_vs_true is not None:
            row["|input−true|_%"] = abs(input_vs_true)
            row["|pred−true|_%"] = abs(pred_vs_true)
            row["improved"] = abs(pred_vs_true) < abs(input_vs_true)
        rows.append(row)
    return pd.DataFrame(rows)


def spill_table(payload: dict, *, hybrid: bool = False) -> pd.DataFrame:
    """Activity sitting in the dilation ring around each lesion, per bone.

    Each marrow ROI is paired with its ring-removed sibling
    (``…_marginN``); the difference is the partial-volume spill the network is
    meant to pull back into the lesion.
    """
    suffix = margin_suffix(payload)
    key = "cumulated_activity_hybrid" if hybrid else "cumulated_activity"
    rois: dict = payload.get("rois") or {}
    rows: list[dict] = []
    for roi, r in rois.items():
        if roi.endswith(suffix) or roi.startswith("lesion_"):
            continue
        sibling = rois.get(f"{roi}{suffix}")
        if sibling is None:
            continue
        for source in active_sources(payload):
            full = r.get(f"{key}_{source}")
            core = sibling.get(f"{key}_{source}")
            if full is None or core is None or full == 0:
                continue
            rows.append(
                {
                    "bone": roi,
                    "source": source,
                    "auc_with_ring": full,
                    "auc_ring_removed": core,
                    "ring_auc": full - core,
                    "ring_share_%": (full - core) / full * 100.0,
                }
            )
    return pd.DataFrame(rows)


def timepoint_diffs(curve_df: pd.DataFrame) -> pd.DataFrame:
    """Per-timepoint percent differences between the sources of one ROI."""
    if curve_df.empty:
        return pd.DataFrame()
    wide = curve_df.pivot_table(
        index=["timepoint_hours", "roi"], columns="source", values="activity"
    ).reset_index()
    pairs = [
        ("pred_vs_input_%", "prediction", "input"),
        ("pred_vs_true_%", "prediction", "true"),
        ("input_vs_true_%", "input", "true"),
    ]
    columns = ["timepoint_hours"]
    for name, a, b in pairs:
        if a in wide.columns and b in wide.columns:
            wide[name] = (wide[a] - wide[b]) / wide[b].replace(0, pd.NA) * 100
            columns.append(name)
    return wide[columns] if len(columns) > 1 else pd.DataFrame()


def fit_problems(roi_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """``(failed, unreliable)`` descriptions, ready to drop into a warning."""
    if roi_df.empty:
        return [], []
    failed = roi_df[roi_df["fit_failed"]]
    unreliable = roi_df[roi_df["fit_unreliable"] & ~roi_df["fit_failed"]]
    return (
        [f"`{r}` ({s})" for r, s in zip(failed["roi"], failed["source"], strict=True)],
        [
            f"`{r}` ({s}: {why})"
            for r, s, why in zip(
                unreliable["roi"],
                unreliable["source"],
                unreliable["fit_unreliable_reason"],
                strict=True,
            )
        ],
    )


# ---------------------------------------------------------------------------
# Source NPZs (for the volume viewer)
# ---------------------------------------------------------------------------


def npz_folder(payload: dict, result_path: Path) -> Path | None:
    """Folder holding the timepoint NPZs this result was computed from."""
    src = payload.get("source_folder")
    if src:
        p = Path(str(src)).expanduser()
        if p.is_dir():
            return p
    # Fallback: the JSON usually lives next to (or inside) the NPZ folder.
    parent = Path(result_path).parent
    return parent if any(parent.glob("*.npz")) else None


def timepoint_npzs(payload: dict, folder: Path) -> list[tuple[float, Path]]:
    """``(hours, path)`` per timepoint NPZ, from the JSON or the filenames."""
    mapped = payload.get("timepoint_files") or []
    pairs = [
        (float(entry["hours"]), folder / entry["filename"])
        for entry in mapped
        if isinstance(entry, dict)
        and entry.get("hours") is not None
        and (folder / str(entry.get("filename", ""))).is_file()
    ]
    if pairs:
        return sorted(pairs)
    found: list[tuple[float, Path]] = []
    for npz in sorted(folder.glob("*.npz")):
        match = _TP_RE.search(npz.stem)
        if match:
            found.append((float(match.group(1)), npz))
    return sorted(found)
