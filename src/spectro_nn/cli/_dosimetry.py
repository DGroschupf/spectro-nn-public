"""``spectro dosimetry`` — argument handling and the printed summary.

Everything below is presentation: number formatting, the summary table, and the
Typer-facing entry point. The workflow lives in ``application.dosimetry``, the
science in ``core.dosimetry``, and the NPZ reading in
``io.dosimetry_npz``.

The public names of those layers are re-exported here because
``scripts/dosimetry.py``, ``scripts/recalculate_dosimetries.py`` and the
frontend dosimetry service import them from this module.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from spectro_nn.application.dosimetry import SOURCES, compute_dosimetry
from spectro_nn.core.dosimetry.curves import (
    LU177_HALFLIFE_HOURS,
    fit_tac,
    hybrid_auc,
    s_value_gy_per_bq_s,
)
from spectro_nn.core.dosimetry.grid import VOXEL_SPACING_MM, VOXEL_VOLUME_ML
from spectro_nn.core.dosimetry.rois import (
    MARGIN_SUFFIX,
    build_roi_masks,
    compute_shape_metrics,
)
from spectro_nn.io.dosimetry_npz import (
    TRUE_SOURCE_AUTO,
    TRUE_SOURCE_CHOICES,
    load_npz,
    resolve_input_key,
    resolve_true_key,
)

logger = logging.getLogger(__name__)

__all__ = [
    "LU177_HALFLIFE_HOURS",
    "MARGIN_SUFFIX",
    "SOURCES",
    "TRUE_SOURCE_AUTO",
    "TRUE_SOURCE_CHOICES",
    "VOXEL_VOLUME_ML",
    "build_roi_masks",
    "compute_dosimetry",
    "compute_shape_metrics",
    "fit_tac",
    "hybrid_auc",
    "load_npz",
    "resolve_input_key",
    "resolve_true_key",
    "run_dosimetry",
    "s_value_gy_per_bq_s",
]


def _fmt(val: float | None, width: int = 8, decimals: int = 4) -> str:
    """Format a float or return empty string for None."""
    if val is None:
        return " " * width
    return f"{val:>{width}.{decimals}f}"


def _sci(val: float | None, width: int = 13) -> str:
    """Format a float in scientific notation, or blanks for None."""
    if val is None:
        return " " * width
    return f"{val:>{width}.4e}"


def _fmt_half_life(val: float | None, width: int = 10) -> str:
    """T_eff column: fixed-point normally, scientific once it stops fitting.

    A rejected fit reports half-lives like 1.6e9 h, which printed as 12 digits
    and shifted every column after it out of alignment on exactly the rows worth
    reading.
    """
    if val is None:
        return " " * width
    if abs(val) >= 10 ** (width - 3):
        return f"{val:>{width}.2e}"
    return f"{val:>{width}.2f}"


def _enabled_sources(result: dict) -> list[str]:
    """Sources present in this run, in report order."""
    return [
        s
        for s, on in (
            ("input", True),
            ("prediction", result["has_prediction"]),
            ("true", result["has_true"]),
        )
        if on
    ]


def _summary_row(r: dict, roi: str, source: str, first: bool, with_dose: bool) -> str:
    """One ROI/source line of the summary table."""
    label = roi if first else ""
    vol = f"{r.get('volume_ml', 0.0):>10.2f}" if first else " " * 10
    tail = r.get(f"hybrid_tail_source_{source}") or ""
    line = (
        f"{label:<28} {vol} {source:<11} "
        f"{_sci(r.get(f'a0_bq_{source}'))} "
        f"{_fmt_half_life(r.get(f'eff_half_life_hours_{source}'))} "
        f"{_fmt(r.get(f'r_squared_{source}'), 8)} "
        f"{_sci(r.get(f'cumulated_activity_{source}'))} "
        f"{_sci(r.get(f'cumulated_activity_hybrid_{source}'))} "
        f"{tail:<8}"
    )
    if with_dose:
        line += (
            f" {_fmt(r.get(f'dose_gy_{source}'), 12, 4)}"
            f" {_fmt(r.get(f'dose_gy_hybrid_{source}'), 12, 4)}"
        )
    if r.get(f"fit_failed_{source}"):
        line += "  [fit failed]"
    elif r.get(f"fit_unreliable_{source}"):
        line += f"  [unreliable: {r.get(f'fit_unreliable_reason_{source}')}]"
    return line


def _summary_pct_lines(r: dict) -> list[str]:
    """Percent-difference lines under one ROI: fitted AUC, then hybrid AUC."""
    lines: list[str] = []
    for flavour, suffix in (("fit", ""), ("hybrid", "_hybrid")):
        parts = [
            f"{name}={val:+.1f}%"
            for name, key in (
                ("pred_vs_in", "pct_diff_prediction_vs_input"),
                ("in_vs_true", "pct_diff_input_vs_true"),
                ("pred_vs_true", "pct_diff_prediction_vs_true"),
            )
            if (val := r.get(f"{key}{suffix}")) is not None
        ]
        if parts:
            lines.append(f"{'':<28} {'':<10} {flavour:<11} {'  '.join(parts)}")
    return lines


def _print_summary(result: dict) -> None:
    """Print one row per ROI and source: fit parameters, both AUCs, optional dose."""
    with_dose = result.get("dose_enabled", False)
    sources = _enabled_sources(result)

    header = (
        f"{'ROI':<28} {'Vol (mL)':>10} {'source':<11} {'A0 (Bq)':>13} "
        f"{'T_eff (h)':>10} {'R^2':>8} {'AUC (Bq*s)':>13} {'AUC_hyb':>13} "
        f"{'tail':<8}"
    )
    if with_dose:
        header += f" {'Dose (Gy)':>12} {'Dose_hyb (Gy)':>12}"
    print(header)
    print("-" * len(header))

    for roi, r in result["rois"].items():
        for i, source in enumerate(sources):
            print(_summary_row(r, roi, source, i == 0, with_dose))
        for line in _summary_pct_lines(r):
            print(line)


def run_dosimetry(
    folder: Path,
    output: Path | None,
    true_source: str = TRUE_SOURCE_AUTO,
    with_dose: bool = False,
    require_lesion_map: bool = True,
    voxel_size_mm: float = VOXEL_SPACING_MM[0],
) -> dict:
    """Compute dosimetry over a timepoint folder, optionally writing a JSON file.

    Returns the result dict; prints a per-ROI summary table. Raises
    ``FileNotFoundError`` / ``ValueError`` which the CLI maps to exit codes.
    """
    result = compute_dosimetry(
        folder,
        true_source=true_source,
        with_dose=with_dose,
        require_lesion_map=require_lesion_map,
        voxel_size_mm=voxel_size_mm,
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved dosimetric metrics to {output}")

    _print_summary(result)
    return result
