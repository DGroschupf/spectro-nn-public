#!/usr/bin/env python3
r"""Calculate dosimetric metrics from 3D SPECT scans supplied as NIfTI folders.

Each folder corresponds to one timepoint (24h, 48h, 72h) and must contain:
    recon_act_conc.nii.gz   — raw SPECT input
    prediction.nii          — AI-corrected prediction
    segmentation.nii.gz     — TotalSegmentator mask

Usage:
    python scripts/dosimetry_nifti.py \
        data/patient01_24h/ \
        data/patient01_48h/ \
        data/patient01_72h/ \
        --output results/patient01_dosimetry.json

The curve integration is ``spectro_nn.core.dosimetry.curves`` -- the same
mono-exponential fit and hybrid AUC the rest of the project uses -- so this
script cannot drift from it.

Output JSON example (cumulated activity in Bq*s):
    {
      "lu177_halflife_hours": 159.5,
      "kidney_labels": [2, 3],
      "timepoints": [
        {"timepoint_hours": 24.0, "input_activity": 1.23e6,
         "prediction_activity": 1.45e6},
        {"timepoint_hours": 48.0, "input_activity": 9.80e5,
         "prediction_activity": 1.12e6},
        {"timepoint_hours": 72.0, "input_activity": 7.10e5,
         "prediction_activity": 8.30e5}
      ],
      "cumulated_activity_input": 1.16e12,
      "cumulated_activity_prediction": 1.35e12,
      "tail_half_life_hours_input": 92.3,
      "tail_source_input": "fitted",
      "tail_half_life_hours_prediction": 88.1,
      "tail_source_prediction": "fitted",
      "dose_gy_input": 1.84,
      "dose_gy_prediction": 2.15,
      "percentage_difference_prediction_vs_input": 16.82
    }
"""

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from spectro_nn.core.dosimetry.curves import (
    LU177_HALFLIFE_HOURS,
    fit_tac,
    hybrid_auc,
)

# Dosimetry constants for Gray calculation
LU177_MEAN_ENERGY_JOULES = 0.147 * 1.60218e-13  # 0.147 MeV/decay -> Joules
KIDNEY_DENSITY_KG_ML = 0.00104  # 1.04 g/mL = 0.00104 kg/mL
# Local-deposition self-dose from a mean activity CONCENTRATION [Bq/mL]:
# (Bq*s/mL) * (J/decay) / (kg/mL) = J/kg = Gy. The voxel volume cancels
# because the activity and the mass it irradiates scale with it alike.
DOSE_FACTOR_GY_PER_BQ_S_ML = LU177_MEAN_ENERGY_JOULES / KIDNEY_DENSITY_KG_ML


# TotalSegmentator kidney label indices
KIDNEY_LABELS = (2, 3)  # 2 = left kidney, 3 = right kidney

# Fixed timepoints post-injection [hours]
TIMEPOINTS_HOURS = [24.0, 48.0, 72.0]

# Expected filenames inside each timepoint folder
FILE_INPUT = "recon_act_conc.nii.gz"
FILE_PRED = "prediction.nii"
FILE_SEG = "segmentation.nii.gz"


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute kidney cumulated activity from NIfTI folders. "
            "Each folder must contain recon_act_conc.nii.gz, "
            "prediction.nii, and segmentation.nii.gz."
        ),
    )
    parser.add_argument(
        "folders",
        nargs=3,
        metavar="FOLDER",
        help="Three folders ordered 24h, 48h, 72h post-injection.",
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="JSON",
        help="Destination path for the output JSON file.",
    )
    return parser.parse_args()


def load_nifti(path: Path) -> np.ndarray:
    """Load a NIfTI file and return its data as float32."""
    if not path.exists():
        sys.exit(f"Error: file not found: {path}")
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)


def validate_folder(folder: Path) -> None:
    """Exit with a clear message if a required file is missing."""
    if not folder.is_dir():
        sys.exit(f"Error: not a directory: {folder}")
    for name in (FILE_INPUT, FILE_PRED, FILE_SEG):
        if not (folder / name).exists():
            sys.exit(f"Error: '{name}' missing in {folder}")


def extract_kidney_activity(
    input_vol: np.ndarray,
    pred_vol: np.ndarray,
    seg_vol: np.ndarray,
) -> dict[str, float]:
    """Sum voxel values within kidney mask for both input and prediction."""
    kidney_mask = np.isin(seg_vol, KIDNEY_LABELS)
    return {
        "input": float(input_vol[kidney_mask].sum()),
        "prediction": float(pred_vol[kidney_mask].sum()),
        "n_voxels": float(kidney_mask.sum()),
    }


def cumulated_activity(
    activities: list[float], timepoints: list[float]
) -> tuple[float, float, str]:
    """``(AUC [Bq*s/mL], tail half-life [h], tail source)`` via the package.

    Delegates to ``spectro_nn.core.dosimetry.curves``, which is the project's
    one dosimetry implementation. The local version this replaced was wrong
    twice over, and both errors ran the same way on every patient:

    * it began integrating at the FIRST scan, dropping the 0 -> 24h head that
      MIRD covers by holding A(t_1) constant; and
    * it extrapolated the post-72h tail at the *physical* 177Lu half-life
      (159.5 h), ignoring biological clearance. A kidney curve with a 50 h
      effective half-life got a tail 3.2x too large.

    On such a curve the two together gave 1.102e8 against the package's
    6.916e7 Bq*h -- +59.3% on the cumulated activity, and so on the dose.
    ``hybrid_auc`` caps the tail at the physical half-life only when the fit
    is inadmissible, which is the slowest a real curve can decay.
    """
    fit = fit_tac(timepoints, activities)
    auc = hybrid_auc(timepoints, activities, fit)
    if auc is None:
        sys.exit("Error: non-finite activities; cannot integrate the curve.")
    return (
        auc.cumulated_activity_bq_s,
        auc.tail_half_life_hours,
        auc.tail_source,
    )


def main() -> None:
    """Compare kidney cumulated activity across NIfTI folders."""
    args = parse_args()
    folders = [Path(f) for f in args.folders]

    for folder in folders:
        validate_folder(folder)

    activities_input: list[float] = []
    activities_prediction: list[float] = []
    n_voxels_list: list[float] = []
    timepoint_data = []

    # strict=True: argparse pins nargs=3 and TIMEPOINTS_HOURS has 3 entries, so a
    # mismatch means the hardcoded timepoints no longer describe the folders.
    for tp, folder in zip(TIMEPOINTS_HOURS, folders, strict=True):
        input_vol = load_nifti(folder / FILE_INPUT)
        pred_vol = load_nifti(folder / FILE_PRED)
        seg_vol = load_nifti(folder / FILE_SEG)

        act = extract_kidney_activity(input_vol, pred_vol, seg_vol)
        activities_input.append(act["input"])
        activities_prediction.append(act["prediction"])
        n_voxels_list.append(act["n_voxels"])
        timepoint_data.append(
            {
                "timepoint_hours": tp,
                "input_activity": act["input"],
                "prediction_activity": act["prediction"],
            }
        )

    auc_input, tail_h_input, tail_src_input = cumulated_activity(
        activities_input, TIMEPOINTS_HOURS
    )
    auc_prediction, tail_h_pred, tail_src_pred = cumulated_activity(
        activities_prediction, TIMEPOINTS_HOURS
    )

    avg_n_voxels = sum(n_voxels_list) / len(n_voxels_list) if n_voxels_list else 0.0

    def _dose(auc_bq_s: float) -> float:
        if avg_n_voxels <= 0:
            return 0.0
        return (auc_bq_s / avg_n_voxels) * DOSE_FACTOR_GY_PER_BQ_S_ML

    dose_gy_input = _dose(auc_input)
    dose_gy_prediction = _dose(auc_prediction)

    pct_diff = (
        None if auc_input == 0.0 else (auc_prediction - auc_input) / auc_input * 100.0
    )

    result = {
        "lu177_halflife_hours": LU177_HALFLIFE_HOURS,
        "kidney_labels": list(KIDNEY_LABELS),
        "timepoints": timepoint_data,
        # Bq*s, not Bq*h: the unit spectro_nn.core.dosimetry.curves works in.
        "cumulated_activity_input": auc_input,
        "cumulated_activity_prediction": auc_prediction,
        # Which half-life closed each curve, so a result is auditable:
        # "fitted" is the effective half-life from the three points,
        # "physical" the 159.5 h upper bound used when that fit is not
        # admissible.
        "tail_half_life_hours_input": tail_h_input,
        "tail_source_input": tail_src_input,
        "tail_half_life_hours_prediction": tail_h_pred,
        "tail_source_prediction": tail_src_pred,
        "dose_gy_input": dose_gy_input,
        "dose_gy_prediction": dose_gy_prediction,
        "percentage_difference_prediction_vs_input": pct_diff,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved dosimetric metrics to {out_path}")
    print(f"  AUC input:      {auc_input:.4e}")
    print(f"  AUC prediction: {auc_prediction:.4e}")
    print(f"  Dose input:      {dose_gy_input:.4f} Gy")
    print(f"  Dose prediction: {dose_gy_prediction:.4f} Gy")
    if pct_diff is not None:
        print(f"  Difference:     {pct_diff:+.2f}%")


if __name__ == "__main__":
    main()
