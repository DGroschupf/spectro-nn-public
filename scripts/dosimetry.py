#!/usr/bin/env python3
r"""Standalone wrapper around ``spectro dosimetry``.

The dosimetry logic now lives in ``spectro_nn.cli._dosimetry`` so the CLI
(``spectro dosimetry``) and the Streamlit UI share one implementation. This
script stays as a convenience entrypoint for direct invocation::

    python scripts/dosimetry.py \
        --folder data/patient01_timepoints/ \
        --output results/patient01_dosimetry.json

Filename convention for timepoints (hours post-injection):
    patient01_24h.npz, patient01_48h.npz, patient01_72h.npz
    or: 24h.npz, tp24h.npz, scan_48.0h.npz, etc.
    (regex: any number immediately followed by 'h' in the stem)

At least three timepoints are needed for the two-parameter mono-exponential fit.
"""

import argparse
import sys
from pathlib import Path

# Allow running from a checkout without an editable install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from spectro_nn.cli._dosimetry import run_dosimetry  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(
        description="Compute per-ROI cumulated activity and dose from "
        "multi-timepoint SPECT .npz files."
    )
    p.add_argument(
        "--folder",
        required=True,
        metavar="DIR",
        help="Folder containing one .npz file per timepoint. "
        "Timepoint hours are extracted from the filename (e.g. patient_24h.npz).",
    )
    p.add_argument(
        "--output",
        required=True,
        metavar="JSON",
        help="Destination path for the output JSON file.",
    )
    p.add_argument(
        "--true-source",
        default="auto",
        choices=("auto", "true_act_conc", "smi_map"),
        help="Ground-truth array to compare against.",
    )
    p.add_argument(
        "--dose",
        action="store_true",
        help="Also convert cumulated activity to absorbed dose [Gy] with a "
        "mass-rescaled red-bone-marrow S-value.",
    )
    return p.parse_args()


def main() -> None:
    """Run dosimetry on a folder of timepoint NPZs."""
    args = parse_args()
    try:
        run_dosimetry(
            Path(args.folder),
            Path(args.output),
            true_source=args.true_source,
            with_dose=args.dose,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
