"""Rescale saved predictions so their total activity matches a reference key."""

import argparse
from pathlib import Path

import numpy as np


def process_file(
    npz_path: Path, mode: str, reference_key: str = "recon_act_conc"
) -> None:
    """Rescale one prediction NPZ to the reference key's total activity."""
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}")
        return

    print(f"Processing: {npz_path}")
    with np.load(npz_path) as data:
        payload = {k: data[k] for k in data.files}

    if reference_key not in payload:
        print(
            f"Error: '{reference_key}' key not found in {npz_path}. "
            f"Available keys: {list(payload.keys())}"
        )
        return

    if "inference" not in payload and "prediction" not in payload:
        print(
            f"Error: 'inference' or 'prediction' key not found in {npz_path}. "
            f"Available keys: {list(payload.keys())}"
        )
        return

    reference = payload[reference_key]
    if "inference" in payload:
        inference = payload["inference"]
    else:
        inference = payload["prediction"]

    if mode == "body":
        if "segmentation_body" not in payload:
            print(
                f"  Error: 'segmentation_body' key not found in {npz_path} for "
                f"body mode. Available keys: {list(payload.keys())}"
            )
            return
        body_mask = payload["segmentation_body"] > 0
        total_recon = float(np.sum(reference[body_mask]))
        total_inference = float(np.sum(inference[body_mask]))
    else:
        total_recon = float(np.sum(reference))
        total_inference = float(np.sum(inference))

    if total_inference == 0:
        print("  Error: Total inference activity is zero, cannot rescale.")
        return

    scale_factor = total_recon / total_inference
    print(f"  Total {reference_key}: {total_recon}")
    print(f"  Total inference:       {total_inference}")
    print(f"  Scaling factor:       {scale_factor}")

    if "inference" in payload:
        payload["inference"] = inference * scale_factor
    else:
        payload["prediction"] = inference * scale_factor

    out_path = npz_path.parent / f"{npz_path.stem}_rescaled_to_input.npz"
    np.savez_compressed(out_path, **payload)
    print(f"  Saved rescaled data to: {out_path}\n")


def main() -> None:
    """Rescale predictions to match a reference key's total activity."""
    parser = argparse.ArgumentParser(
        description="Rescale prediction (inference) to match total activity of "
        "a reference key."
    )
    parser.add_argument(
        "npz_files",
        type=Path,
        nargs="+",
        help="Path to one or more inference .npz files",
    )
    parser.add_argument(
        "--mode",
        choices=["global", "body"],
        default="global",
        help="Rescaling mode: 'global' uses the whole volume, 'body' uses only "
        "the 'segmentation_body' mask.",
    )
    parser.add_argument(
        "--reference-key",
        default="recon_act_conc",
        help="NPZ key whose total activity the prediction is rescaled to match "
        "(default: recon_act_conc).",
    )
    args = parser.parse_args()

    for path in args.npz_files:
        process_file(path, args.mode, args.reference_key)


if __name__ == "__main__":
    main()
