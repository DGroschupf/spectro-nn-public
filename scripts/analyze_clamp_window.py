#!/usr/bin/env python
"""What ``input_normalization.ct``'s clamp window actually does to a split.

The dataset check reports clamping per patient as one WARNING line. That line
cannot answer the question it provokes — *is the clipped mass signal or noise?*
— because it sees the volume, not the body mask. This does:

    * ``displacement`` — mean distance a voxel is moved onto the 0/1 rails,
      as a fraction of the window (i.e. in the [0, 1] units the network sees).
      This, not the count of clamped voxels, is what tells a wrong unit (a HU
      window over g/mL moves voxels by hundreds of percent) from a rectified
      noise floor (air dithering below 0 moves by ~1%).
    * the same number restricted to **inside the body mask**, which is where
      losing signal would actually cost something. Air is clamped to a constant
      0 by design; the body is not supposed to touch a rail at all.
    * the lossless window: the min/max over the split, so you can see what
      widening the window would have to cost.

Reads the volumes through the adapter's own discovery, so the patients measured
are the patients training loads.

Usage:
    uv run python scripts/analyze_clamp_window.py +experiment=archived/search_arch_v7
    uv run python scripts/analyze_clamp_window.py +experiment=archived/search_arch_v7 \
        --split val --limit 20 --per-patient
    uv run python scripts/analyze_clamp_window.py +experiment=archived/search_arch_v7 \
        --csv /tmp/clamp_train.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spectro_nn.adapters.dataset_inspector import _Patient, _patient_name
from spectro_nn.adapters.npz_nifti_adapter import _detect_format, _discover_patients
from spectro_nn.config.experiment import DatasetSchema, ExperimentConfig
from spectro_nn.core.volume_roles import VolumeRole

_SPLIT_ATTR = {"train": "train_path", "val": "val_path", "test": "eval_path"}

#: Mean displacement (fraction of the window) above which clamping is treated
#: as signal loss rather than a rectified noise floor. Same default as
#: ``ContentPolicy.max_clip_distortion``, which drives the start-of-run check.
_DISTORTION_LIMIT = 0.02


@dataclass(frozen=True)
class PatientClamp:
    """Everything the window does to one patient's anatomical volume."""

    name: str
    voxels: int
    data_lo: float
    data_hi: float
    below_frac: float
    above_frac: float
    displacement: float
    max_excess: float
    body_voxels: int
    body_below_frac: float
    body_above_frac: float
    body_displacement: float

    @property
    def clipped_frac(self) -> float:
        """Fraction of voxels clamped at either end of the window."""
        return self.below_frac + self.above_frac


def _fail(message: str) -> SystemExit:
    """Print and exit 1 — the script's only failure mode."""
    print(message)
    return SystemExit(1)


def _window(config: ExperimentConfig) -> tuple[str, float, float]:
    """The configured ``(disk key, lo, hi)``; exits when the clamp is unusable."""
    ct = config.input_normalization.ct
    if not ct.enabled:
        raise _fail(
            "input_normalization.ct.enabled is false — no clamp window to analyze."
        )
    lo, hi = float(ct.min_val), float(ct.max_val)
    if hi <= lo:
        raise _fail(f"empty window [{lo:g}, {hi:g}] — nothing to analyze.")
    return str(ct.key), lo, hi


def _measure(
    array: np.ndarray, body: np.ndarray | None, lo: float, hi: float
) -> tuple[float, float, float, float]:
    """``(below, above, displacement, max_excess)`` over the given voxels."""
    span = hi - lo
    excess = np.maximum(np.maximum(lo - array, array - hi), 0.0)
    if body is not None:
        array, excess = array[body], excess[body]
    if array.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.count_nonzero(array < lo)) / array.size,
        float(np.count_nonzero(array > hi)) / array.size,
        float(excess.mean()) / span,
        float(excess.max()) / span,
    )


def _analyze_patient(
    patient: _Patient, ct_key: str, mask_key: str | None, lo: float, hi: float
) -> PatientClamp | None:
    """One patient, or ``None`` when its volumes are unreadable."""
    try:
        arrays = patient.arrays()
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"  skipped {patient.name}: {exc}")
        return None
    array = arrays[ct_key]
    mask = arrays.get(mask_key) if mask_key else None
    body = (mask > 0) if mask is not None and mask.shape == array.shape else None

    below, above, displacement, max_excess = _measure(array, None, lo, hi)
    body_below, body_above, body_displacement, _ = (
        _measure(array, body, lo, hi) if body is not None else (0.0, 0.0, 0.0, 0.0)
    )
    return PatientClamp(
        name=patient.name,
        voxels=array.size,
        data_lo=float(array.min()),
        data_hi=float(array.max()),
        below_frac=below,
        above_frac=above,
        displacement=displacement,
        max_excess=max_excess,
        body_voxels=int(np.count_nonzero(body)) if body is not None else 0,
        body_below_frac=body_below,
        body_above_frac=body_above,
        body_displacement=body_displacement,
    )


def _patients(volumes: DatasetSchema, root: Path, keys: list[str]) -> list[_Patient]:
    """Adapter-discovered patients carrying exactly ``keys``."""
    key_map = volumes.source_key_map()
    disk = tuple(key_map.get(k, k) for k in keys)
    filenames, fmt = _detect_format(root, keys, key_map, disk)
    entries, dropped = _discover_patients(root, filenames, fmt)
    if dropped:
        print(f"dropped by the adapter: {len(dropped)} ({', '.join(dropped[:5])})")
    flat = fmt == "npz_flat"
    return [
        _Patient(_patient_name(entry, flat), entry, key_map, flat) for entry in entries
    ]


def _print_per_patient(results: list[PatientClamp]) -> None:
    print(
        f"\n{'patient':<58}{'range':>22}{'clipped':>10}{'displ':>8}{'body displ':>12}"
    )
    for row in sorted(results, key=lambda r: -r.body_displacement):
        span = f"[{row.data_lo:.4g}, {row.data_hi:.4g}]"
        print(
            f"{row.name[:57]:<58}{span:>22}{row.clipped_frac:>9.1%}"
            f"{row.displacement:>8.2%}{row.body_displacement:>12.2%}"
        )


def _print_summary(
    results: list[PatientClamp], ct_key: str, lo: float, hi: float
) -> None:
    """Split-level verdict: is the clamped mass air, or is it body signal?"""
    displacement = [r.displacement for r in results]
    body_displacement = [r.body_displacement for r in results]
    worst = max(results, key=lambda r: r.body_displacement)
    data_lo, data_hi = min(r.data_lo for r in results), max(r.data_hi for r in results)
    has_body = any(r.body_voxels for r in results)

    clipped = [r.clipped_frac for r in results]
    print(f"\npatients measured : {len(results)}")
    print(
        f"data range        : [{data_lo:.4g}, {data_hi:.4g}]  "
        f"vs window [{lo:g}, {hi:g}]"
    )
    print(
        f"clipped voxels    : median {statistics.median(clipped):.1%}"
        f"   max {max(clipped):.1%}"
    )
    print(
        f"displacement      : median {statistics.median(displacement):.2%}"
        f"   max {max(displacement):.2%}   (whole volume, fraction of the window)"
    )
    if has_body:
        print(
            f"  inside the body : median {statistics.median(body_displacement):.2%}"
            f"   max {max(body_displacement):.2%}   (worst: {worst.name})"
        )
        print(
            f"  body voxels on a rail (worst patient): "
            f"{worst.body_below_frac:.2%} below, {worst.body_above_frac:.2%} above"
        )
    else:
        print("  inside the body : no body mask in data.volumes — volume-wide only")

    limit = _DISTORTION_LIMIT
    decisive = max(body_displacement) if has_body else max(displacement)
    where = "inside the body" if has_body else "volume-wide"
    if decisive > limit:
        print(
            f"\nVERDICT: clamping moves data by {decisive:.2%} {where}, over the "
            f"{limit:.0%} limit.\n"
            f"  The window is losing signal. Check that [{lo:g}, {hi:g}] is in the "
            f"unit '{ct_key}' is stored in, and widen it to at least "
            f"[{data_lo:.4g}, {data_hi:.4g}]."
        )
        return
    print(
        f"\nVERDICT: clamping moves data by {decisive:.2%} {where}, under the "
        f"{limit:.0%} limit.\n"
        f"  The clamped mass is the air noise floor, not signal — it is rectified "
        f"onto a constant 0.\n"
        f"  A lossless window would be [{data_lo:.4g}, {data_hi:.4g}]; adopting it "
        f"rescales every voxel,\n"
        f"  so runs before and after are no longer comparable. Preserves noise, "
        f"costs comparability."
    )


def _write_csv(path: Path, results: list[PatientClamp]) -> None:
    fields = list(PatientClamp.__dataclass_fields__)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, "clipped_frac"])
        writer.writeheader()
        for row in results:
            writer.writerow(
                {f: getattr(row, f) for f in fields}
                | {"clipped_frac": row.clipped_frac}
            )
    print(f"\nper-patient CSV: {path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides, exactly as passed to the CLI (e.g. data=nuk).",
    )
    parser.add_argument("--split", default="train", choices=sorted(_SPLIT_ATTR))
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Measure only the first N patients (0 = the whole split).",
    )
    parser.add_argument(
        "--per-patient", action="store_true", help="Print one row per patient."
    )
    parser.add_argument("--csv", type=Path, default=None, help="Write per-patient CSV.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Report how a preset's CT window clamps the sampled volumes."""
    import typer

    from spectro_nn.cli.app import compose_config

    args = _build_parser().parse_args(argv)
    try:
        config = compose_config(args.overrides, attach_file_log=False)
    except typer.Exit as exit_signal:
        return int(exit_signal.exit_code)

    ct_key, lo, hi = _window(config)
    root = Path(getattr(config.data, _SPLIT_ATTR[args.split]))
    if not root.is_dir():
        raise _fail(f"{args.split}: MISSING {root}")

    volumes = config.data.volumes
    if volumes is None:
        raise _fail("data.volumes is unset — this config predates the role schema.")
    mask_key = volumes.role_map().get(VolumeRole.BODY_MASK.value)
    keys = [ct_key] + ([VolumeRole.BODY_MASK.value] if mask_key else [])
    print(f"split      : {args.split}  ({root})")
    print(f"window     : {ct_key} clamped to [{lo:g}, {hi:g}] -> [0, 1]")
    print(f"body mask  : {mask_key or '(none)'}")

    patients = _patients(volumes, root, keys)
    if args.limit:
        patients = patients[: args.limit]
    if not patients:
        raise _fail("no patients discovered — nothing to measure")

    results = [
        row
        for patient in patients
        if (row := _analyze_patient(patient, ct_key, mask_key, lo, hi)) is not None
    ]
    if not results:
        raise _fail("no readable patients — nothing to measure")

    if args.per_patient:
        _print_per_patient(results)
    _print_summary(results, ct_key, lo, hi)
    if args.csv:
        _write_csv(args.csv, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
