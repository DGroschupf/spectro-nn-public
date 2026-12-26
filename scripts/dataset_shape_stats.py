#!/usr/bin/env python
"""Volume-shape distribution of a dataset split, from ``.npy`` headers only.

The memory frontier a search space is built from (``scripts/probe_local_memory``)
is a function of *patch* size, which is a free choice. What is not a free choice
is the volume the patch is cut from: it caps how much context a patch can
possibly contain, and it is what a full-volume training or inference step has to
hold. Both numbers come from the same place — the spread of shapes on disk — and
neither is visible in a config.

``spectro check-data`` already reads these shapes, but it *compares* them (do a
patient's arrays agree with each other) and says nothing about their
distribution across the cohort. This reports the distribution: per axis, and as
voxel counts, which is the axis memory actually scales on.

Costs one zip-central-directory lookup plus a ~128-byte header read per patient,
so it runs over NFS on a few hundred patients in seconds. Nothing is
decompressed.

Patient discovery goes through the data adapter's own ``_detect_format`` /
``_discover_patients``, the same way ``dataset_inspector`` does it, so the shapes
reported are the shapes training will see — incomplete patient directories the
adapter drops are dropped here too, and reported.

Usage:
    uv run python scripts/dataset_shape_stats.py                    # data=auto
    uv run python scripts/dataset_shape_stats.py data=nuk
    uv run python scripts/dataset_shape_stats.py +experiment=archived/search_arch_v7
    uv run python scripts/dataset_shape_stats.py --memory-csv logs/probe_b200.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from spectro_nn.adapters.dataset_inspector import _nifti_shape, _npz_member_shape
from spectro_nn.adapters.npz_nifti_adapter import _detect_format, _discover_patients
from spectro_nn.config.experiment import ExperimentConfig

_SPLIT_ATTR = {"train": "train_path", "val": "val_path", "test": "eval_path"}


@dataclass(frozen=True)
class _SplitShapes:
    split: str
    shapes: list[tuple[int, ...]]
    dropped: list[str]
    missing: str | None = None


def _measure_key(config: ExperimentConfig) -> str:
    """The disk key to read shapes from: the first model input channel."""
    volumes = config.data.volumes
    inputs = list(volumes.input) if volumes is not None else []
    return inputs[0] if inputs else "recon_act_conc"


def _shape_of(path: Path, key: str) -> tuple[int, ...] | None:
    """Volume shape for one patient entry, header-only where the format allows."""
    if path.suffix == ".npz":
        try:
            return _npz_member_shape(path, key)
        except (KeyError, OSError, ValueError):
            return None
    try:
        return _nifti_shape(path)
    except (OSError, ValueError):
        return None


def _collect_split(split: str, root: Path, key: str) -> _SplitShapes:
    if not root.is_dir():
        return _SplitShapes(split, [], [], missing=str(root))
    filenames, fmt = _detect_format(root, [key], None, [key])
    entries, dropped = _discover_patients(root, filenames, fmt)
    shapes = []
    for entry in entries:
        shape = _shape_of(Path(next(iter(entry.values()))), key)
        if shape is not None and len(shape) == 3:
            shapes.append(shape)
    return _SplitShapes(split, shapes, dropped)


def _describe(values: list[int]) -> str:
    """Min / mean±std / max / median for one axis, formatted for a table."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return (
        f"{min(values):>6}{statistics.mean(values):>9.1f}{std:>8.1f}"
        f"{statistics.median(values):>8.1f}{max(values):>6}"
    )


def _print_axis_table(label: str, shapes: list[tuple[int, ...]]) -> None:
    print(f"\n{label}  (n={len(shapes)})")
    print(f"{'axis':>6}{'min':>6}{'mean':>9}{'std':>8}{'median':>8}{'max':>6}")
    for axis, name in enumerate(("0 (z)", "1 (y)", "2 (x)")):
        print(f"{name:>6}{_describe([s[axis] for s in shapes])}")
    voxels = [s[0] * s[1] * s[2] / 1e6 for s in shapes]
    std = statistics.stdev(voxels) if len(voxels) > 1 else 0.0
    print(
        f"{'Mvox':>6}{min(voxels):>6.1f}{statistics.mean(voxels):>9.1f}{std:>8.1f}"
        f"{statistics.median(voxels):>8.1f}{max(voxels):>6.1f}"
    )


def _print_shape_histogram(shapes: list[tuple[int, ...]], limit: int) -> None:
    counts: dict[tuple[int, ...], int] = {}
    for shape in shapes:
        counts[shape] = counts.get(shape, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    print(f"\ndistinct shapes: {len(counts)}")
    for shape, count in ranked[:limit]:
        pct = 100.0 * count / len(shapes)
        print(f"  {shape!s:<22}{count:>5}  {pct:>5.1f}%")
    if len(ranked) > limit:
        print(f"  ... {len(ranked) - limit} more")


def _print_patch_fit(shapes: list[tuple[int, ...]], patch: int) -> None:
    """How much of a volume a cubic patch covers, and how far it can slide.

    The number that decides whether searching patch size is worth a dimension.
    A patch with little translation freedom is not sampling context, it is
    sampling the whole volume with jitter — and once it exceeds an axis the
    cropper pads (``MixedAimedCropd._pad_to_patch`` / ``SpatialPadd``), so the
    extra size buys zeros rather than anatomy.
    """
    axes = ("z", "y", "x")
    print(f"\npatch {patch}^3 against these volumes")
    print(
        f"{'axis':>6}{'padded %':>10}{'mean free':>11}"
        f"{'median free':>13}{'max free':>10}"
    )
    for axis, name in enumerate(axes):
        extents = [s[axis] for s in shapes]
        free = [max(0, e - patch) for e in extents]
        padded = 100.0 * sum(1 for e in extents if e < patch) / len(extents)
        print(
            f"{name:>6}{padded:>9.1f}%{statistics.mean(free):>11.1f}"
            f"{statistics.median(free):>13.1f}{max(free):>10}"
        )
    covered = [min(1.0, patch**3 / (s[0] * s[1] * s[2])) * 100.0 for s in shapes]
    print(
        f"  patch covers {statistics.mean(covered):.1f}% of a volume on average "
        f"(median {statistics.median(covered):.1f}%, min {min(covered):.1f}%)"
    )


def _print_memory(shapes: list[tuple[int, ...]], args: argparse.Namespace) -> None:
    """Peak training allocation for a FULL-VOLUME step on the largest volume.

    A patch-based run is bounded by the patch, so its memory is independent of
    this. Full-volume training is not: the largest volume in the cohort sets the
    peak, which is why the maximum matters more here than the mean.
    """
    from spectro_nn.core.memory_model import fit_memory_model

    with Path(args.memory_csv).open(newline="") as handle:
        observations = [
            (
                int(row["blocks"]),
                int(row["patch"]),
                int(row["filters"]),
                int(row["batch"]),
                float(row["peak_gb"]),
            )
            for row in csv.DictReader(handle)
            if row["fits"] == "True"
        ]
    fit = fit_memory_model(observations)
    largest = max(shapes, key=lambda s: s[0] * s[1] * s[2])
    effective_patch = (largest[0] * largest[1] * largest[2]) ** (1 / 3)
    print(
        f"\nfull-volume training peak (GB) on the LARGEST volume {largest}, "
        f"batch {args.batch}"
    )
    print(f"{'blocks':>7}" + "".join(f"{f:>8}" for f in args.filters))
    for blocks in sorted(fit.levels):
        level = fit.levels[blocks]
        row = "".join(
            f"{level.peak_gb(filters=f, patch=effective_patch, batch=args.batch):>8.0f}"
            for f in args.filters
        )
        print(f"{blocks:>7}{row}")
    if fit.suspect_levels(args.model_tolerance):
        print(
            f"  depths {list(fit.suspect_levels(args.model_tolerance))} are NOT "
            "reproduced by the closed form — ignore their rows."
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides, exactly as passed to the CLI (e.g. data=nuk).",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument(
        "--key",
        default=None,
        help="Disk key to read shapes from (default: first data.volumes.input).",
    )
    parser.add_argument("--top", type=int, default=10, help="Shapes to list.")
    parser.add_argument(
        "--patch",
        type=int,
        nargs="+",
        default=[192],
        help="Cubic patch size(s) to report coverage and crop freedom for.",
    )
    parser.add_argument(
        "--memory-csv",
        default=None,
        help="probe_local_memory CSV; adds full-volume peak memory for the max.",
    )
    parser.add_argument("--filters", type=int, nargs="+", default=[64, 96, 128, 160])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--model-tolerance", type=float, default=0.02)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Report the volume shapes of a preset's dataset."""
    import typer

    from spectro_nn.cli.app import compose_config

    args = _build_parser().parse_args(argv)
    try:
        config = compose_config(args.overrides, attach_file_log=False)
    except typer.Exit as exit_signal:
        # compose_config has already logged the Hydra/pydantic error. Reminder
        # for the most common one: the `data` node is an untyped dict, so a leaf
        # absent from configs/hydra/data/*.yaml (train_path, val_path) needs
        # `+data.train_path=...`, not `data.train_path=...`.
        return int(exit_signal.exit_code)
    key = args.key or _measure_key(config)
    print(f"reading shapes from disk key: {key}")

    collected = [
        _collect_split(split, Path(path), key)
        for split in args.splits
        if (path := getattr(config.data, _SPLIT_ATTR[split], None)) is not None
    ]
    everything: list[tuple[int, ...]] = []
    for result in collected:
        if result.missing:
            print(f"\n{result.split}: MISSING {result.missing}")
            continue
        if result.dropped:
            print(
                f"\n{result.split}: {len(result.dropped)} incomplete patient(s) "
                f"dropped by the adapter: {', '.join(result.dropped[:5])}"
            )
        if not result.shapes:
            print(f"\n{result.split}: no readable volumes")
            continue
        _print_axis_table(result.split, result.shapes)
        everything.extend(result.shapes)

    if not everything:
        print("\nno shapes read — nothing to summarise")
        return 1
    _print_axis_table("ALL SPLITS", everything)
    _print_shape_histogram(everything, args.top)
    for patch in args.patch:
        _print_patch_fit(everything, patch)
    if args.memory_csv:
        _print_memory(everything, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
