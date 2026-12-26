#!/usr/bin/env python
"""Host RAM ``training.cache_rate: 1.0`` needs on a real split, from headers.

``CacheDataset`` caches the deterministic prefix of the train transforms, and
that prefix ends at the random crop — so what is held is one FULL-VOLUME
float32 tensor per loaded key per patient, independent of ``patch_size``. The
size of that is not a config value: it is (patients x keys x voxels), and the
patient count and the z-extents only exist on the machine holding the data.

This reports the number instead of estimating it. It is HOST RAM, unrelated to
``optimization.memory_guard.budget_gb``, which prices VRAM.

Reads the ``.npy`` header of every member (~128 bytes, nothing decompressed),
and discovers patients through the adapter's own ``_detect_format`` /
``_discover_patients``, so the set measured is the set training will cache —
incomplete patient directories the adapter drops are dropped here too.

Usage:
    uv run python scripts/estimate_cache_ram.py +experiment=archived/search_arch_v7
    uv run python scripts/estimate_cache_ram.py +experiment=archived/search_arch_v7 \
        --mem-gb 128 --split train
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

from spectro_nn.adapters.dataset_inspector import _nifti_shape, _npz_member_shape
from spectro_nn.adapters.npz_nifti_adapter import _detect_format, _discover_patients
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.volume_roles import VolumeRole, required_keys

_SPLIT_ATTR = {"train": "train_path", "val": "val_path", "test": "eval_path"}

#: EnsureTyped(dtype="float32") runs before the crop, so every cached volume is
#: float32 whatever it was stored as.
_BYTES_PER_VOXEL = 4
_GB = 1024**3


def _cached_keys(config: ExperimentConfig) -> tuple[tuple[str, ...], dict[str, str]]:
    """The pipeline keys the train transforms load, and their disk keys."""
    volumes = config.data.volumes
    keys = list(required_keys(volumes.input))
    if volumes.lesion_map:
        keys.append(VolumeRole.LESION_MAP.value)
    return tuple(dict.fromkeys(keys)), volumes.source_key_map()


def _volume_bytes(path: Path, disk_key: str) -> int | None:
    """Cached size of one volume, from its header. ``None`` if unreadable."""
    try:
        shape = (
            _npz_member_shape(path, disk_key)
            if path.suffix == ".npz"
            else _nifti_shape(path)
        )
    except (KeyError, OSError, ValueError):
        return None
    return math.prod(shape) * _BYTES_PER_VOXEL


def _patient_bytes(
    entry: dict[str, str], keys: tuple[str, ...], key_map: dict[str, str]
) -> int | None:
    """Sum of every cached volume for one patient."""
    total = 0
    for key in keys:
        size = _volume_bytes(Path(entry[key]), key_map.get(key, key))
        if size is None:
            return None
        total += size
    return total


def _recommend(total_gb: float, mem_gb: float, reserve_gb: float) -> float:
    """Largest cache_rate that leaves ``reserve_gb`` free, rounded down to 0.05."""
    usable = max(0.0, mem_gb - reserve_gb)
    if total_gb <= 0:
        return 1.0
    return min(1.0, math.floor(usable / total_gb * 20) / 20)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra overrides, exactly as passed to the CLI (e.g. data=nuk).",
    )
    parser.add_argument("--split", default="train", choices=sorted(_SPLIT_ATTR))
    parser.add_argument(
        "--mem-gb",
        type=float,
        default=128.0,
        help="Host RAM the job reserves (#SBATCH --mem). Default 128.",
    )
    parser.add_argument(
        "--reserve-gb",
        type=float,
        default=24.0,
        help="RAM left for workers, model host copies and eval. Default 24.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Estimate the host RAM a preset's training cache needs."""
    import typer

    from spectro_nn.cli.app import compose_config

    args = _build_parser().parse_args(argv)
    try:
        config = compose_config(args.overrides, attach_file_log=False)
    except typer.Exit as exit_signal:
        # compose_config already logged the Hydra/pydantic error. The usual one:
        # `data` is an untyped dict, so a leaf absent from configs/hydra/data/*
        # needs `+data.train_path=...`, not `data.train_path=...`.
        return int(exit_signal.exit_code)

    root = Path(getattr(config.data, _SPLIT_ATTR[args.split]))
    if not root.is_dir():
        print(f"{args.split}: MISSING {root}")
        return 1

    keys, key_map = _cached_keys(config)
    print(f"split      : {args.split}  ({root})")
    print(f"cached keys: {', '.join(f'{k} -> {key_map.get(k, k)}' for k in keys)}")

    filenames, fmt = _detect_format(
        root, keys, key_map, tuple(key_map.get(k, k) for k in keys)
    )
    entries, dropped = _discover_patients(root, filenames, fmt)
    sizes = [size for e in entries if (size := _patient_bytes(e, keys, key_map))]
    if not sizes:
        print("no readable patients — nothing to measure")
        return 1
    if dropped:
        print(f"dropped by the adapter: {len(dropped)} ({', '.join(dropped[:5])})")
    if len(sizes) != len(entries):
        print(f"unreadable: {len(entries) - len(sizes)} patient(s), not counted")

    total_gb = sum(sizes) / _GB
    mb = [s / 1024**2 for s in sizes]
    print(f"\npatients   : {len(sizes)}")
    print(
        f"per patient: min {min(mb):.0f} MB   median {statistics.median(mb):.0f} MB"
        f"   max {max(mb):.0f} MB"
    )
    print(f"cache_rate 1.0 holds: {total_gb:.1f} GB")

    rate = _recommend(total_gb, args.mem_gb, args.reserve_gb)
    print(
        f"\nagainst --mem {args.mem_gb:.0f}G (reserving {args.reserve_gb:.0f} GB for "
        f"workers/eval): cache_rate up to {rate:.2f}"
    )
    if rate >= 1.0:
        print("  -> training.cache_rate: 1.0 fits. Nothing to change.")
    else:
        print(
            f"  -> lower training.cache_rate to {rate:.2f} in the experiment "
            f"config, or raise #SBATCH --mem to "
            f"{math.ceil((total_gb + args.reserve_gb) / 16) * 16:.0f}G."
        )
        print(
            "     A partial rate caches the FIRST cache_rate*N patients (MONAI "
            "keeps split order); the rest are re-read every visit."
        )
    print(
        "\nThis counts tensor payloads only. Confirm against the real job:\n"
        "  squeue --me                     # find the running array task\n"
        "  sstat -j <jobid>.batch --format=JobID,MaxRSS,AveRSS\n"
        "  seff <jobid>                    # after it finishes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
