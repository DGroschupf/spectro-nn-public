#!/usr/bin/env python
"""Split a multi-timepoint dataset into one dataset per timepoint.

    <dataset>/{train,val,test}/patient-001_...-t24.npz
        -> <dataset>_24h/{train,val,test}/patient-001_...-t24.npz
           <dataset>_48h/...   <dataset>_72h/...   <dataset>_168h/...

The new datasets are created next to the source, under the same name plus
``_<hours>h``. The timepoint is the ``-t<hours>`` token that ends every file
name. Files keep their name and their split, so every patient stays in the
split the full cohort put it in, and the source is only read.

Files are linked, not copied, by default: relative symlinks, so the datasets
stay valid when the whole ``training_data`` folder is moved or rsynced with
``-a`` (the source dataset has to sit next to them on the other side too).
Use ``--mode copy`` for stand-alone folders, or on a filesystem without links.

Each new dataset gets a ``timepoint_split.json`` recording where it came from.
Re-running is safe: files already in place are kept, so a grown source dataset
only adds the new cases.

Usage (standard library only, so plain ``python3`` runs it; DATASET is
``<training_data_root>/<dataset>``):
    python3 scripts/split_dataset_by_timepoint.py DATASET --dry-run
    python3 scripts/split_dataset_by_timepoint.py DATASET

Train on the result with ``data.training_data=<dataset>_24h``; the presets
``exp1_v7d2_v8c2_safe_{24h,48h,72h,168h}`` do exactly that.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

# "...-smimaponly-t24.npz" -> 24. Also accepts "_t24" and a trailing "h".
_TIMEPOINT = re.compile(r"[-_]t(\d+)h?\.npz$", re.IGNORECASE)

MODES = ("symlink", "hardlink", "copy")
PROVENANCE_FILENAME = "timepoint_split.json"
# Carried over from the source's manifest.json when it has one.
_MANIFEST_KEYS = ("dataset_id", "name", "version", "generated_at", "spectro_git_sha")


def timepoint_hours(filename: str) -> int | None:
    """Hours post injection encoded in ``filename``; ``None`` without a token."""
    match = _TIMEPOINT.search(filename)
    return int(match.group(1)) if match else None


def suffix_for(hours: int) -> str:
    """Folder suffix of one timepoint's dataset (24 -> ``_24h``)."""
    return f"_{hours}h"


def plan_split(dataset: Path) -> tuple[dict[int, dict[str, list[Path]]], list[Path]]:
    """Group every archive of ``dataset`` by timepoint and split.

    Returns ``({hours: {split: [files]}}, files_without_a_timepoint)``. A split
    is any immediate sub-folder holding ``*.npz`` archives.
    """
    plan: dict[int, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    unmatched: list[Path] = []
    for split_dir in sorted(p for p in dataset.iterdir() if p.is_dir()):
        for archive in sorted(split_dir.glob("*.npz")):
            hours = timepoint_hours(archive.name)
            if hours is None:
                unmatched.append(archive)
            else:
                plan[hours][split_dir.name].append(archive)
    return {h: dict(plan[h]) for h in sorted(plan)}, unmatched


def incomplete_series(plan: dict[int, dict[str, list[Path]]]) -> dict[str, list[int]]:
    """Cases that lack a timepoint: ``{case: [missing hours]}``.

    A case is the file name without its timepoint token. Worth knowing before
    a dosimetry comparison, which needs the whole time-activity curve.
    """
    seen: dict[str, set[int]] = defaultdict(set)
    for hours, splits in plan.items():
        for files in splits.values():
            for archive in files:
                seen[_TIMEPOINT.sub("", archive.name)].add(hours)
    every = set(plan)
    return {
        case: sorted(every - hours)
        for case, hours in sorted(seen.items())
        if hours != every
    }


def _same_file(src: Path, dst: Path, mode: str) -> bool:
    """Whether ``dst`` already is what this mode would put there."""
    if dst.is_symlink() != (mode == "symlink"):
        return False
    if not dst.exists():  # a symlink whose target is gone
        return False
    if mode == "copy":
        return dst.stat().st_size == src.stat().st_size
    return src.samefile(dst)


def place(src: Path, dst: Path, mode: str, *, force: bool = False) -> str:
    """Put ``src`` at ``dst``; returns ``new``, ``kept`` or ``replaced``."""
    status = "new"
    if dst.exists() or dst.is_symlink():
        if _same_file(src, dst, mode):
            return "kept"
        if not force:
            raise FileExistsError(
                f"{dst} exists and is not a {mode} of {src.name}; "
                "pass --force to replace it"
            )
        dst.unlink()
        status = "replaced"
    if mode == "symlink":
        dst.symlink_to(os.path.relpath(src.absolute(), dst.parent.absolute()))
        if not dst.exists():
            raise OSError(f"{dst} does not resolve to {src}")
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)
    return status


def _provenance(dataset: Path, hours: int, mode: str, counts: dict[str, int]) -> dict:
    record: dict[str, object] = {
        "source_dataset": dataset.name,
        "timepoint": f"t{hours}",
        "hours_post_injection": hours,
        "mode": mode,
        "counts": counts,
        "created_by": "scripts/split_dataset_by_timepoint.py",
    }
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        try:
            source = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            source = None
        if isinstance(source, dict):
            record["source_manifest"] = {
                key: source[key] for key in _MANIFEST_KEYS if key in source
            }
    return record


def write_split(
    dataset: Path,
    plan: dict[int, dict[str, list[Path]]],
    mode: str,
    *,
    force: bool = False,
) -> dict[str, int]:
    """Create every per-timepoint dataset; returns the new/kept/replaced counts."""
    tally = {"new": 0, "kept": 0, "replaced": 0}
    for hours, splits in plan.items():
        target = dataset.with_name(dataset.name + suffix_for(hours))
        for split, files in splits.items():
            split_dir = target / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for archive in files:
                tally[place(archive, split_dir / archive.name, mode, force=force)] += 1
            stale = sorted(
                p.name
                for p in split_dir.glob("*.npz")
                if p.name not in {f.name for f in files}
            )
            if stale:
                print(
                    f"WARNING: {split_dir} holds {len(stale)} archive(s) the source "
                    f"no longer has (e.g. {stale[0]}); training would load them.",
                    file=sys.stderr,
                )
        counts = {split: len(files) for split, files in splits.items()}
        (target / PROVENANCE_FILENAME).write_text(
            json.dumps(_provenance(dataset, hours, mode, counts), indent=2) + "\n",
            encoding="utf-8",
        )
    return tally


def _print_plan(dataset: Path, plan: dict[int, dict[str, list[Path]]]) -> None:
    splits = sorted({split for per_tp in plan.values() for split in per_tp})
    width = max(len(dataset.name + suffix_for(h)) for h in plan)
    print(f"{'dataset':<{width}}  " + "  ".join(f"{s:>6}" for s in splits))
    for hours, per_tp in plan.items():
        counts = "  ".join(f"{len(per_tp.get(s, [])):>6}" for s in splits)
        print(f"{dataset.name + suffix_for(hours):<{width}}  {counts}")
    missing = incomplete_series(plan)
    if missing:
        example = ", ".join(
            f"{case} (no {'/'.join(f't{h}' for h in hours)})"
            for case, hours in list(missing.items())[:3]
        )
        print(f"{len(missing)} case(s) lack a timepoint, e.g. {example}")


def main(argv: list[str] | None = None) -> int:
    """Split the dataset named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="Dataset folder holding the splits.")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="symlink",
        help="How files reach the new datasets (default: relative symlinks).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the table, write nothing."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace files in the new datasets that differ from the source.",
    )
    args = parser.parse_args(argv)

    dataset = args.dataset.expanduser().absolute()
    if not dataset.is_dir():
        print(f"ERROR: {dataset} is not a directory.", file=sys.stderr)
        return 2
    plan, unmatched = plan_split(dataset)
    if unmatched:
        print(
            f"ERROR: {len(unmatched)} archive(s) carry no -t<hours> token, e.g. "
            f"{unmatched[0]}. Nothing was written.",
            file=sys.stderr,
        )
        return 2
    if len(plan) < 2:
        found = ", ".join(f"t{h}" for h in plan) or "no *.npz in any sub-folder"
        print(f"ERROR: nothing to split in {dataset} ({found}).", file=sys.stderr)
        return 2

    _print_plan(dataset, plan)
    if args.dry_run:
        print("dry run: nothing written.")
        return 0
    try:
        tally = write_split(dataset, plan, args.mode, force=args.force)
    except OSError as exc:
        hint = (
            " If this filesystem has no links, use --mode copy."
            if args.mode != "copy" and not isinstance(exc, FileExistsError)
            else ""
        )
        print(f"ERROR: {exc}.{hint}", file=sys.stderr)
        return 2
    print(
        f"{args.mode}: {tally['new']} new, {tally['kept']} already in place, "
        f"{tally['replaced']} replaced -> {dataset.parent}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
