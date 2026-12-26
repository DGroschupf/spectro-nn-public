#!/usr/bin/env python3
"""Render the parametrised ``run_*.sh`` SLURM submit scripts.

The training, finalize and retrain submit scripts differ only in hardware:
GPU type and count, partition, memory, wall time and whether the model is
replicated (DDP) or sharded (FSDP) across the GPUs. Copy-pasting those bodies
is how the job names drifted from the ``--gres`` lines. The source of truth is
therefore one table, ``slurm/job_matrix.yaml``, plus one template per job kind
under ``slurm/templates/``; this script renders the table through the
templates into the repo root.

The rendered scripts are committed so ``sbatch`` on the cluster needs nothing
but the checkout. ``tests/test_slurm_scripts.py`` runs ``--check`` so a stale
script fails the suite.

    python scripts/gen_slurm_scripts.py          # rewrite stale scripts
    python scripts/gen_slurm_scripts.py --check  # exit 1 when any is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
MATRIX = REPO / "slurm" / "job_matrix.yaml"
TEMPLATE_DIR = REPO / "slurm" / "templates"
OUT_DIR = REPO / "slurm"

KINDS: dict[str, str] = {"train": "Train", "finalize": "Finalize", "retrain": "Retrain"}
GPUS = ("a100", "b200")
DISTRIBUTED = ("auto", "fsdp")
LONG_PARTITION = "jobs-gpu-long"

_PLACEHOLDER = re.compile(r"\{\{(?P<key>[A-Z_]+)\}\}")
_MEM = re.compile(r"^\d+[MG]$")
# SLURM --time: [days-]hours:minutes:seconds
_TIME = re.compile(r"^(\d+-)?\d{1,2}:\d{2}:\d{2}$")
_SCRIPT_NAME = re.compile(r"^run_[a-z0-9_]+\.sh$")

_DISTRIBUTED_ARGS: dict[str, str] = {
    "auto": "            runtime.distributed=auto \\",
    "fsdp": (
        "            runtime.distributed=fsdp \\\n"
        "            runtime.fsdp.sharding_strategy=full_shard \\"
    ),
}


class MatrixError(ValueError):
    """A row of ``job_matrix.yaml`` is malformed."""


def load_matrix(path: Path = MATRIX) -> list[dict[str, Any]]:
    """Parse and validate the matrix; every row comes back with typed fields."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = raw.get("scripts") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not rows:
        msg = f"{path}: expected a non-empty 'scripts' list"
        raise MatrixError(msg)
    seen: set[str] = set()
    return [_validate_row(row, index, seen) for index, row in enumerate(rows)]


_REQUIRED = ("name", "kind", "gpu", "gpus", "partition", "mem", "time", "distributed")


def _validate_row(row: object, index: int, seen: set[str]) -> dict[str, Any]:
    required = _REQUIRED
    if not isinstance(row, dict):
        msg = f"scripts[{index}]: expected a mapping, got {type(row).__name__}"
        raise MatrixError(msg)
    missing = [key for key in required if key not in row]
    unknown = sorted(set(row) - set(required))
    if missing or unknown:
        msg = f"scripts[{index}]: missing {missing}, unknown {unknown}"
        raise MatrixError(msg)
    name = str(row["name"])
    checks = (
        (_SCRIPT_NAME.match(name), f"name {name!r} must look like run_<x>.sh"),
        (name not in seen, f"duplicate script name {name!r}"),
        (row["kind"] in KINDS, f"kind must be one of {sorted(KINDS)}"),
        (row["gpu"] in GPUS, f"gpu must be one of {GPUS}"),
        (isinstance(row["gpus"], int) and row["gpus"] > 0, "gpus must be >= 1"),
        (_MEM.match(str(row["mem"])), f"mem {row['mem']!r} must look like 128G"),
        (_TIME.match(str(row["time"])), f"time {row['time']!r} must be [D-]HH:MM:SS"),
        (
            row["distributed"] in DISTRIBUTED,
            f"distributed must be one of {DISTRIBUTED}",
        ),
    )
    for ok, message in checks:
        if not ok:
            msg = f"scripts[{index}] ({name}): {message}"
            raise MatrixError(msg)
    seen.add(name)
    return {**row, "name": name, "mem": str(row["mem"]), "time": str(row["time"])}


def job_name(row: dict[str, Any]) -> str:
    """``SpectroNN_<Kind>[Long]_<gpu>_<N>GPU[_FSDP]`` -- parsed by the tests."""
    label = KINDS[row["kind"]]
    if row["kind"] == "train" and row["partition"] == LONG_PARTITION:
        label += "Long"
    suffix = "_FSDP" if row["distributed"] == "fsdp" else ""
    return f"SpectroNN_{label}_{row['gpu']}_{row['gpus']}GPU{suffix}"


def title(row: dict[str, Any]) -> str:
    """Hardware summary of a matrix row, e.g. ``2x A100, FSDP, jobs-gpu, 08:00:00``."""
    parts = [f"{row['gpus']}x {row['gpu'].upper()}"]
    if row["distributed"] == "fsdp":
        parts.append("FSDP")
    parts.append(f"{row['partition']}, {row['time']}")
    return ", ".join(parts)


def render(row: dict[str, Any]) -> str:
    """The full text of the submit script for *row*."""
    template = (TEMPLATE_DIR / "_header.tmpl").read_text(encoding="utf-8") + (
        TEMPLATE_DIR / f"{row['kind']}.sh.tmpl"
    ).read_text(encoding="utf-8")
    values = {
        "KIND": row["kind"],
        "SCRIPT": row["name"],
        "TITLE": title(row),
        "JOB_NAME": job_name(row),
        "PARTITION": row["partition"],
        "GPU": row["gpu"],
        "GPUS": str(row["gpus"]),
        "MEM": row["mem"],
        "TIME": row["time"],
        "DISTRIBUTED_ARGS": _DISTRIBUTED_ARGS[row["distributed"]],
    }

    def _fill(match: re.Match[str]) -> str:
        key = match.group("key")
        if key not in values:
            msg = f"{row['kind']}.sh.tmpl: unknown placeholder {{{{{key}}}}}"
            raise MatrixError(msg)
        return values[key]

    return _PLACEHOLDER.sub(_fill, template)


def stale_scripts(rows: list[dict[str, Any]]) -> list[str]:
    """Names of matrix rows whose file is missing or differs from the render."""
    stale = []
    for row in rows:
        target = OUT_DIR / row["name"]
        current = target.read_text(encoding="utf-8") if target.is_file() else None
        if current != render(row):
            stale.append(row["name"])
    return stale


def write_scripts(rows: list[dict[str, Any]]) -> list[str]:
    """Render every row into ``slurm/``; return the names that changed."""
    changed = stale_scripts(rows)
    for row in rows:
        if row["name"] in changed:
            target = OUT_DIR / row["name"]
            target.write_text(render(row), encoding="utf-8")
            target.chmod(target.stat().st_mode | 0o111)
    return changed


def main(argv: list[str] | None = None) -> int:
    """Render the submit scripts, or with ``--check`` report stale ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 when any rendered script is out of date",
    )
    args = parser.parse_args(argv)
    try:
        rows = load_matrix()
        if args.check:
            stale = stale_scripts(rows)
            if stale:
                print("stale SLURM scripts (run scripts/gen_slurm_scripts.py):")
                for name in stale:
                    print(f"  {name}")
                return 1
            print(f"{len(rows)} generated SLURM scripts are up to date")
            return 0
        changed = write_scripts(rows)
        for name in changed:
            print(f"wrote {name}")
        print(f"{len(changed)} of {len(rows)} scripts rewritten")
    except MatrixError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
