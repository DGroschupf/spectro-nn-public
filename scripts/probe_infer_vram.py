"""Peak GPU memory of ``spectro infer`` on one volume, per inference mode.

Runs the exact ``run_inference`` code path (model load, normalization,
full-volume forward or the run's configured sliding window) on one NPZ and
prints the CUDA peak — the number a smaller GPU must have to avoid the
sliding-window fallback.

Usage (inside the cluster container, see slurm/probe_infer_vram.sh)::

    python scripts/probe_infer_vram.py <run_dir> <case.npz> [<alt config.json> ...]

Each extra argument is a config file under ``<run_dir>/checkpoints`` (e.g.
``config_sliding.json``) that is probed as a further mode.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from spectro_nn.application.inference import run_inference


def probe(run_dir: Path, npz: Path, config: Path | None) -> None:
    """Run inference once on *npz* and print the CUDA peak as a VRAM_PROBE line.

    *config* picks an alternative config file (a further inference mode);
    ``None`` probes the run's own ``config.json``.
    """
    out = Path(tempfile.mkdtemp(prefix="vram_probe_"))
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run_inference(
            run_dir=run_dir,
            config_path=config,
            npz_input=npz,
            output=out,
            device="cuda",
        )
        alloc = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
    finally:
        shutil.rmtree(out, ignore_errors=True)
    with np.load(npz) as z:
        shape = z["recon_act_conc"].shape
    mode = config.name if config is not None else "config.json"
    print(
        f"VRAM_PROBE run={run_dir.name} config={mode} volume={shape} "
        f"peak_allocated_GiB={alloc:.1f} peak_reserved_GiB={reserved:.1f} "
        f"device={torch.cuda.get_device_name()}",
        flush=True,
    )


def main(argv: list[str]) -> None:
    """Probe the default config, then each extra config named in *argv*."""
    run_dir, npz = Path(argv[0]), Path(argv[1])
    probe(run_dir, npz, None)
    for name in argv[2:]:
        probe(run_dir, npz, run_dir / "checkpoints" / name)


if __name__ == "__main__":
    main(sys.argv[1:])
