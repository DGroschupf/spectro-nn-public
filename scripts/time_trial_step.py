"""Time one training step of a saved trial config, stage by stage.

Rebuilds the exact model / loss / tensor shapes a trial trained at, from the
``config.json`` its run wrote, and times the forward, the backward and the
composite loss separately. Answers "which part of the step is slow" without
touching the running job.

Usage:
    python scripts/time_trial_step.py <trial_dir> [<trial_dir> ...]

where each trial_dir holds checkpoints/config.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.networks.factory import build_model

REPEATS = 3


def _time(label: str, fn: Callable[[], None], warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / REPEATS * 1e3
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"    {label:<28} {ms:9.1f} ms   peak={peak:6.1f} GB", flush=True)
    torch.cuda.reset_peak_memory_stats()
    return ms


def run(trial_dir: Path) -> None:
    """Time one training step of the trial stored in *trial_dir*."""
    raw = json.loads((trial_dir / "checkpoints" / "config.json").read_text())
    config = ExperimentConfig.model_validate(raw)

    patch = config.training.patch_size
    batch = config.training.batch_size
    device = torch.device("cuda")
    amp_dtype = (
        torch.bfloat16 if config.training.amp_dtype == "bfloat16" else torch.float16
    )
    use_amp = config.training.use_amp

    print(
        f"\n{trial_dir.name}: {config.model.name} "
        f"filters={config.model.unet.num_filters} "
        f"blocks={config.model.unet.num_blocks} "
        f"act={config.model.unet.activation} patch={patch} batch={batch} "
        f"amp={use_amp}/{config.training.amp_dtype}",
        flush=True,
    )

    model = build_model(config.model, patch_size=patch).to(device)
    loss_fn = CompositeLoss(config.losses).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    shape = (batch, 1, patch, patch, patch)
    in_channels = config.model.in_channels
    inputs = torch.rand((batch, in_channels, patch, patch, patch), device=device)
    target = torch.rand(shape, device=device)
    # Plausible label content: a sphere-ish blob, so the boundary/dice terms
    # take their real branches instead of the empty-mask early return.
    seg = torch.zeros(shape, device=device)
    seg[
        :, :, patch // 4 : patch // 2, patch // 4 : patch // 2, patch // 4 : patch // 2
    ] = 1
    body_mask = torch.ones(shape, device=device)
    lesion_map = torch.zeros(shape, device=device)
    lesion_map[
        :, :, patch // 4 : patch // 2, patch // 4 : patch // 2, patch // 4 : patch // 2
    ] = 1
    lesion_map[
        :,
        :,
        patch // 2 : patch // 2 + 8,
        patch // 2 : patch // 2 + 8,
        patch // 2 : patch // 2 + 8,
    ] = 3

    def forward_only() -> None:
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            model(inputs)

    def fwd_bwd_no_loss() -> None:
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(inputs)
            cheap = out.float().mean()
        cheap.backward()

    def loss_only() -> None:
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss_fn(target, target, seg, body_mask, lesion_map=lesion_map)

    def full_step() -> None:
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(inputs)
            loss, _breakdown = loss_fn(
                out, target, seg, body_mask, lesion_map=lesion_map
            )
        loss.backward()
        optimizer.step()

    _time("forward only", forward_only)
    _time("forward+backward, no loss", fwd_bwd_no_loss)
    _time("loss only (no autograd)", loss_only)
    total = _time("FULL STEP", full_step)

    # Epoch length is equalised across patch sizes: a smaller patch visits
    # each of the 124 train patients several times (cropping.crops_per_patient).
    steps = 124 * config.cropping.crops_per_patient // batch
    print(
        f"    -> {steps} steps/epoch = {total * steps / 1e3 / 60:.1f} min/epoch",
        flush=True,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    for arg in sys.argv[1:]:
        run(Path(arg))
