r"""Bisect a slow UNet backward pass across cuDNN / activation variants.

``time_trial_step.py`` narrows a slow training step to the backward pass; this
says WHICH knob owns it. Times one forward+backward of the real model at a
given architecture corner under each variant, candidate fixes first, printing
each result as it lands so a pathological variant can be interrupted without
losing the earlier numbers.

Takes the corner on the command line rather than reading a trial's
``config.json``: a search deletes each trial's artifacts the moment it ends
(``_cleanup_trial_artifacts``), so the config of the trial worth probing is
usually already gone by the time you want to probe it.

Usage:
    python scripts/probe_backward_variants.py --filters 160 --patch 192 \
        --batch 2 --act silu
"""

from __future__ import annotations

import argparse
import time

import torch

from spectro_nn.config.experiment import ModelConfig
from spectro_nn.core.networks.factory import build_model


def _one_fwd_bwd(
    args: argparse.Namespace,
    activation: str,
    benchmark: bool,
) -> None:
    """Time a single forward+backward under one (activation, benchmark) pair."""
    torch.backends.cudnn.benchmark = benchmark

    spec = ModelConfig(in_channels=args.in_channels)
    spec.unet.num_filters = args.filters
    spec.unet.num_blocks = args.blocks
    spec.unet.activation = activation

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    model = build_model(spec, patch_size=args.patch).to(device)
    inputs = torch.rand(
        (args.batch, args.in_channels, args.patch, args.patch, args.patch),
        device=device,
    )

    label = f"act={activation:<10} cudnn.benchmark={benchmark!s:<5}"
    print(f"  {label} ... ", end="", flush=True)

    start = time.perf_counter()
    with torch.autocast("cuda", dtype=amp_dtype, enabled=not args.no_amp):
        out = model(inputs)
        scalar = out.float().mean()
    scalar.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(f"{elapsed:8.2f} s", flush=True)

    torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filters", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--patch", type=int, required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--act", choices=("relu", "leaky_relu", "silu"), default="silu")
    parser.add_argument("--in-channels", dest="in_channels", type=int, default=2)
    parser.add_argument("--amp-dtype", dest="amp_dtype", default="bfloat16")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    parsed = _parse_args()

    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    print(
        f"filters={parsed.filters} blocks={parsed.blocks} patch={parsed.patch} "
        f"batch={parsed.batch} act={parsed.act}",
        flush=True,
    )
    print("(the benchmark=True rows include cuDNN autotune)", flush=True)

    # Ordered so the two candidate FIXES report before the known-slow baseline;
    # the baseline can be interrupted once it has made its point.
    _one_fwd_bwd(parsed, parsed.act, benchmark=True)
    _one_fwd_bwd(parsed, "relu", benchmark=False)
    _one_fwd_bwd(parsed, "relu", benchmark=True)
    print("  --- baseline (the slow one; Ctrl-C once it is clearly slow) ---")
    _one_fwd_bwd(parsed, parsed.act, benchmark=False)
