r"""Time ONE forward+backward of the UNet under one set of backend knobs.

Deliberately one variant per process so the caller can wrap each run in
``timeout``: at some shapes a single conv backward takes minutes, which makes
an in-process sweep unable to report the variants it already measured.

Usage (see the header of the driver loop in the docs for the full sweep):
    python scripts/probe_bwd_one.py --filters 160 --patch 192 --batch 2 \
        --act silu --benchmark 1 --channels-last
"""

from __future__ import annotations

import argparse
import time

import torch

from spectro_nn.config.experiment import ModelConfig
from spectro_nn.core.networks.factory import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filters", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--patch", type=int, required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--act", choices=("relu", "leaky_relu", "silu"), default="silu")
    parser.add_argument("--benchmark", type=int, choices=(0, 1), default=0)
    parser.add_argument("--channels-last", dest="channels_last", action="store_true")
    parser.add_argument("--in-channels", dest="in_channels", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Time one UNet forward and backward pass on the GPU."""
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")

    torch.backends.cudnn.benchmark = bool(args.benchmark)

    spec = ModelConfig(in_channels=args.in_channels)
    spec.unet.num_filters = args.filters
    spec.unet.num_blocks = args.blocks
    spec.unet.activation = args.act

    device = torch.device("cuda")
    model = build_model(spec, patch_size=args.patch).to(device)
    inputs = torch.rand(
        (args.batch, args.in_channels, args.patch, args.patch, args.patch),
        device=device,
    )
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last_3d)
        inputs = inputs.to(memory_format=torch.channels_last_3d)

    layout = "channels_last_3d" if args.channels_last else "contiguous"
    print(
        f"act={args.act:<10} benchmark={args.benchmark} layout={layout:<16} ... ",
        end="",
        flush=True,
    )

    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.no_amp):
        out = model(inputs)
        scalar = out.float().mean()
    scalar.backward()
    torch.cuda.synchronize()

    print(f"{time.perf_counter() - start:8.2f} s", flush=True)


if __name__ == "__main__":
    main()
