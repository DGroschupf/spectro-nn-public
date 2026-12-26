"""3D SwinUNETR adapted for dense regression.

A UNet-style architecture with a hierarchical Swin Transformer encoder and
transposed-convolution decoder, adapted for **dense regression** tasks
(single-channel continuous output; no segmentation head, no softmax/sigmoid).

Architecture overview:
  Input  (B, C_in, D, H, W)
    │
    ├─ Patch embedding Conv3d  → (B, F, D, H, W)        [encoder level 0]
    │
    ├─ Swin stage 1 + Patch Merge  → (B, 2F, D/2, H/2, W/2)  [enc level 1]
    ├─ Swin stage 2 + Patch Merge  → (B, 4F, D/4, H/4, W/4)  [enc level 2]
    ├─ Swin stage 3 + Patch Merge  → (B, 8F, D/8, H/8, W/8)  [enc level 3]
    │
    ├─ Bottleneck Swin blocks       (B, 8F, D/8, H/8, W/8)
    │
    ├─ Up 1 + skip from enc3  → (B, 4F, D/4, H/4, W/4)
    ├─ Up 2 + skip from enc2  → (B, 2F, D/2, H/2, W/2)
    ├─ Up 3 + skip from enc1  → (B,  F, D,   H,   W  )
    ├─ Up 4 + skip from enc0  → (B,  F, D,   H,   W  )
    │
    └─ Output Conv3d 1×1×1   → (B, C_out, D, H, W)

Input/output sizes are identical (upscale=1). The model is
compatible with the existing PVCLoss and Trainer unchanged.

Reuses WindowAttention3D and SwinTransformerBlock3D from swinir.py.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional

# Reuse primitives already tested in our project
from spectro_nn.core.networks.swin_ir import SwinTransformerBlock3D


def _validate_swin_unetr_configuration(
    img_size: tuple[int, int, int],
    window_size: tuple[int, int, int],
    feature_size: int,
    num_heads: Sequence[int],
) -> None:
    """Fail fast on unsupported shape and attention configurations."""
    resolutions = [
        img_size,
        tuple(size // 2 for size in img_size),
        tuple(size // 4 for size in img_size),
        tuple(size // 8 for size in img_size),
    ]

    for resolution in resolutions:
        for axis_size, axis_window in zip(resolution, window_size, strict=False):
            if axis_size < axis_window or axis_size % axis_window != 0:
                msg = (
                    "SwinUNETR3D requires every encoder resolution to be divisible "
                    f"by the configured window size. Got img_size={img_size} and "
                    f"window_size={window_size}."
                )
                raise ValueError(msg)

    encoder_dims = [feature_size, feature_size * 2, feature_size * 4, feature_size * 8]
    if len(num_heads) != len(encoder_dims):
        msg = "SwinUNETR3D requires four num_heads values, one per encoder stage."
        raise ValueError(msg)
    if any(
        dim % heads != 0 for dim, heads in zip(encoder_dims, num_heads, strict=False)
    ):
        msg = (
            "SwinUNETR3D encoder dims must be divisible by the configured head counts."
        )
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Patch Merging (Downsampling ×2)
# ---------------------------------------------------------------------------


class PatchMerging3D(nn.Module):
    """Merge 2×2×2 spatial patches → 8× fewer tokens, 2× more channels.

    Input:  (B, L, C)   where L = D*H*W
    Output: (B, L/8, 2C)
    """

    def __init__(
        self,
        input_resolution: tuple[int, int, int],
        dim: int,
        norm_layer: type = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(8 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Halve each spatial axis: tokens ``(B, D*H*W, C)`` → ``(B, D*H*W/8, 2C)``.

        Odd axes are zero-padded first.
        """
        d, h, w = self.input_resolution
        b, le, c = x.shape
        assert le == d * h * w, f"PatchMerging: expected L={d * h * w}, got {le}"

        x = x.view(b, d, h, w, c)

        # Pad if odd
        pad_d = d % 2
        pad_h = h % 2
        pad_w = w % 2
        if pad_d or pad_h or pad_w:
            x = functional.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))

        # Collect 2×2×2 neighbourhoods
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 1::2, 0::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], dim=-1)  # b, d/2, h/2, w/2, 8c
        x = x.view(b, -1, 8 * c)  # b, d/2*h/2*w/2, 8c
        x = self.norm(x)
        return self.reduction(x)  # B, d/2*h/2*w/2, 2c


# ---------------------------------------------------------------------------
# Swin Encoder Stage
# ---------------------------------------------------------------------------


class SwinEncoderStage(nn.Module):
    """One encoder stage: N Swin Transformer blocks (with SW-MSA alternation)."""

    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int, int],
        depth: int,
        num_heads: int,
        window_size: tuple[int, int, int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock3D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=(0, 0, 0)
                    if (i % 2 == 0)
                    else (
                        window_size[0] // 2,
                        window_size[1] // 2,
                        window_size[2] // 2,
                    ),
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the stage's Swin blocks on tokens ``(B, D * H * W, C)``."""
        for blk in self.blocks:
            x = blk(x, self.input_resolution)
        return x


# ---------------------------------------------------------------------------
# Decoder block: upsample + skip + conv
# ---------------------------------------------------------------------------


class DecoderBlock(nn.Module):
    """Transpose-conv upsample × 2, concat skip, two Conv3d layers."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv3d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``x`` 2x, concatenate the encoder ``skip`` and convolve.

        ``x`` is resized to ``skip``'s spatial shape when merge padding made
        them differ.
        """
        x = self.up(x)
        # Handle rounding differences from patch-merging padding
        if x.shape != skip.shape:
            x = functional.interpolate(
                x, size=skip.shape[2:], mode="trilinear", align_corners=False
            )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Full SwinUNETR3D
# ---------------------------------------------------------------------------


class SwinUNETR3D(nn.Module):
    """SwinUNETR for 3D dense regression (PVC activity map recovery).

    Encoder: 4-level hierarchical Swin Transformer with patch merging.
    Decoder: 4 transposed-conv upsampling stages with skip connections.
    Output:  Conv3d → single channel, no activation → raw regression value.

    Args:
        img_size:       Spatial size of the input patch (D, H, W).
        in_channels:    Number of input channels (1 for SPECT).
        out_channels:   Number of output channels (1 for activity map).
        feature_size:   Base feature dimension F. Encoder dims: F, 2F, 4F, 8F.
        depths:         Number of Swin blocks per encoder stage (4 stages).
        num_heads:      Attention heads per encoder stage.
        window_size:    Swin window size (d, h, w).
        mlp_ratio:      MLP expansion ratio.
        drop_rate:      Dropout rate.
        attn_drop_rate: Attention dropout rate.
        drop_path_rate: Stochastic depth rate.
    """

    def __init__(
        self,
        img_size: tuple[int, int, int] = (64, 64, 64),
        in_channels: int = 1,
        out_channels: int = 1,
        feature_size: int = 48,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: tuple[int, int, int] = (4, 4, 4),
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()

        if len(depths) != 4:
            msg = "SwinUNETR3D expects exactly four encoder depth values."
            raise ValueError(msg)

        _validate_swin_unetr_configuration(
            img_size,
            window_size,
            feature_size,
            num_heads,
        )

        fs = feature_size
        d, h, w = img_size
        dims = [fs, 2 * fs, 4 * fs, 8 * fs]  # channel dims per stage
        self.input_resolution = img_size

        # Resolutions at each encoder level
        res0 = (d, h, w)
        res1 = (d // 2, h // 2, w // 2)
        res2 = (d // 4, h // 4, w // 4)
        res3 = (d // 8, h // 8, w // 8)

        # ── Patch embedding (stem) ──────────────────────────────────────────
        self.patch_embed = nn.Sequential(
            nn.Conv3d(in_channels, fs, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(fs, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

        # ── Encoder stages ──────────────────────────────────────────────────
        self.enc0 = SwinEncoderStage(
            dim=dims[0],
            input_resolution=res0,
            depth=depths[0],
            num_heads=num_heads[0],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            drop_path=drop_path_rate,
        )
        self.down0 = PatchMerging3D(res0, dims[0])  # → dims[1]

        self.enc1 = SwinEncoderStage(
            dim=dims[1],
            input_resolution=res1,
            depth=depths[1],
            num_heads=num_heads[1],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            drop_path=drop_path_rate,
        )
        self.down1 = PatchMerging3D(res1, dims[1])  # → dims[2]

        self.enc2 = SwinEncoderStage(
            dim=dims[2],
            input_resolution=res2,
            depth=depths[2],
            num_heads=num_heads[2],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            drop_path=drop_path_rate,
        )
        self.down2 = PatchMerging3D(res2, dims[2])  # → dims[3]

        self.enc3 = SwinEncoderStage(
            dim=dims[3],
            input_resolution=res3,
            depth=depths[3],
            num_heads=num_heads[3],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            drop_path=drop_path_rate,
        )

        # ── Bottleneck ──────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            nn.Conv3d(dims[3], dims[3], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(dims[3], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(dims[3], dims[3], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(dims[3], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

        # ── Decoder ─────────────────────────────────────────────────────────
        # dec3: 8F up → concat skip from enc2 (4F) → 4F
        self.dec3 = DecoderBlock(in_ch=dims[3], skip_ch=dims[2], out_ch=dims[2])
        # dec2: 4F up → concat skip from enc1 (2F) → 2F
        self.dec2 = DecoderBlock(in_ch=dims[2], skip_ch=dims[1], out_ch=dims[1])
        # dec1: 2F up → concat skip from enc0 (F) → F
        self.dec1 = DecoderBlock(in_ch=dims[1], skip_ch=dims[0], out_ch=dims[0])
        # Final fusion at full resolution without another upsampling step.
        self.final_refine = nn.Sequential(
            nn.Conv3d(dims[0] * 2, dims[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(dims[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(dims[0], dims[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(dims[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

        # ── Output head ─────────────────────────────────────────────────────
        self.output = nn.Conv3d(dims[0], out_channels, kernel_size=1)

        self._init_weights()

    # -----------------------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm3d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # -----------------------------------------------------------------------

    def _tokens_to_volume(
        self, x: torch.Tensor, resolution: tuple[int, int, int], channels: int
    ) -> torch.Tensor:
        """Reshape (B, L, C) back to (B, C, D, H, W)."""
        b = x.shape[0]
        d, h, w = resolution
        return x.transpose(1, 2).view(b, channels, d, h, w)

    def _volume_to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape (B, C, D, H, W) to (B, L, C)."""
        return x.flatten(2).transpose(1, 2)  # B, L, C

    # -----------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, D, H, W)`` to ``(B, out_channels, D, H, W)``.

        Raises:
            ValueError: If the spatial size differs from ``img_size``.
        """
        if x.shape[2:] != self.input_resolution:
            msg = (
                "SwinUNETR3D received an input shape that does not match the "
                "configured "
                f"img_size. Expected {self.input_resolution}, got {x.shape[2:]}."
            )
            raise ValueError(msg)

        # ── Stem / skip0 ───────────────────────────────────────────────────
        s0 = self.patch_embed(x)  # (b, F, d, h, w)

        # ── Encoder ─────────────────────────────────────────────────────────
        d, h, w = s0.shape[2], s0.shape[3], s0.shape[4]
        t = self._volume_to_tokens(s0)  # (B, d*h*w, F)
        t = self.enc0(t)  # Swin stage 0
        s1 = self._tokens_to_volume(t, (d, h, w), s0.shape[1])  # skip1 (B, F, d, h, w)

        t = self.down0(t)  # (B, d/2*h/2*w/2, 2F)
        d2, h2, w2 = d // 2, h // 2, w // 2
        t = self.enc1(t)  # Swin stage 1
        s2 = self._tokens_to_volume(t, (d2, h2, w2), s1.shape[1] * 2)  # (B, 2F, ...)

        t = self.down1(t)  # (B, d/4*h/4*w/4, 4F)
        d4, h4, w4 = d // 4, h // 4, w // 4
        t = self.enc2(t)  # Swin stage 2
        s3 = self._tokens_to_volume(t, (d4, h4, w4), s2.shape[1] * 2)  # (B, 4F, ...)

        t = self.down2(t)  # (B, d/8*h/8*w/8, 8F)
        d8, h8, w8 = d // 8, h // 8, w // 8
        t = self.enc3(t)  # Swin stage 3
        bottleneck_in = self._tokens_to_volume(
            t, (d8, h8, w8), s3.shape[1] * 2
        )  # (B, 8F, ...)

        # ── Bottleneck ──────────────────────────────────────────────────────
        b = self.bottleneck(bottleneck_in)  # (B, 8F, D/8, H/8, W/8)

        # ── Decoder ─────────────────────────────────────────────────────────
        d3 = self.dec3(b, s3)  # (B, 4F, D/4, H/4, W/4)
        d2 = self.dec2(d3, s2)  # (B, 2F, D/2, H/2, W/2)
        d1 = self.dec1(d2, s1)  # (B, F, D, H, W)
        d0 = self.final_refine(torch.cat([d1, s0], dim=1))  # (B, F, D, H, W)

        return self.output(d0)  # (B, out_channels, D, H, W)

    # -----------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Count total trainable parameters (matches SwinIR3D interface)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
