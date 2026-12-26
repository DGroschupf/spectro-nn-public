"""3D SwinFIR: SwinIR with spatial-frequency blocks.

Adapted from: https://github.com/Zdafeng/SwinFIR
(Zhang et al., "SwinFIR: Revisiting the SwinIR with Fast Fourier Convolution
and Improved Training for Image Super-Resolution", arXiv:2208.11247).
Modified for 3D medical imaging.

License: CC BY-NC-SA 4.0, like the original, not the MIT License of the rest of
this repository. See THIRD_PARTY_NOTICES.md.

SwinFIR is SwinIR with one block swapped: the conv closing every residual Swin
Transformer block (RSTB) becomes a spatial-frequency block (SFB), a residual
conv branch beside a fast Fourier convolution branch. The Fourier branch mixes
channels on the FFT of the features, so one layer sees the whole patch instead
of a single attention window. Everything else — the transformer blocks and the
plain conv after the body included — is SwinIR3D's, as upstream.

The volumetric configuration follows Grigas & Maskeliūnas, "Metabolically
Faithful 3D PET Restoration via Volumetric Swin Transformers" (Neuroinformatics
24:39, 2026): no upsampler, a global residual from the input to the output
(``SwinIR3D(global_residual=True)``), and a small 4x4x4 window — the Fourier
branch supplies the global context, so attention can stay local and cheap.
Their Table 5 network (embed 64, 3 RSTBs x 4 blocks, 4 heads, window 4, MLP
ratio 4) is 1.44 M parameters; ``SwinFIRConfig``'s defaults build exactly that.
"""

import torch
from torch import nn

from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D

_SPATIAL_DIMS = (-3, -2, -1)


class FourierUnit3D(nn.Module):
    """Pointwise conv + LeakyReLU applied to the FFT of the features.

    Real and imaginary parts are stacked as channels, mixed, and transformed
    back, so every output voxel depends on every input voxel.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(dim * 2, dim * 2, 1, 1, 0)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix channels in the frequency domain; ``(B, C, D, H, W)`` in and out."""
        # torch.fft has no half-precision kernels, and FSDP MixedPrecision hands
        # this block bf16/fp16 activations outside autocast. Transform in
        # float32; only the conv runs at the working dtype.
        freq = torch.fft.rfftn(x.float(), dim=_SPATIAL_DIMS, norm="ortho")
        feat = torch.cat((freq.real, freq.imag), dim=1).to(x.dtype)
        feat = self.act(self.conv(feat))
        real, imag = feat.float().chunk(2, dim=1)
        out = torch.fft.irfftn(
            torch.complex(real, imag),
            s=x.shape[-3:],
            dim=_SPATIAL_DIMS,
            norm="ortho",
        )
        return out.to(x.dtype)


class SpectralTransform3D(nn.Module):
    """Frequency branch of the SFB: squeeze, Fourier unit with a skip, expand."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = dim // 2
        self.squeeze = nn.Sequential(
            nn.Conv3d(dim, hidden, 1, 1, 0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.fourier = FourierUnit3D(hidden)
        self.expand = nn.Conv3d(hidden, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frequency branch; ``(B, C, D, H, W)`` in and out."""
        x = self.squeeze(x)
        return self.expand(x + self.fourier(x))


class ResidualBlock3D(nn.Module):
    """Spatial branch of the SFB: conv-LeakyReLU-conv with a skip."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv3d(dim, dim, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x + conv(act(conv(x)))``."""
        return x + self.body(x)


class SpatialFrequencyBlock3D(nn.Module):
    """SFB: local conv branch and global Fourier branch, fused by a 1x1x1 conv."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.spatial = ResidualBlock3D(dim)
        self.frequency = SpectralTransform3D(dim)
        self.fusion = nn.Conv3d(dim * 2, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse the spatial and the frequency branch; ``(B, C, D, H, W)`` in and out."""
        return self.fusion(torch.cat((self.spatial(x), self.frequency(x)), dim=1))


class SwinFIR3D(SwinIR3D):
    """SwinFIR 3D: SwinIR with a spatial-frequency block closing every RSTB."""

    def _rstb_conv(self, dim: int) -> nn.Module:
        return SpatialFrequencyBlock3D(dim)
