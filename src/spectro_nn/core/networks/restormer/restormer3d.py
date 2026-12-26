"""Restormer-style 3D network for volumetric regression tasks."""

import torch
from torch import nn
from torch.nn import functional


class MDTA3D(nn.Module):
    """Multi-DConv head transposed attention adapted to 3D volumes."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            msg = f"MDTA3D requires dim={dim} to be divisible by num_heads={num_heads}."
            raise ValueError(msg)

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv3d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv3d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            padding=1,
            groups=dim * 3,
            bias=False,
        )
        self.project_out = nn.Conv3d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend across channels (not voxels); ``(B, C, D, H, W)`` in and out.

        The attention map is ``C/heads x C/heads`` per head, so its cost grows
        linearly with the number of voxels.
        """
        batch_size, channels, depth, height, width = x.shape
        tokens = depth * height * width
        head_dim = channels // self.num_heads

        qkv = self.qkv_dw(self.qkv(x))
        query, key, value = qkv.chunk(3, dim=1)

        query = query.view(batch_size, self.num_heads, head_dim, tokens)
        key = key.view(batch_size, self.num_heads, head_dim, tokens)
        value = value.view(batch_size, self.num_heads, head_dim, tokens)

        query = functional.normalize(query, dim=-1)
        key = functional.normalize(key, dim=-1)
        attention = (query @ key.transpose(-2, -1)) * self.temperature.unsqueeze(0)
        attention = attention.softmax(dim=-1)

        output = attention @ value
        output = output.view(batch_size, channels, depth, height, width)
        return self.project_out(output)


class GatedFeedForward3D(nn.Module):
    """3D gated depthwise feed-forward network used by Restormer blocks."""

    def __init__(self, dim: int, expansion_factor: int) -> None:
        super().__init__()
        hidden_dim = dim * expansion_factor
        self.project_in = nn.Conv3d(dim, hidden_dim * 2, kernel_size=1, bias=False)
        self.depthwise = nn.Conv3d(
            hidden_dim * 2,
            hidden_dim * 2,
            kernel_size=3,
            padding=1,
            groups=hidden_dim * 2,
            bias=False,
        )
        self.project_out = nn.Conv3d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``project_out(gelu(signal) * gate)``; shape preserved."""
        hidden = self.depthwise(self.project_in(x))
        signal, gate = hidden.chunk(2, dim=1)
        return self.project_out(functional.gelu(signal) * gate)


class RestormerBlock3D(nn.Module):
    """Residual Restormer block for volumetric regression."""

    def __init__(self, dim: int, num_heads: int, expansion_factor: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attention = MDTA3D(dim=dim, num_heads=num_heads)
        self.norm2 = nn.GroupNorm(1, dim)
        self.feed_forward = GatedFeedForward3D(
            dim=dim,
            expansion_factor=expansion_factor,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-norm attention and feed-forward, each with a residual."""
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class Restormer3D(nn.Module):
    """Compact 3D Restormer-style encoder-decoder for dense reconstruction."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 64,
        num_blocks: int = 4,
        num_heads: int = 8,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()
        if base_features % num_heads != 0:
            msg = (
                "Restormer3D requires base_features to be divisible by num_heads. "
                f"Got base_features={base_features}, num_heads={num_heads}."
            )
            raise ValueError(msg)

        latent_features = base_features * 2
        if latent_features % num_heads != 0:
            msg = (
                "Restormer3D latent channel count must be divisible by num_heads. "
                f"Got latent_features={latent_features}, num_heads={num_heads}."
            )
            raise ValueError(msg)

        self.out_channels = out_channels
        self.in_channels = in_channels

        self.stem = nn.Conv3d(in_channels, base_features, kernel_size=3, padding=1)
        self.encoder = nn.Sequential(
            *[
                RestormerBlock3D(
                    dim=base_features,
                    num_heads=num_heads,
                    expansion_factor=expansion_factor,
                )
                for _ in range(num_blocks)
            ]
        )
        self.downsample = nn.Conv3d(
            base_features,
            latent_features,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.latent = nn.Sequential(
            *[
                RestormerBlock3D(
                    dim=latent_features,
                    num_heads=num_heads,
                    expansion_factor=expansion_factor,
                )
                for _ in range(max(1, num_blocks // 2))
            ]
        )
        self.upsample = nn.ConvTranspose3d(
            latent_features,
            base_features,
            kernel_size=2,
            stride=2,
        )
        self.decoder = nn.Sequential(
            *[
                RestormerBlock3D(
                    dim=base_features,
                    num_heads=num_heads,
                    expansion_factor=expansion_factor,
                )
                for _ in range(num_blocks)
            ]
        )
        self.output = nn.Conv3d(base_features, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, D, H, W)`` to ``(B, out_channels, D, H, W)``.

        The input is added back when ``in_channels == out_channels``.
        """
        residual = x
        encoded = self.encoder(self.stem(x))
        latent = self.latent(self.downsample(encoded))
        decoded = self.upsample(latent)
        if decoded.shape[2:] != encoded.shape[2:]:
            decoded = functional.interpolate(
                decoded,
                size=encoded.shape[2:],
                mode="trilinear",
                align_corners=False,
            )

        output = self.decoder(decoded + encoded)
        output = self.output(output)
        if self.in_channels == self.out_channels:
            output = output + residual
        return output

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
