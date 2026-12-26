"""Dependency-free Mamba-style 3D network for volumetric regression tasks."""

import torch
from torch import nn
from torch.nn import functional


class MambaMixerBlock3D(nn.Module):
    """Bidirectional state-space style mixer over flattened 3D tokens."""

    def __init__(
        self,
        dim: int,
        state_dim: int,
        expansion_factor: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        if state_dim % num_heads != 0:
            msg = (
                "MambaMixerBlock3D requires state_dim to be divisible by num_heads. "
                f"Got state_dim={state_dim}, num_heads={num_heads}."
            )
            raise ValueError(msg)

        hidden_dim = dim * expansion_factor
        self.norm = nn.GroupNorm(1, dim)
        self.input_projection = nn.Linear(dim, hidden_dim * 2)
        self.state_projection = nn.Linear(hidden_dim, state_dim)
        self.forward_mixer = nn.Conv1d(
            state_dim,
            state_dim,
            kernel_size=3,
            padding=1,
            groups=num_heads,
            bias=False,
        )
        self.backward_mixer = nn.Conv1d(
            state_dim,
            state_dim,
            kernel_size=3,
            padding=1,
            groups=num_heads,
            bias=False,
        )
        self.hidden_projection = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
        )
        self.output_projection = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix all voxels as one sequence, in both directions; shape preserved."""
        batch_size, channels, depth, height, width = x.shape
        residual = x

        normalized = self.norm(x)
        tokens = normalized.flatten(2).transpose(1, 2)
        signal, gate = self.input_projection(tokens).chunk(2, dim=-1)
        state = self.state_projection(signal).transpose(1, 2)

        forward_state = self.forward_mixer(state)
        backward_state = self.backward_mixer(state.flip(-1)).flip(-1)
        mixed_state = (forward_state + backward_state).transpose(1, 2)
        mixed_state = self.hidden_projection(mixed_state)
        mixed_state = functional.silu(gate) * mixed_state
        mixed_state = self.output_projection(mixed_state)

        mixed = mixed_state.transpose(1, 2).reshape(
            batch_size, channels, depth, height, width
        )
        return residual + mixed


class Mamba3D(nn.Module):
    """Compact Mamba-style 3D model with residual reconstruction head."""

    def __init__(
        self,
        img_size: tuple[int, int, int] = (64, 64, 64),
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 64,
        num_blocks: int = 4,
        num_heads: int = 8,
        expansion_factor: int = 4,
        state_dim: int = 16,
    ) -> None:
        super().__init__()
        self.input_resolution = img_size
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.stem = nn.Conv3d(in_channels, base_features, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                MambaMixerBlock3D(
                    dim=base_features,
                    state_dim=state_dim,
                    expansion_factor=expansion_factor,
                    num_heads=num_heads,
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.GroupNorm(1, base_features),
            nn.SiLU(),
            nn.Conv3d(base_features, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_channels, D, H, W)`` to ``(B, out_channels, D, H, W)``.

        Any spatial size works: no layer is tied to a resolution (unlike the
        Swin models' window tables), so full volumes run without tiling. The
        input is added back when ``in_channels == out_channels``.
        """
        residual = x
        features = self.stem(x)
        for block in self.blocks:
            features = block(features)

        output = self.head(features)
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
