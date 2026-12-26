"""Building blocks of the 3D U-Net.

Reusable convolutional blocks for building encoder-decoder architectures.

Blocks:
    - DoubleConv: Two consecutive 3D convolutions with normalization and ReLU
    - DownConv: Downsampling (MaxPool) followed by DoubleConv
    - UpConv: Upsampling (ConvTranspose) with skip connection and DoubleConv
"""

import torch
import torch.nn.functional as func
from torch import nn


def _build_norm_layer(channels: int, use_batchnorm: bool) -> nn.Module:
    """Create the normalization layer used across U-Net blocks."""
    if use_batchnorm:
        return nn.BatchNorm3d(channels)
    return nn.InstanceNorm3d(channels, affine=True)


def _build_activation(activation: str) -> nn.Module:
    """Create the activation used after every conv/norm pair.

    Only functions with an ``inplace=True`` variant are offered. Activation
    tensors dominate a 3D UNet's footprint, and an out-of-place activation
    (GELU has no inplace form) would raise peak memory relative to the others
    — enough to move the OOM frontier that the search space is built around,
    which would make one sampled activation infeasible at a width the rest
    handle fine. Keeping every choice inplace keeps the frontier a property of
    filters/blocks/patch/batch alone.

    Args:
        activation: One of ``relu``, ``leaky_relu``, ``silu``.

    Returns:
        The corresponding activation module.
    """
    match activation:
        case "relu":
            return nn.ReLU(inplace=True)
        case "leaky_relu":
            return nn.LeakyReLU(negative_slope=0.01, inplace=True)
        case "silu":
            return nn.SiLU(inplace=True)
        case _:
            msg = (
                f"Unknown activation {activation!r}; "
                "expected one of 'relu', 'leaky_relu', 'silu'."
            )
            raise ValueError(msg)


class DoubleConv(nn.Module):
    """Double 3D Convolution Block.

    Applies two consecutive sequences of:
        Conv3D -> InstanceNorm3D -> ReLU

    This is the fundamental building block of U-Net, providing
    feature extraction while preserving spatial dimensions.

    Architecture:
        Input -> Conv3D(in, out) -> InstanceNorm -> ReLU
              -> Conv3D(out, out) -> InstanceNorm -> ReLU -> Output

    Attributes:
        double_conv: Sequential module containing the convolution layers.

    Example:
        >>> block = DoubleConv(in_channels=1, out_channels=64)
        >>> x = torch.randn(1, 1, 32, 32, 32)
        >>> out = block(x)
        >>> print(out.shape)  # (1, 64, 32, 32, 32)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = False,
        activation: str = "relu",
    ) -> None:
        """Initialize the DoubleConv block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            use_batchnorm: Use BatchNorm3d instead of InstanceNorm3d.
            activation: Activation name, see :func:`_build_activation`.
        """
        super().__init__()

        self.double_conv = nn.Sequential(
            # First convolution: in_channels -> out_channels
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding="same",
            ),
            _build_norm_layer(out_channels, use_batchnorm),
            _build_activation(activation),
            # Second convolution: out_channels -> out_channels
            nn.Conv3d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding="same",
            ),
            _build_norm_layer(out_channels, use_batchnorm),
            _build_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the double convolution.

        Args:
            x: Input tensor of shape (B, C_in, D, H, W).

        Returns:
            Output tensor of shape (B, C_out, D, H, W).
        """
        return self.double_conv(x)


class DownConv(nn.Module):
    """Downsampling Convolution Block.

    Reduces spatial dimensions by factor of 2 using MaxPool,
    then applies DoubleConv for feature extraction.

    Architecture:
        Input -> MaxPool3D(2x2x2) -> DoubleConv -> Output

    This block is used in the encoder path of U-Net.

    Example:
        >>> down = DownConv(in_channels=64, out_channels=128)
        >>> x = torch.randn(1, 64, 32, 32, 32)
        >>> out = down(x)
        >>> print(out.shape)  # (1, 128, 16, 16, 16)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = False,
        activation: str = "relu",
    ) -> None:
        """Initialize the DownConv block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            use_batchnorm: Use BatchNorm3d instead of InstanceNorm3d.
            activation: Activation name, see :func:`_build_activation`.
        """
        super().__init__()

        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            DoubleConv(
                in_channels=in_channels,
                out_channels=out_channels,
                use_batchnorm=use_batchnorm,
                activation=activation,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: downsample then convolve.

        Args:
            x: Input tensor of shape (B, C_in, D, H, W).

        Returns:
            Output tensor of shape (B, C_out, D//2, H//2, W//2).
        """
        return self.maxpool_conv(x)


def _pad_or_crop_to(
    tensor: torch.Tensor, size: "torch.Size | tuple[int, ...]"
) -> torch.Tensor:
    """Match ``tensor``'s trailing 3 dims to ``size`` without resampling.

    Pads at the END of each axis (replicate, so the boundary is not invented)
    and crops from the end, because pooling drops trailing rows. Both are
    voxel-aligned: cell i stays cell i, unlike an interpolate, which rescales
    the whole grid.
    """
    diffs = [
        int(target) - int(have)
        for have, target in zip(tensor.shape[2:], size, strict=True)
    ]
    if any(d > 0 for d in diffs):
        # F.pad takes the LAST axis first: (W_lo, W_hi, H_lo, H_hi, D_lo, D_hi).
        padding: list[int] = []
        for diff in reversed(diffs):
            padding.extend((0, max(diff, 0)))
        tensor = func.pad(tensor, padding, mode="replicate")
    for axis, diff in enumerate(diffs):
        if diff < 0:
            tensor = tensor.narrow(2 + axis, 0, int(size[axis]))
    return tensor


class UpConv(nn.Module):
    """Upsampling Convolution Block with Skip Connection.

    Increases spatial dimensions by factor of 2 using transposed convolution,
    concatenates with skip connection from encoder, then applies DoubleConv.

    Architecture:
        x1 (from below) -> ConvTranspose3D(2x2x2) -> Concat(x2 skip) -> DoubleConv

    This block is used in the decoder path of U-Net.

    Example:
        >>> up = UpConv(in_channels=256, out_channels=128)
        >>> x1 = torch.randn(1, 256, 8, 8, 8)    # From deeper layer
        >>> x2 = torch.randn(1, 128, 16, 16, 16)  # Skip connection
        >>> out = up(x1, x2)
        >>> print(out.shape)  # (1, 128, 16, 16, 16)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = False,
        activation: str = "relu",
    ) -> None:
        """Initialize the UpConv block.

        Args:
            in_channels: Number of channels in deeper layer (x1).
            out_channels: Number of output channels (also channels in skip).
            use_batchnorm: Use BatchNorm3d instead of InstanceNorm3d.
            activation: Activation name, see :func:`_build_activation`.
        """
        super().__init__()

        # Upsample: in_channels -> out_channels, 2x spatial
        self.up = nn.ConvTranspose3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )

        # After concat: out_channels + out_channels = in_channels
        # So DoubleConv: in_channels -> out_channels
        self.conv = DoubleConv(
            in_channels=in_channels,
            out_channels=out_channels,
            use_batchnorm=use_batchnorm,
            activation=activation,
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Forward pass: upsample, concat skip, convolve.

        Args:
            x1: Tensor from deeper layer (B, C_in, D, H, W).
            x2: Skip connection tensor (B, C_out, D*2, H*2, W*2).

        Returns:
            Output tensor of shape (B, C_out, D*2, H*2, W*2).
        """
        # Upsample x1 close to x2 spatial dimensions
        x1 = self.up(x1)

        # Align decoder features to the skip's size. MaxPool3d discards a
        # trailing row on an odd extent, so decoder cell i corresponds to skip
        # cell i and the missing rows are at the END — replicate-padding them
        # keeps that correspondence exact.
        #
        # This used to trilinear-STRETCH the whole feature map instead, which
        # rescales every cell: on a 51-voxel axis, decoder cell 12 of 24 landed
        # at skip 12.519 and cell 23 at skip 23.943, so the decoder fused
        # features against displaced skips. The output shape was preserved
        # either way, which is why it was silent. It never fires during
        # training (the flagship UNet is depth 5 on 192-cubed crops, every
        # level exact) but always fires on full-volume inference, whose
        # in-plane matrix of 204 pools to 102 -> 51 -> 25 -> 12 — so validation
        # and infer ran a decoder path training never exercised.
        if x1.shape[2:] != x2.shape[2:]:
            x1 = _pad_or_crop_to(x1, x2.shape[2:])

        # Concatenate along channel dimension
        x = torch.cat([x2, x1], dim=1)

        # Apply double convolution
        return self.conv(x)
