"""3D U-Net for volumetric regression.

Implementation of the U-Net architecture for 3D volumetric data.
Designed for medical image processing tasks like SPECT/PET reconstruction.

The U-Net consists of:
    - Encoder: Progressive downsampling with increasing feature channels
    - Bottleneck: Deepest layer with maximum feature channels
    - Decoder: Progressive upsampling with skip connections from encoder

Reference:
    Çiçek et al., "3D U-Net: Learning Dense Volumetric Segmentation
    from Sparse Annotation", MICCAI 2016.
"""

import itertools

import torch
from torch import nn

from spectro_nn.core.networks.u_net.blocks import DoubleConv, DownConv, UpConv


class UNet3D(nn.Module):
    """3D U-Net encoder-decoder with skip connections and an unbounded linear head.

    ``depth`` encoder levels double the channels (``base_features * 2**i``) while
    halving the spatial size, a bottleneck adds one more, and the decoder mirrors
    them with transposed convolutions and concatenated skips. Maps
    ``(B, n_channels, D, H, W)`` to ``(B, n_classes, D, H, W)`` for any spatial size
    (the decoder pads odd extents). Architecture details: docs/methods.md,
    section 6.

    Attributes:
        n_channels: Number of input channels.
        n_classes: Number of output channels.
    """

    def __init__(
        self,
        n_channels: int = 2,
        n_classes: int = 1,
        base_features: int = 64,
        depth: int = 4,
        use_batchnorm: bool = False,
        activation: str = "relu",
    ) -> None:
        """Initialize the 3D U-Net.

        Args:
            n_channels: Number of input channels (e.g., 2 for PET+CT).
            n_classes: Number of output channels (1 for regression).
            base_features: Number of features in first encoder level.
                          Doubles at each subsequent level.
            depth: Number of encoder levels (config calls this num_blocks).
            use_batchnorm: Use BatchNorm3d instead of InstanceNorm3d.
            activation: Activation after every conv/norm pair; one of
                       ``relu``, ``leaky_relu``, ``silu``.
        """
        super().__init__()

        if depth < 1:
            msg = "UNet3D depth must be at least 1."
            raise ValueError(msg)

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.depth = depth

        encoder_channels = [base_features * (2**index) for index in range(depth)]

        self.incoming = DoubleConv(
            n_channels,
            encoder_channels[0],
            use_batchnorm=use_batchnorm,
            activation=activation,
        )

        self.down_blocks = nn.ModuleList()
        for in_channels_block, out_channels_block in itertools.pairwise(
            encoder_channels
        ):
            self.down_blocks.append(
                DownConv(
                    in_channels_block,
                    out_channels_block,
                    use_batchnorm=use_batchnorm,
                    activation=activation,
                )
            )

        bottleneck_channels = encoder_channels[-1] * 2
        self.bottleneck = DownConv(
            encoder_channels[-1],
            bottleneck_channels,
            use_batchnorm=use_batchnorm,
            activation=activation,
        )

        self.up_blocks = nn.ModuleList()
        decoder_in_channels = bottleneck_channels
        for skip_channels in reversed(encoder_channels):
            self.up_blocks.append(
                UpConv(
                    decoder_in_channels,
                    skip_channels,
                    use_batchnorm=use_batchnorm,
                    activation=activation,
                )
            )
            decoder_in_channels = skip_channels

        # Output projection
        self.out = nn.Conv3d(
            in_channels=encoder_channels[0],
            out_channels=n_classes,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the U-Net.

        Args:
            x: Input tensor of shape (B, C_in, D, H, W).

        Returns:
            Output tensor of shape (B, C_out, D, H, W).
            Same spatial dimensions as input.
        """
        skip_connections = [self.incoming(x)]

        current = skip_connections[0]
        for down_block in self.down_blocks:
            current = down_block(current)
            skip_connections.append(current)

        current = self.bottleneck(skip_connections[-1])

        for up_block, skip in zip(
            self.up_blocks,
            reversed(skip_connections),
            strict=False,
        ):
            current = up_block(current, skip)

        # Output projection
        return self.out(current)  # (B, n_classes, D, H, W)

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
