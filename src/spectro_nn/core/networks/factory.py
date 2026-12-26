"""Build the configured network from a ``ModelSpec`` (``build_model``)."""

from torch import nn

from spectro_nn.core.networks.mamba.mamba3d import Mamba3D
from spectro_nn.core.networks.model_spec import ModelSpec
from spectro_nn.core.networks.restormer.restormer3d import Restormer3D
from spectro_nn.core.networks.swin_fir.swinfir import SwinFIR3D
from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D
from spectro_nn.core.networks.swin_unetr.swinunetr import SwinUNETR3D
from spectro_nn.core.networks.u_net.unet3d import UNet3D

_SUPPORTED_MODELS = {
    "unet",
    "swinir",
    "swinfir",
    "restormer",
    "mamba",
    "swinunetr",
}


def _normalise_model_name(raw_name: object) -> str:
    """Return the configured model name as a plain lowercase string.

    Accepts a ``StrEnum`` member (``ModelName``) or a bare string, without
    importing the enum: ``core`` must not depend on ``config``.
    """
    return str(getattr(raw_name, "value", raw_name)).lower()


def _cube(edge: int) -> tuple[int, int, int]:
    """An isotropic 3D size from one edge length."""
    return (edge, edge, edge)


def build_model(config: ModelSpec, patch_size: int) -> nn.Module:
    """Build the configured neural network for a cubic 3D training patch."""
    model_name = _normalise_model_name(config.name)
    if model_name not in _SUPPORTED_MODELS:
        msg = (
            f"Unsupported model '{config.name}'. "
            f"Choose one of: {sorted(_SUPPORTED_MODELS)}"
        )
        raise ValueError(msg)

    img_size = _cube(patch_size)

    match model_name:
        case "unet":
            return UNet3D(
                n_channels=config.in_channels,
                n_classes=config.out_channels,
                base_features=config.unet.num_filters,
                depth=config.unet.num_blocks,
                use_batchnorm=config.unet.use_batchnorm,
                activation=config.unet.activation,
            )
        case "swinir":
            return SwinIR3D(
                img_size=img_size,
                in_chans=config.in_channels,
                out_chans=config.out_channels,
                embed_dim=config.swinir.num_filters,
                depths=[config.swinir.num_blocks] * config.swinir.num_layers,
                num_heads=[config.swinir.num_heads] * config.swinir.num_layers,
                window_size=_cube(config.swinir.window_size),
            )
        case "swinfir":
            return SwinFIR3D(
                img_size=img_size,
                in_chans=config.in_channels,
                out_chans=config.out_channels,
                embed_dim=config.swinfir.num_filters,
                depths=[config.swinfir.num_blocks] * config.swinfir.num_layers,
                num_heads=[config.swinfir.num_heads] * config.swinfir.num_layers,
                window_size=_cube(config.swinfir.window_size),
                global_residual=config.swinfir.global_residual,
            )
        case "restormer":
            return Restormer3D(
                in_channels=config.in_channels,
                out_channels=config.out_channels,
                base_features=config.restormer.num_filters,
                num_blocks=config.restormer.num_blocks,
                num_heads=config.restormer.num_heads,
                expansion_factor=config.restormer.expansion_factor,
            )
        case "mamba":
            return Mamba3D(
                img_size=img_size,
                in_channels=config.in_channels,
                out_channels=config.out_channels,
                base_features=config.mamba.num_filters,
                num_blocks=config.mamba.num_blocks,
                num_heads=config.mamba.num_heads,
                expansion_factor=config.mamba.expansion_factor,
                state_dim=config.mamba.state_dim,
            )
        case "swinunetr":
            return SwinUNETR3D(
                img_size=img_size,
                in_channels=config.in_channels,
                out_channels=config.out_channels,
                feature_size=config.swinunetr.num_filters,
                # Not a knob: SwinUNETR's encoder has exactly four downsampling
                # stages, each paired with a decoder level, and rejects any
                # other length.
                depths=[config.swinunetr.num_blocks] * 4,
                num_heads=[config.swinunetr.num_heads] * 4,
                window_size=_cube(config.swinunetr.window_size),
            )

    msg = f"Model '{config.name}' is configured but not implemented."
    raise ValueError(msg)
