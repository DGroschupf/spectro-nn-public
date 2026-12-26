"""Network contracts and model factory entrypoints."""

from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.networks.mamba.mamba3d import Mamba3D
from spectro_nn.core.networks.restormer.restormer3d import Restormer3D
from spectro_nn.core.networks.swin_fir.swinfir import SwinFIR3D
from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D
from spectro_nn.core.networks.swin_unetr.swinunetr import SwinUNETR3D
from spectro_nn.core.networks.u_net.unet3d import UNet3D

__all__ = [
    "Mamba3D",
    "Restormer3D",
    "SwinFIR3D",
    "SwinIR3D",
    "SwinUNETR3D",
    "UNet3D",
    "build_model",
]
