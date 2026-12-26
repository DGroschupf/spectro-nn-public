import pytest
from torch import nn

from spectro_nn.config.experiment import (
    MambaConfig,
    ModelConfig,
    ModelName,
    RestormerConfig,
    SwinFIRConfig,
    SwinIRConfig,
    SwinUNETRConfig,
    UnetConfig,
)
from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.networks.mamba.mamba3d import Mamba3D
from spectro_nn.core.networks.restormer.restormer3d import Restormer3D
from spectro_nn.core.networks.swin_fir.swinfir import SwinFIR3D
from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D
from spectro_nn.core.networks.swin_unetr.swinunetr import SwinUNETR3D
from spectro_nn.core.networks.u_net.unet3d import UNet3D


@pytest.mark.parametrize(
    ("model_config", "expected_type"),
    [
        (
            ModelConfig(
                name=ModelName.UNET,
                unet=UnetConfig(num_filters=8, num_blocks=2),
            ),
            UNet3D,
        ),
        (
            ModelConfig(
                name=ModelName.SWINIR,
                swinir=SwinIRConfig(
                    num_filters=8, num_blocks=1, num_heads=2, window_size=2
                ),
            ),
            SwinIR3D,
        ),
        (
            ModelConfig(
                name=ModelName.SWINFIR,
                swinfir=SwinFIRConfig(
                    num_filters=8, num_blocks=1, num_heads=2, window_size=2
                ),
            ),
            SwinFIR3D,
        ),
        (
            ModelConfig(
                name=ModelName.RESTORMER,
                restormer=RestormerConfig(
                    num_filters=8, num_blocks=2, num_heads=2, expansion_factor=2
                ),
            ),
            Restormer3D,
        ),
        (
            ModelConfig(
                name=ModelName.MAMBA,
                mamba=MambaConfig(
                    num_filters=8,
                    num_blocks=2,
                    num_heads=2,
                    expansion_factor=2,
                    state_dim=8,
                ),
            ),
            Mamba3D,
        ),
        (
            ModelConfig(
                name=ModelName.SWINUNETR,
                swinunetr=SwinUNETRConfig(
                    num_filters=8, num_blocks=1, num_heads=2, window_size=2
                ),
            ),
            SwinUNETR3D,
        ),
    ],
)
def test_build_model_returns_expected_network(
    model_config: ModelConfig,
    expected_type: type[nn.Module],
) -> None:
    # Arrange
    patch_size = 16

    # Act
    model = build_model(model_config, patch_size=patch_size)

    # Assert
    assert isinstance(model, expected_type)


@pytest.mark.parametrize(
    "model_config",
    [
        ModelConfig(
            name=ModelName.SWINIR,
            swinir=SwinIRConfig(
                num_filters=8, num_layers=2, num_blocks=3, num_heads=2, window_size=2
            ),
        ),
        ModelConfig(
            name=ModelName.SWINFIR,
            swinfir=SwinFIRConfig(
                num_filters=8, num_layers=2, num_blocks=3, num_heads=2, window_size=2
            ),
        ),
    ],
)
def test_swin_restoration_models_take_their_rstb_count_from_config(
    model_config: ModelConfig,
) -> None:
    """``num_layers`` RSTBs of ``num_blocks`` transformer layers each."""
    # Act
    model = build_model(model_config, patch_size=8)

    # Assert
    assert isinstance(model, SwinIR3D)
    assert len(model.layers) == 2
    assert all(len(layer.residual_group) == 3 for layer in model.layers)


def test_num_layers_shorthand_reaches_both_swin_restoration_configs() -> None:
    # Act
    config = ModelConfig.model_validate({"name": "swinfir", "num_layers": 5})

    # Assert
    assert config.swinfir.num_layers == 5
    assert config.swinir.num_layers == 5


def test_swinir_default_depth_is_unchanged() -> None:
    """Four RSTBs: what every SwinIR checkpoint was trained with."""
    assert SwinIRConfig().num_layers == 4
