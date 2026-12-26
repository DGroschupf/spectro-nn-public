import pytest
import torch
from pydantic import ValidationError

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


def _build_test_model_config(model_name: ModelName) -> ModelConfig:
    if model_name is ModelName.UNET:
        return ModelConfig(
            name=model_name,
            in_channels=1,
            out_channels=2,
            unet=UnetConfig(num_filters=8, num_blocks=2, use_batchnorm=True),
        )
    if model_name is ModelName.SWINIR:
        return ModelConfig(
            name=model_name,
            in_channels=1,
            out_channels=2,
            swinir=SwinIRConfig(
                num_filters=8, num_blocks=1, num_heads=2, window_size=2
            ),
        )
    if model_name is ModelName.SWINFIR:
        # 3 -> 2, not 1 -> 2: the global residual (on by default) adds the
        # first ``out_channels`` input channels, so it needs in >= out.
        return ModelConfig(
            name=model_name,
            in_channels=3,
            out_channels=2,
            swinfir=SwinFIRConfig(
                num_filters=8, num_blocks=1, num_heads=2, window_size=2
            ),
        )
    if model_name is ModelName.RESTORMER:
        return ModelConfig(
            name=model_name,
            in_channels=1,
            out_channels=2,
            restormer=RestormerConfig(
                num_filters=8, num_blocks=2, num_heads=2, expansion_factor=2
            ),
        )
    if model_name is ModelName.MAMBA:
        return ModelConfig(
            name=model_name,
            in_channels=1,
            out_channels=2,
            mamba=MambaConfig(
                num_filters=8,
                num_blocks=2,
                num_heads=2,
                expansion_factor=2,
                state_dim=8,
            ),
        )
    return ModelConfig(
        name=model_name,
        in_channels=1,
        out_channels=2,
        swinunetr=SwinUNETRConfig(
            num_filters=8, num_blocks=1, num_heads=2, window_size=2
        ),
    )


@pytest.mark.parametrize(
    "model_name",
    [
        ModelName.UNET,
        ModelName.SWINIR,
        ModelName.SWINFIR,
        ModelName.RESTORMER,
        ModelName.MAMBA,
        ModelName.SWINUNETR,
    ],
)
def test_model_forward_preserves_expected_output_shape(model_name: ModelName) -> None:
    # Arrange
    patch_size = 16
    model_config = _build_test_model_config(model_name)
    model = build_model(model_config, patch_size=patch_size)
    inputs = torch.randn(
        1, model_config.in_channels, patch_size, patch_size, patch_size
    )

    # Act
    outputs = model(inputs)

    # Assert
    assert outputs.shape == (1, 2, patch_size, patch_size, patch_size)


def test_unet_forward_handles_odd_spatial_depth() -> None:
    # Arrange
    model_config = ModelConfig(
        name=ModelName.UNET,
        in_channels=1,
        out_channels=2,
        unet=UnetConfig(num_filters=8, num_blocks=2, use_batchnorm=True),
    )
    model = build_model(model_config, patch_size=17)
    inputs = torch.randn(1, 1, 33, 35, 37)

    # Act
    outputs = model(inputs)

    # Assert
    assert outputs.shape == (1, 2, 33, 35, 37)


@pytest.mark.slow
def test_unet_forward_handles_large_odd_spatial_depth() -> None:
    # Arrange
    model_config = ModelConfig(
        name=ModelName.UNET,
        in_channels=1,
        out_channels=2,
        unet=UnetConfig(num_filters=8, num_blocks=2, use_batchnorm=True),
    )
    model = build_model(model_config, patch_size=25)
    inputs = torch.randn(1, 1, 200, 200, 387)

    # Act
    outputs = model(inputs)

    # Assert
    assert outputs.shape == (1, 2, 200, 200, 387)


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "silu"])
def test_unet_builds_and_runs_with_each_activation(activation: str) -> None:
    """Every offered activation must build and produce the right output shape."""
    model_config = ModelConfig(
        name=ModelName.UNET,
        in_channels=1,
        out_channels=2,
        unet=UnetConfig(num_filters=4, num_blocks=2, activation=activation),
    )
    model = build_model(model_config, patch_size=16)

    outputs = model(torch.randn(1, 1, 16, 16, 16))

    assert outputs.shape == (1, 2, 16, 16, 16)


def test_unet_activation_defaults_to_relu() -> None:
    """The default must stay ReLU so pre-existing runs reproduce exactly."""
    assert UnetConfig().activation == "relu"

    model = build_model(
        ModelConfig(
            name=ModelName.UNET,
            in_channels=1,
            out_channels=1,
            unet=UnetConfig(num_filters=4, num_blocks=2),
        ),
        patch_size=16,
    )
    activations = [m for m in model.modules() if isinstance(m, torch.nn.ReLU)]
    assert activations, "default UNet must use ReLU"


def test_unet_activation_modules_are_inplace() -> None:
    """Every choice must be inplace — see _build_activation's memory rationale."""
    for activation, expected in (
        ("relu", torch.nn.ReLU),
        ("leaky_relu", torch.nn.LeakyReLU),
        ("silu", torch.nn.SiLU),
    ):
        model = build_model(
            ModelConfig(
                name=ModelName.UNET,
                in_channels=1,
                out_channels=1,
                unet=UnetConfig(num_filters=4, num_blocks=2, activation=activation),
            ),
            patch_size=16,
        )
        found = [m for m in model.modules() if isinstance(m, expected)]
        assert found, f"{activation} must build {expected.__name__} modules"
        assert all(m.inplace for m in found), f"{activation} must be inplace"


def test_unet_rejects_unknown_activation() -> None:
    """An activation outside the Literal must fail at config validation."""
    with pytest.raises(ValidationError):
        UnetConfig(activation="gelu")


class TestNonDivisibleInputKeepsVoxelAlignment:
    """Full-volume inference ran a decoder path training never exercised.

    MaxPool3d drops a trailing row on an odd extent, so decoder cell i
    corresponds to skip cell i and the missing rows are at the END. The
    mismatch used to be resolved with a trilinear STRETCH of the whole feature
    map, which rescales every cell: on a 51-voxel axis decoder cell 12 of 24
    landed at skip 12.519. Output shape was preserved either way, which is why
    it was silent — and the flagship UNet trains on 192-cubed crops where every
    level is exact, while the cohort's 204 in-plane matrix pools
    102 -> 51 -> 25 -> 12 on every full-volume pass.
    """

    @pytest.mark.parametrize("shape", [(48, 48, 48), (48, 51, 51), (64, 68, 68)])
    def test_no_resampling_and_shape_is_preserved(
        self, shape: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from torch.nn import functional as func

        from spectro_nn.core.networks.u_net.unet3d import UNet3D

        real = func.interpolate
        resamples: list[object] = []

        def spy(*args: object, **kwargs: object) -> torch.Tensor:
            if kwargs.get("mode") == "trilinear":
                resamples.append(kwargs.get("size"))
            return real(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(func, "interpolate", spy)
        model = UNet3D(n_channels=1, n_classes=1, base_features=8, depth=3)

        with torch.no_grad():
            out = model(torch.zeros(1, 1, *shape))

        assert tuple(out.shape[2:]) == shape
        assert resamples == []

    def test_padding_is_voxel_aligned(self) -> None:
        """A feature at index i must still be at index i afterwards."""
        from spectro_nn.core.networks.u_net.blocks import _pad_or_crop_to

        volume = torch.zeros(1, 1, 4, 4, 4)
        volume[0, 0, 2, 2, 2] = 1.0

        padded = _pad_or_crop_to(volume, (5, 5, 5))

        assert tuple(padded.shape[2:]) == (5, 5, 5)
        assert (padded[0, 0] == 1.0).nonzero()[0].tolist() == [2, 2, 2]
