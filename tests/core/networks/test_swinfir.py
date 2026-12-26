"""SwinFIR3D is SwinIR3D with a spatial-frequency block closing every RSTB.

The frequency branch is the whole point of the architecture: a 1x1x1 conv on
the FFT of the features, so one layer reaches voxels no attention window or
3x3x3 conv of that layer can.
"""

import pytest
import torch
from torch import nn

from spectro_nn.config.experiment import ModelConfig
from spectro_nn.core.networks.factory import build_model
from spectro_nn.core.networks.swin_fir.swinfir import (
    FourierUnit3D,
    SpatialFrequencyBlock3D,
    SwinFIR3D,
)
from spectro_nn.core.networks.swin_ir.swinir import SwinIR3D


def _build(model_cls: type[SwinIR3D]) -> SwinIR3D:
    return model_cls(
        img_size=(8, 8, 8),
        in_chans=2,
        out_chans=1,
        embed_dim=8,
        depths=[1, 1],
        num_heads=[2, 2],
        window_size=(4, 4, 4),
    )


def test_only_the_block_closing_each_rstb_differs_from_swinir() -> None:
    """Also pins SwinIR's own keys, so its existing checkpoints keep loading."""
    # Arrange
    swinir = _build(SwinIR3D)
    swinfir = _build(SwinFIR3D)

    # Act
    only_swinir = set(swinir.state_dict()) - set(swinfir.state_dict())
    only_swinfir = set(swinfir.state_dict()) - set(swinir.state_dict())

    # Assert
    assert only_swinir == {
        f"layers.{i}.conv.{param}" for i in (0, 1) for param in ("weight", "bias")
    }
    assert only_swinfir
    assert all(
        key.startswith(("layers.0.conv.", "layers.1.conv.")) for key in only_swinfir
    )
    assert all(
        isinstance(layer.conv, SpatialFrequencyBlock3D) for layer in swinfir.layers
    )
    # Upstream keeps the plain conv after the deep-feature body.
    assert type(swinfir.conv_after_body) is nn.Conv3d


@pytest.mark.parametrize("shape", [(8, 8, 8), (7, 9, 5)])
@pytest.mark.parametrize("block_cls", [FourierUnit3D, SpatialFrequencyBlock3D])
def test_block_preserves_odd_and_non_cubic_shapes(
    block_cls: type[nn.Module], shape: tuple[int, int, int]
) -> None:
    """rfftn keeps W // 2 + 1 frequencies; the inverse must restore an odd W."""
    # Arrange
    block = block_cls(4)
    inputs = torch.randn(2, 4, *shape)

    # Act
    outputs = block(inputs)

    # Assert
    assert outputs.shape == inputs.shape


def test_frequency_branch_reaches_beyond_the_conv_receptive_field() -> None:
    # Arrange
    torch.manual_seed(0)
    block = SpatialFrequencyBlock3D(4)
    base = torch.randn(1, 4, 16, 16, 16)
    poked = base.clone()
    poked[..., 3, 5, 2] += 1.0
    # The spatial branch is two 3x3x3 convs: it reaches 2 voxels from the poke.
    beyond_conv_reach = torch.ones(16, 16, 16, dtype=torch.bool)
    beyond_conv_reach[1:6, 3:8, 0:5] = False

    # Act
    with torch.no_grad():
        change = (block(poked) - block(base)).abs().amax(dim=(0, 1))

    # Assert
    assert change[beyond_conv_reach].max() > 1e-3


def test_gradients_flow_through_the_fourier_transform() -> None:
    # Arrange
    unit = FourierUnit3D(2)
    inputs = torch.randn(1, 2, 6, 6, 5, requires_grad=True)

    # Act
    unit(inputs).square().mean().backward()

    # Assert
    assert unit.conv.weight.grad is not None
    assert unit.conv.weight.grad.abs().sum() > 0
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_runs_on_half_precision_weights_and_activations() -> None:
    """FSDP MixedPrecision feeds bf16 without autocast; torch.fft rejects bf16."""
    # Arrange
    block = SpatialFrequencyBlock3D(4).to(torch.bfloat16)
    inputs = torch.randn(1, 4, 8, 8, 7, dtype=torch.bfloat16)

    # Act
    outputs = block(inputs)

    # Assert
    assert outputs.dtype == torch.bfloat16
    assert outputs.shape == inputs.shape


def test_default_config_builds_the_papers_table_5_network() -> None:
    """Grigas & Maskeliunas (2026), Table 5: 1.44 M parameters at 64^3."""
    # Arrange
    config = ModelConfig(name="swinfir", in_channels=1, out_channels=1)

    # Act
    model = build_model(config, patch_size=64)

    # Assert
    assert isinstance(model, SwinFIR3D)
    assert len(model.layers) == 3
    assert model.global_residual
    assert sum(p.numel() for p in model.parameters()) == pytest.approx(
        1.44e6, rel=0.005
    )


def test_global_residual_predicts_a_correction_to_the_first_input_channel() -> None:
    # Arrange: silence the reconstruction head so only the residual remains.
    model = SwinFIR3D(
        img_size=(8, 8, 8),
        in_chans=2,
        out_chans=1,
        embed_dim=8,
        depths=[1],
        num_heads=[2],
        window_size=(4, 4, 4),
        global_residual=True,
    )
    nn.init.zeros_(model.conv_last.weight)
    nn.init.zeros_(model.conv_last.bias)
    inputs = torch.randn(2, 2, 8, 8, 8)

    # Act
    with torch.no_grad():
        outputs = model(inputs)

    # Assert: channel 0 (the SPECT reconstruction) passes through; the CT
    # channel is never added.
    torch.testing.assert_close(outputs, inputs[:, :1])


def test_global_residual_needs_an_input_channel_per_output() -> None:
    with pytest.raises(ValueError, match="global_residual"):
        SwinFIR3D(
            img_size=(8, 8, 8),
            in_chans=1,
            out_chans=2,
            embed_dim=8,
            depths=[1],
            num_heads=[2],
            window_size=(4, 4, 4),
            global_residual=True,
        )


def test_validation_errors_name_the_subclass() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match=r"^SwinFIR3D requires each spatial"):
        SwinFIR3D(
            img_size=(10, 10, 10),
            embed_dim=8,
            depths=[1],
            num_heads=[2],
            window_size=(4, 4, 4),
        )
