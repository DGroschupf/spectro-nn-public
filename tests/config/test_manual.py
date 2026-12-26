"""Tests for the auto-generated configuration manual."""

from __future__ import annotations

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.config.manual import render_manual


def test_manual_covers_every_top_level_block() -> None:
    text = render_manual()
    for block in ExperimentConfig.model_fields:
        assert f"`{block}`" in text


def test_manual_lists_nested_blocks_and_enum_choices() -> None:
    text = render_manual()
    # A deeply nested block is reached by recursion.
    assert "`losses.pvc`" in text
    assert "`training.lr_scheduler`" in text
    # Model name enum choices are surfaced.
    for name in ("unet", "swinir", "swinfir", "restormer", "mamba", "swinunetr"):
        assert f"`{name}`" in text


def test_manual_lists_hydra_groups() -> None:
    text = render_manual()
    assert "## Hydra groups" in text
    for group in ("model", "training", "losses", "cropping", "data", "optimization"):
        assert f"**{group}**" in text
    # Experiment presets are discovered too.
    assert "+experiment=" in text


def test_manual_documents_the_volume_schema_and_data_check() -> None:
    text = render_manual()
    assert "`data.volumes`" in text
    assert "`data.check`" in text
    for mode in ("off", "keys", "schema", "full"):
        assert f"`{mode}`" in text
