"""A z-slider crop must not reach a model that was built for a cubic input.

``build_model`` derives ``img_size=(p, p, p)`` from the scalar
``training.patch_size`` for the window/embedding architectures. Feed one a
``(z, H, W)`` crop and nothing raises — it partitions windows and sizes
positional embeddings for a cube it never receives, and trains badly. A silent
wrong answer is exactly the class of failure a compose-time check exists for.
"""

from __future__ import annotations

import inspect
import re

import pytest
from pydantic import ValidationError

from spectro_nn.config.experiment import (
    CUBIC_IMG_SIZE_MODELS,
    CroppingConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
)


def _config(model_name: str, geometry: str) -> ExperimentConfig:
    cropping = (
        CroppingConfig(
            patch_geometry="z_slider", patch_size=(160, 204, 204), z_slider_inplane=204
        )
        if geometry == "z_slider"
        else CroppingConfig(patch_size=(192, 192, 192))
    )
    return ExperimentConfig(
        data=DataConfig(
            train_path="/tmp/train",
            val_path="/tmp/val",
            eval_path="/tmp/test",
            output_dir="/tmp/out",
        ),
        model=ModelConfig(name=model_name),
        cropping=cropping,
    )


class TestGuard:
    @pytest.mark.parametrize("model_name", sorted(CUBIC_IMG_SIZE_MODELS))
    def test_cubic_only_models_reject_z_slider(self, model_name: str) -> None:
        with pytest.raises(ValidationError, match="z_slider"):
            _config(model_name, "z_slider")

    @pytest.mark.parametrize("model_name", ["unet", "restormer"])
    def test_fully_convolutional_models_accept_z_slider(self, model_name: str) -> None:
        config = _config(model_name, "z_slider")
        assert config.cropping.resolved_patch_size == (160, -1, -1)

    @pytest.mark.parametrize("model_name", sorted(CUBIC_IMG_SIZE_MODELS))
    def test_the_guard_does_not_fire_on_cubic(self, model_name: str) -> None:
        """The models are fine — it is the geometry pairing that is not."""
        assert _config(model_name, "cubic").cropping.patch_geometry == "cubic"


class TestNoDrift:
    def test_the_set_matches_what_the_factory_actually_builds(self) -> None:
        """The guard list lives in config (which must import without torch), so
        nothing but this test stops it drifting from the factory it describes.

        Reads which ``case`` branches of ``build_model`` consume ``img_size``.
        """
        from spectro_nn.core.networks.factory import build_model

        source = inspect.getsource(build_model)
        branches = re.split(r'\n\s+case "', source)[1:]
        uses_img_size = {
            branch.split('"', 1)[0]
            for branch in branches
            if "img_size=img_size" in branch
        }
        assert uses_img_size == set(CUBIC_IMG_SIZE_MODELS)
