"""Unit tests for the MONAI transform pipeline factory.

These tests verify the factory contract (return type, key presence, shape
preservation) without loading real NIfTI files — the MONAI transforms are
applied to in-memory tensors via the functional API.
"""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
import torch
from monai.transforms.compose import Compose

from spectro_nn.core.data import transforms as data_transforms

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SPATIAL = (16, 16, 16)
INPUT_KEY = data_transforms.INPUT_KEY
TARGET_KEY = data_transforms.TARGET_KEY
SEG_KEY = data_transforms.SEG_KEY
BODY_MASK_KEY = data_transforms.BODY_MASK_KEY


def _dummy_sample() -> dict:
    """Return a fake pre-loaded sample as numpy arrays (MONAI dict input format).

    LoadImaged is replaced by pre-supplying numpy arrays so no disk I/O occurs.
    The metadata arrays simulate what MONAI's LoadImaged would produce after
    stripping the LoadImaged step.
    """
    rng = np.random.default_rng(0)
    return {
        INPUT_KEY: rng.random(_SPATIAL, dtype=np.float32),
        TARGET_KEY: rng.random(_SPATIAL, dtype=np.float32),
        SEG_KEY: rng.integers(0, 5, _SPATIAL, dtype=np.int64).astype(np.float32),
        BODY_MASK_KEY: (rng.random(_SPATIAL) > 0.3).astype(np.float32),
    }


def _make_pipeline_without_load(factory_fn: Callable[[], Compose]) -> list[object]:
    """Return pipeline transforms excluding LoadImaged."""
    compose: Compose = factory_fn()
    # Skip the first transform (LoadImaged) and Orientationd (needs affine meta)
    # return only the transformations that work on plain tensors
    return [
        t
        for t in compose.transforms
        if type(t).__name__ not in ("LoadImaged", "Orientationd", "EnsureChannelFirstd")
    ]


# ---------------------------------------------------------------------------
# Factory return type
# ---------------------------------------------------------------------------


class TestFactoryReturnType:
    def test_train_returns_compose(self) -> None:
        assert isinstance(data_transforms.build_train_transforms(), Compose)

    def test_eval_returns_compose(self) -> None:
        assert isinstance(data_transforms.build_eval_transforms(), Compose)

    def test_train_has_more_transforms_than_eval(self) -> None:
        """Training pipeline must include augmentation steps absent from eval."""
        train = data_transforms.build_train_transforms()
        evl = data_transforms.build_eval_transforms()
        assert len(train.transforms) > len(evl.transforms)


# ---------------------------------------------------------------------------
# Key constants
# ---------------------------------------------------------------------------


class TestKeyConstants:
    def test_input_key_value(self) -> None:
        assert INPUT_KEY == "input"

    def test_target_key_value(self) -> None:
        assert TARGET_KEY == "target"

    def test_seg_key_value(self) -> None:
        assert SEG_KEY == "seg"

    def test_body_mask_key_value(self) -> None:
        assert BODY_MASK_KEY == "body_mask"

    def test_key_constants_equal_the_volume_role_values(self) -> None:
        from spectro_nn.core.volume_roles import VolumeRole

        assert VolumeRole.INPUT.value == INPUT_KEY
        assert VolumeRole.TARGET.value == TARGET_KEY
        assert VolumeRole.SEG.value == SEG_KEY
        assert VolumeRole.BODY_MASK.value == BODY_MASK_KEY
        assert VolumeRole.LESION_MAP.value == data_transforms.LESION_MAP_KEY
        # Plain str, not the enum: byte-identical for every consumer.
        assert type(INPUT_KEY) is str


class TestInputAssembly:
    def test_build_model_input_concatenates_channels_in_requested_order(self) -> None:
        # Arrange
        sample = {
            "recon_act_conc": torch.ones(1, *_SPATIAL),
            SEG_KEY: 2.0 * torch.ones(1, *_SPATIAL),
        }
        transform = data_transforms.BuildModelInputd(
            model_input_keys=("recon_act_conc", SEG_KEY)
        )

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        input_tensor = cast(torch.Tensor, result[INPUT_KEY])
        assert input_tensor.shape == (2, *_SPATIAL)
        assert torch.all(input_tensor[0] == 1.0)
        assert torch.all(input_tensor[1] == 2.0)

    def test_build_model_input_collapses_multichannel_categorical_input(self) -> None:
        # Arrange
        sample = {
            "recon_act_conc": torch.ones(1, *_SPATIAL),
            "segmentation": torch.nn.functional.one_hot(
                torch.zeros(_SPATIAL, dtype=torch.long),
                num_classes=13,
            )
            .permute(3, 0, 1, 2)
            .float(),
        }
        transform = data_transforms.BuildModelInputd(
            model_input_keys=("recon_act_conc", "segmentation"),
            categorical_keys={"segmentation"},
        )

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        input_tensor = cast(torch.Tensor, result[INPUT_KEY])
        assert input_tensor.shape == (2, *_SPATIAL)

    def test_build_model_input_collapses_multichannel_float_input(self) -> None:
        # Arrange
        sample = {
            "recon_noiseless_act_conc": torch.stack(
                [
                    torch.zeros(_SPATIAL),
                    torch.full(_SPATIAL, 2.0),
                    torch.full(_SPATIAL, 4.0),
                ],
                dim=0,
            ),
            "segmentation": torch.zeros(1, *_SPATIAL),
        }
        transform = data_transforms.BuildModelInputd(
            model_input_keys=("recon_noiseless_act_conc", "segmentation"),
            categorical_keys={"segmentation"},
        )

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        input_tensor = cast(torch.Tensor, result[INPUT_KEY])
        assert input_tensor.shape == (2, *_SPATIAL)
        assert torch.allclose(input_tensor[0], torch.full(_SPATIAL, 2.0))


class TestGlobalPercentileNormalization:
    def test_global_percentile_normalize_keys_scales_and_clips(self) -> None:
        # Arrange
        sample = {
            "recon_act_conc": torch.tensor([[[0.0, 50.0], [100.0, 200.0]]]),
        }
        transform = data_transforms.GlobalPercentileNormalizeKeysd(
            keys=("recon_act_conc",),
            percentiles={"recon_act_conc": 100.0},
            clip_to_unit_range=True,
        )

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        normalized = cast(torch.Tensor, result["recon_act_conc"])
        assert torch.allclose(
            normalized,
            torch.tensor([[[0.0, 0.5], [1.0, 1.0]]]),
        )

    def test_train_pipeline_excludes_custom_categorical_keys_from_percentile(
        self,
    ) -> None:
        # Arrange
        pipeline = data_transforms.build_train_transforms(
            model_input_keys=("recon_noiseless_act_conc", "segmentation"),
            normalization_method="global_percentile",
            percentile_stats={"recon_noiseless_act_conc": 100.0},
            categorical_keys={"segmentation", "segmentation_body"},
        )

        # Act
        percentile_transform = next(
            (
                transform
                for transform in pipeline.transforms
                if isinstance(
                    transform,
                    data_transforms.GlobalPercentileNormalizeKeysd,
                )
            ),
            None,
        )

        # Assert
        assert percentile_transform is not None
        keys = {str(key) for key in percentile_transform.keys}
        # Categorical keys are excluded; "target" is intentionally normalized
        # alongside float inputs under global_percentile.
        assert "segmentation" not in keys
        assert "segmentation_body" not in keys
        assert keys == {"recon_noiseless_act_conc", "target"}


class TestMaskOutsideBody:
    def test_zeroes_voxels_outside_body_mask(self) -> None:
        # Arrange
        sample = {
            INPUT_KEY: torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]),
            BODY_MASK_KEY: torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]]),
        }
        transform = data_transforms.MaskOutsideBodyd(keys=(INPUT_KEY,))

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        masked = cast(torch.Tensor, result[INPUT_KEY])
        assert torch.allclose(
            masked,
            torch.tensor([[[[1.0, 0.0], [0.0, 4.0]]]]),
        )

    def test_leaves_unlisted_keys_untouched(self) -> None:
        # Arrange
        target = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        sample = {
            INPUT_KEY: torch.ones(1, 1, 2, 2),
            TARGET_KEY: target,
            BODY_MASK_KEY: torch.zeros(1, 1, 2, 2),
        }
        transform = data_transforms.MaskOutsideBodyd(keys=(INPUT_KEY,))

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        assert torch.allclose(cast(torch.Tensor, result[TARGET_KEY]), target)

    def test_broadcasts_single_channel_mask_over_multichannel_key(self) -> None:
        # Arrange
        sample = {
            INPUT_KEY: torch.ones(2, 2, 2, 2),
            BODY_MASK_KEY: torch.zeros(1, 2, 2, 2),
        }
        transform = data_transforms.MaskOutsideBodyd(keys=(INPUT_KEY,))

        # Act
        result = transform(cast(dict[str, object], sample))

        # Assert
        masked = cast(torch.Tensor, result[INPUT_KEY])
        assert masked.shape == (2, 2, 2, 2)
        assert torch.all(masked == 0.0)

    def test_missing_body_mask_raises(self) -> None:
        # Arrange
        transform = data_transforms.MaskOutsideBodyd(keys=(INPUT_KEY,))
        sample = {INPUT_KEY: torch.ones(1, 2, 2, 2)}

        # Act / Assert
        with pytest.raises(KeyError, match=BODY_MASK_KEY):
            transform(cast(dict[str, object], sample))

    def test_train_pipeline_masks_only_float_input_keys_when_enabled(self) -> None:
        # Arrange
        pipeline = data_transforms.build_train_transforms(
            model_input_keys=("recon_noiseless_act_conc", "segmentation"),
            normalization_method="global_percentile",
            percentile_stats={"recon_noiseless_act_conc": 100.0},
            categorical_keys={"segmentation"},
            zero_outside_body=True,
        )

        # Act
        mask_transform = next(
            (
                transform
                for transform in pipeline.transforms
                if isinstance(transform, data_transforms.MaskOutsideBodyd)
            ),
            None,
        )

        # Assert
        assert mask_transform is not None
        assert {str(key) for key in mask_transform.keys} == {"recon_noiseless_act_conc"}

    def test_pipelines_omit_masking_by_default(self) -> None:
        # Arrange / Act
        train = data_transforms.build_train_transforms()
        evl = data_transforms.build_eval_transforms()

        # Assert
        for pipeline in (train, evl):
            assert not any(
                isinstance(transform, data_transforms.MaskOutsideBodyd)
                for transform in pipeline.transforms
            )

    def test_eval_pipeline_masks_input_when_enabled(self) -> None:
        # Arrange / Act
        pipeline = data_transforms.build_eval_transforms(zero_outside_body=True)

        # Assert
        assert any(
            isinstance(transform, data_transforms.MaskOutsideBodyd)
            for transform in pipeline.transforms
        )
