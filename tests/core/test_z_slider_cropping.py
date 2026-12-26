"""A z-slider crop must keep the in-plane field of view and slide only in z.

The geometry exists because this cohort's in-plane matrix is constant (204) and
only z varies, so a cubic patch spends memory cropping the axes with nothing to
select. The properties worth pinning are therefore: in-plane is never cropped,
z is, and a volume shorter than the z extent is still padded — in z alone.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from spectro_nn.config.experiment import CroppingConfig
from spectro_nn.core.data.transforms import MixedAimedCropd


class TestCroppingConfigGeometry:
    def test_cubic_is_the_default_so_old_configs_are_unchanged(self) -> None:
        config = CroppingConfig(patch_size=(192, 192, 192))
        assert config.patch_geometry == "cubic"
        assert config.resolved_patch_size == (192, 192, 192)
        assert config.memory_patch_size == (192, 192, 192)

    def test_z_slider_takes_the_in_plane_axes_in_full(self) -> None:
        config = CroppingConfig(
            patch_geometry="z_slider", patch_size=(160, 204, 204), z_slider_inplane=204
        )
        assert config.resolved_patch_size == (160, -1, -1)

    def test_memory_view_never_says_minus_one(self) -> None:
        """Pre-flight allocates before any volume exists, so -1 is unusable.

        The crop and its cost are different questions: the crop takes whatever
        the volume has, the probe has to name a number.
        """
        config = CroppingConfig(
            patch_geometry="z_slider", patch_size=(160, 204, 204), z_slider_inplane=204
        )
        assert config.memory_patch_size == (160, 204, 204)
        assert min(config.memory_patch_size) > 0

    def test_z_slider_without_its_in_plane_extent_is_rejected(self) -> None:
        """Defaulting it would silently under-size pre-flight and OOM later."""
        with pytest.raises(ValidationError, match="z_slider_inplane"):
            CroppingConfig(patch_geometry="z_slider", patch_size=(160, 204, 204))


class TestResolveAgainstVolume:
    def test_minus_one_becomes_this_volume_extent(self) -> None:
        assert MixedAimedCropd._resolve_patch_size((160, -1, -1), (207, 204, 204)) == (
            160,
            204,
            204,
        )

    def test_positive_extents_pass_through(self) -> None:
        assert MixedAimedCropd._resolve_patch_size(
            (192, 192, 192), (207, 204, 204)
        ) == (
            192,
            192,
            192,
        )

    def test_a_full_axis_neither_crops_nor_pads(self) -> None:
        """The whole point: in-plane must come out exactly as it went in."""
        volume = torch.arange(207 * 204 * 204, dtype=torch.float32).reshape(
            1, 207, 204, 204
        )
        patch = MixedAimedCropd._resolve_patch_size((160, -1, -1), (207, 204, 204))
        cropped = volume[:, 20 : 20 + patch[0], 0 : patch[1], 0 : patch[2]]
        padded = MixedAimedCropd._pad_to_patch(cropped, patch)
        assert padded.shape == (1, 160, 204, 204)
        assert torch.equal(padded, volume[:, 20:180, :, :])

    def test_a_short_volume_is_padded_in_z_only(self) -> None:
        """25 of 177 patients are shorter than a 192 patch in z; none in-plane."""
        volume = torch.ones(1, 150, 204, 204)
        patch = MixedAimedCropd._resolve_patch_size((160, -1, -1), (150, 204, 204))
        padded = MixedAimedCropd._pad_to_patch(volume, patch)
        assert padded.shape == (1, 160, 204, 204)
        assert padded[:, :, 0, 0].sum() == 150.0  # 10 padded planes are zero


class TestEndToEndCrop:
    """The MONAI path (strategy: smart) must agree with the project's own crop.

    z_slider works by handing MONAI -1, relying on ``fall_back_tuple``. That is
    an external contract, so it gets an actual transform run rather than a
    reading of the source.
    """

    def test_monai_smart_crop_keeps_the_full_in_plane_extent(self) -> None:
        from monai.transforms.croppad.dictionary import (
            RandCropByPosNegLabeld,
            SpatialPadd,
        )

        label = torch.zeros(1, 207, 204, 204)
        label[0, 90:110, 90:110, 90:110] = 1
        data = {"img": torch.randn(1, 207, 204, 204), "lab": label}
        crop = RandCropByPosNegLabeld(
            keys=["img", "lab"],
            label_key="lab",
            spatial_size=(160, -1, -1),
            pos=0.7,
            neg=0.3,
            num_samples=1,
            allow_smaller=True,
        )
        out = SpatialPadd(keys=["img"], spatial_size=(160, -1, -1), mode="constant")(
            crop(data)[0]
        )
        assert tuple(out["img"].shape) == (1, 160, 204, 204)

    def test_a_short_volume_still_reaches_the_z_extent(self) -> None:
        from monai.transforms.croppad.dictionary import SpatialPadd

        short = {"img": torch.randn(1, 150, 204, 204)}
        out = SpatialPadd(keys=["img"], spatial_size=(160, -1, -1), mode="constant")(
            short
        )
        assert tuple(out["img"].shape) == (1, 160, 204, 204)
