"""MONAI-backed transform pipeline factory for 3D SPECT/PET volumes.

Dictionary keys used across the pipeline are declared as module-level
constants so all consumers — adapters, tests, and augmentation code —
reference the same strings without importing raw string literals.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from monai.data.meta_tensor import MetaTensor
from monai.transforms.compose import Compose
from monai.transforms.croppad.dictionary import RandCropByPosNegLabeld, SpatialPadd
from monai.transforms.io.dictionary import LoadImaged
from monai.transforms.spatial.dictionary import Orientationd, RandAffined, RandFlipd
from monai.transforms.transform import MapTransform, Randomizable
from monai.transforms.utility.dictionary import (
    CopyItemsd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    FgBgToIndicesd,
)
from torch.nn import functional

from spectro_nn.core.labels import LESION_MAP_KIDNEY_LABELS, LESION_MIN_LABEL
from spectro_nn.core.volume_roles import VolumeRole, derived_key
from spectro_nn.core.volume_roles import (
    float_input_keys as _float_input_keys,
)
from spectro_nn.core.volume_roles import (
    required_keys as _required_keys,
)
from spectro_nn.core.volume_roles import (
    resolved_categorical_keys as _resolved_categorical_keys,
)

# ---------------------------------------------------------------------------
# Shared key constants — import these wherever dict keys are needed
# ---------------------------------------------------------------------------
# Derived from ``VolumeRole`` but kept as plain ``str`` so every ``== "input"``
# comparison, dict key, MONAI ``keys=`` argument and YAML/JSON dump stays
# byte-identical.

INPUT_KEY: str = VolumeRole.INPUT.value
TARGET_KEY: str = VolumeRole.TARGET.value
SEG_KEY: str = VolumeRole.SEG.value
BODY_MASK_KEY: str = VolumeRole.BODY_MASK.value
LESION_MAP_KEY: str = VolumeRole.LESION_MAP.value

#: Suffix for the pre-masking copy of a float input key, kept only for the
#: evaluation pipeline when ``zero_outside_body`` is on. The evaluator scores
#: the INPUT as the "uncorrected" baseline against the prediction; taking that
#: baseline from the masked tensor made its background leakage exactly 0 by
#: construction (a mean over an all-zero region), so the model was reported
#: strictly worse than doing nothing on that metric in every body-masked run,
#: and its global RC was depressed by the blanking alone.
UNMASKED_SUFFIX: str = "__unmasked"


@dataclass(frozen=True)
class CropSpec:
    """Training patch sampling; ``config.CroppingConfig`` spelled in core terms.

    Built by the data adapter, so ``enabled`` already folds in
    ``strategy != "none"`` and ``patch_size`` is the resolved extent (``-1`` =
    the full axis).
    """

    enabled: bool = True
    patch_size: tuple[int, int, int] = (64, 64, 64)
    strategy: str = "smart"
    foreground_prob: float = 0.7
    label_key: str = BODY_MASK_KEY
    aimed_label_key: str = SEG_KEY
    aimed_probability: float = 0.5
    aimed_kidney_fraction: float = 0.5
    kidney_labels: tuple[int, ...] = (2, 3)
    other_target_labels: tuple[int, ...] = ()


@dataclass(frozen=True)
class AugmentSpec:
    """Opt-in spatial augmentation; mirrors ``config.AugmentationConfig``."""

    random_flip: bool = False
    random_affine: bool = False
    flip_prob: float = 0.5
    affine_prob: float = 0.5
    affine_rotate_deg: float = 15.0
    affine_translate_voxels: float = 10.0


class BuildModelInputd(MapTransform):
    """Concatenate selected input tensors into the canonical ``input`` key."""

    def __init__(
        self,
        model_input_keys: Sequence[str],
        categorical_keys: set[str] | None = None,
    ) -> None:
        super().__init__(keys=list(model_input_keys), allow_missing_keys=False)
        self._model_input_keys = tuple(model_input_keys)
        self._categorical_keys = set(categorical_keys or ())

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Concatenate the input keys into ``input``; return the sample."""
        data = dict(data)  # shallow copy — preserve original data_list entry
        channels: list[torch.Tensor] = []
        for key in self._model_input_keys:
            value = data[key]
            tensor = (
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            )
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim == 4 and tensor.shape[0] > 1:
                if key in self._categorical_keys:
                    # Convert one-hot/logit style categorical channels to one
                    #  label channel.
                    tensor = torch.argmax(tensor, dim=0, keepdim=True)
                else:
                    # Collapse multichannel float input to a single channel via mean.
                    tensor = tensor.mean(dim=0, keepdim=True)
            if tensor.ndim != 4:
                msg = (
                    f"Expected 3D or 4D tensor for key '{key}', got ndim={tensor.ndim}"
                )
                raise ValueError(msg)
            channels.append(tensor.float())

        data[INPUT_KEY] = torch.cat(channels, dim=0)
        return data


class LoadNpzKeysd(MapTransform):
    """Load individual named arrays from a flat per-patient NPZ archive.

    Replaces ``LoadImaged`` for flat-NPZ datasets where all canonical pipeline
    keys point to the same ``.npz`` file. Each NPZ internal array name is
    looked up via ``npz_key_map``; the canonical key name is used as the
    fallback when no mapping entry exists.

    Each array is loaded as a 3D float32 tensor wrapped in a MONAI
    ``MetaTensor`` with an identity affine so that downstream MONAI transforms
    (``EnsureChannelFirstd``, ``Orientationd``) behave correctly without
    orientation metadata from the file.

    Args:
        keys:        Canonical pipeline keys to populate.
        npz_key_map: Mapping from canonical key to NPZ internal array name.
    """

    def __init__(
        self,
        keys: Sequence[str],
        npz_key_map: dict[str, str] | None = None,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._npz_key_map: dict[str, str] = dict(npz_key_map or {})

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Load the requested members of the sample's NPZ archive."""
        data = dict(data)  # shallow copy — preserve original data_list entry
        for raw_key in self.keys:
            key = str(raw_key)
            path = Path(str(data[key]))
            internal_key = self._npz_key_map.get(key, key)
            with np.load(path) as archive:
                if internal_key not in archive:
                    available = list(archive.files)
                    msg = (
                        f"NPZ key '{internal_key}' not found in {path}. "
                        f"Available keys: {available}"
                    )
                    raise KeyError(msg)
                array = np.asarray(archive[internal_key], dtype=np.float32)
            # Wrap in MetaTensor with identity affine so EnsureChannelFirstd and
            # Orientationd treat the volume as already in axes-aligned space.
            # "original_channel_dim": "no_channel" tells EnsureChannelFirstd to
            # prepend a channel dimension (i.e. the raw array has shape D×H×W).
            data[key] = MetaTensor(
                torch.as_tensor(array),
                affine=torch.eye(4),
                meta={
                    "original_channel_dim": "no_channel",
                    "filename_or_obj": str(path),
                },
            )
        return data


class ClampNormalizeKeysd(MapTransform):
    """Clamp to [min_val, max_val] then scale linearly to [0, 1]."""

    def __init__(
        self,
        keys: Sequence[str],
        min_val: float,
        max_val: float,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._min_val = float(min_val)
        self._max_val = float(max_val)
        self._range = self._max_val - self._min_val

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Clamp each key to the window and rescale it to ``[0, 1]``."""
        data = dict(data)
        for raw_key in self.keys:
            key = str(raw_key)
            value = data[key]
            tensor = (
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            )
            normalized = (tensor.float() - self._min_val) / self._range
            data[key] = torch.clamp(normalized, min=0.0, max=1.0)
        return data


class GlobalPercentileNormalizeKeysd(MapTransform):
    """Scale selected keys by persisted global dataset percentiles."""

    def __init__(
        self,
        keys: Sequence[str],
        percentiles: Mapping[str, float],
        clip_to_unit_range: bool,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._percentiles = dict(percentiles)
        self._clip_to_unit_range = clip_to_unit_range
        self._eps = eps

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Divide each key by its dataset percentile scale."""
        data = dict(data)  # shallow copy — preserve original data_list entry
        for raw_key in self.keys:
            key = str(raw_key)
            scale = self._percentiles.get(key)
            if scale is None:
                msg = f"Missing percentile statistic for key '{key}'"
                raise ValueError(msg)
            if scale <= self._eps:
                msg = f"Percentile statistic for key '{key}' is non-positive: {scale}"
                raise ValueError(msg)

            value = data[key]
            tensor = (
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            )
            normalized = tensor.float() / float(scale)
            if self._clip_to_unit_range:
                normalized = torch.clamp(normalized, min=0.0, max=1.0)
            data[key] = normalized

        return data


class MaskOutsideBodyd(MapTransform):
    """Zero every voxel outside the body mask on the selected keys.

    Outside the patient the reconstruction only carries scatter/noise, which
    the network would otherwise have to learn to suppress. Blanking it hands
    the model a clean support region instead.

    Applied *after* intensity normalization on purpose: the persisted
    percentile / z-score statistics and their inverse stay bit-identical to an
    unmasked run, so predictions denormalize the same way and results remain
    comparable. Only the tensor handed to the network changes.
    """

    def __init__(
        self,
        keys: Sequence[str],
        body_mask_key: str = BODY_MASK_KEY,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._body_mask_key = body_mask_key

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Zero each key outside the body mask."""
        d = dict(data)
        body = d.get(self._body_mask_key)
        if body is None:
            msg = (
                f"MaskOutsideBodyd requires key '{self._body_mask_key}' in the "
                "sample; it is missing from the data dict"
            )
            raise KeyError(msg)
        mask_tensor = body if isinstance(body, torch.Tensor) else torch.as_tensor(body)
        inside = mask_tensor > 0

        for raw_key in self.key_iterator(d):
            key = str(raw_key)
            value = d[key]
            tensor = (
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            )
            tensor = tensor.float()
            if inside.shape != tensor.shape and inside.shape[0] != 1:
                msg = (
                    f"body mask shape {tuple(inside.shape)} is not broadcastable "
                    f"onto key '{key}' with shape {tuple(tensor.shape)}"
                )
                raise ValueError(msg)
            d[key] = tensor * inside.to(tensor.dtype)

        return d


class FixedAnatomicCropd(MapTransform):
    """One deterministic patch per patient, centred on its anatomy.

    Tier-1 validation needs a patch that is the SAME every epoch, so an epoch's
    loss can be compared with the next one's. Nothing here is random: the
    centre is the centroid of the first non-empty guide region (kidney/lesion
    map, else body mask), clamped so the patch stays in bounds, and the volume
    is padded when it is smaller than the patch.

    Deliberately not a Randomizable crop with a fixed seed — a seeded sampler
    still moves when the transform pipeline around it changes, and the whole
    point of this tier is that the only thing varying between epochs is the
    model.
    """

    def __init__(
        self,
        keys: Sequence[str],
        patch_size: Sequence[int],
        guide_keys: Sequence[str] = (LESION_MAP_KEY, BODY_MASK_KEY),
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._patch_size = tuple(int(v) for v in patch_size)
        self._guide_keys = tuple(guide_keys)

    def _centre(self, data: Mapping[str, object], shape: tuple[int, ...]) -> list[int]:
        """Centroid of the first non-empty guide region, else the volume centre."""
        for guide_key in self._guide_keys:
            guide = data.get(guide_key)
            if guide is None:
                continue
            tensor = (
                guide if isinstance(guide, torch.Tensor) else torch.as_tensor(guide)
            )
            positions = torch.nonzero(tensor.float() > 0, as_tuple=False)
            if positions.numel() == 0:
                continue
            # Trailing three axes are spatial whatever the channel layout is.
            spatial = positions[:, -3:].float().mean(dim=0)
            return [round(float(v)) for v in spatial]
        return [extent // 2 for extent in shape[-3:]]

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Crop every key to the fixed anatomy-centred patch."""
        d = dict(data)
        reference = d[str(self.keys[0])]
        ref_tensor = (
            reference
            if isinstance(reference, torch.Tensor)
            else torch.as_tensor(reference)
        )
        shape = tuple(ref_tensor.shape)
        centre = self._centre(d, shape)

        starts: list[int] = []
        for axis, size in enumerate(self._patch_size):
            extent = int(shape[-3 + axis])
            # -1 is the project's "this axis in full" sentinel (z_slider).
            span = extent if size < 0 else min(size, extent)
            start = centre[axis] - span // 2
            starts.append(max(0, min(start, extent - span)))

        for raw_key in self.key_iterator(d):
            key = str(raw_key)
            value = d[key]
            tensor = (
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            )
            for axis, size in enumerate(self._patch_size):
                extent = int(tensor.shape[-3 + axis])
                span = extent if size < 0 else min(size, extent)
                tensor = tensor.narrow(tensor.dim() - 3 + axis, starts[axis], span)
            d[key] = tensor.contiguous()
        return d


class MixedAimedCropd(Randomizable, MapTransform):
    """Sample one patch per sample, aimed or random.

    With probability ``aimed_probability`` the patch is aimed, at the kidneys
    with probability ``aimed_kidney_fraction`` and at the other target labels
    otherwise; else it is random.

    Inherits ``Randomizable`` so ``CacheDataset`` treats it as random and stops
    caching before it; otherwise every patient would get the same crop forever.
    """

    def __init__(
        self,
        keys: Sequence[str],
        seg_key: str,
        patch_size: tuple[int, int, int],
        aimed_probability: float,
        aimed_kidney_fraction: float,
        kidney_labels: Sequence[int],
        other_target_labels: Sequence[int],
        kidney_coords_key: str | None = None,
        other_coords_key: str | None = None,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._seg_key = seg_key
        self._patch_size = patch_size
        self._aimed_probability = aimed_probability
        self._aimed_kidney_fraction = aimed_kidney_fraction
        self._kidney_labels = tuple(int(label) for label in kidney_labels)
        self._other_target_labels = tuple(int(label) for label in other_target_labels)
        # Optional keys holding voxel coords precomputed once in the cached
        # prefix (see AimedCropCoordsd). When present the per-step isin+nonzero
        # scan over the full-resolution seg is skipped.
        self._kidney_coords_key = kidney_coords_key
        self._other_coords_key = other_coords_key

    @staticmethod
    def _spatial_tensor(value: object) -> torch.Tensor:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if tensor.ndim == 3:
            return tensor.unsqueeze(0)
        if tensor.ndim == 4:
            return tensor
        msg = f"Expected 3D or 4D tensor for cropping, got ndim={tensor.ndim}"
        raise ValueError(msg)

    @staticmethod
    def _sample_uniform_center(
        depth: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> tuple[int, int, int]:
        z = int(torch.randint(0, max(depth, 1), (1,), device=device).item())
        y = int(torch.randint(0, max(height, 1), (1,), device=device).item())
        x = int(torch.randint(0, max(width, 1), (1,), device=device).item())
        return z, y, x

    @staticmethod
    def _crop_starts(
        center: tuple[int, int, int],
        spatial_shape: tuple[int, int, int],
        patch_size: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        starts: list[int] = []
        for center_idx, dim, size in zip(
            center,
            spatial_shape,
            patch_size,
            strict=False,
        ):
            start = center_idx - (size // 2)
            start = max(start, 0)
            start = min(start, max(dim - size, 0))
            starts.append(int(start))
        return starts[0], starts[1], starts[2]

    @staticmethod
    def _resolve_patch_size(
        patch_size: tuple[int, int, int],
        spatial_shape: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        """Substitute this volume's extent for any non-positive axis.

        ``-1`` means "take this axis in full" — MONAI's own ``fall_back_tuple``
        sentinel, which ``CroppingConfig.patch_geometry: z_slider`` emits as
        ``(z, -1, -1)``. Resolving it here, against the shape actually in hand,
        keeps the crop arithmetic below identical for both geometries: a full
        axis is simply one whose patch extent equals its size, so it neither
        crops nor pads.
        """
        return (
            patch_size[0] if patch_size[0] > 0 else spatial_shape[0],
            patch_size[1] if patch_size[1] > 0 else spatial_shape[1],
            patch_size[2] if patch_size[2] > 0 else spatial_shape[2],
        )

    @staticmethod
    def _pad_to_patch(
        tensor: torch.Tensor,
        patch_size: tuple[int, int, int],
    ) -> torch.Tensor:
        _, depth, height, width = tensor.shape
        need_d = max(patch_size[0] - depth, 0)
        need_h = max(patch_size[1] - height, 0)
        need_w = max(patch_size[2] - width, 0)
        if need_d == 0 and need_h == 0 and need_w == 0:
            return tensor

        pad_d_left = need_d // 2
        pad_d_right = need_d - pad_d_left
        pad_h_left = need_h // 2
        pad_h_right = need_h - pad_h_left
        pad_w_left = need_w // 2
        pad_w_right = need_w - pad_w_left
        return functional.pad(
            tensor,
            (pad_w_left, pad_w_right, pad_h_left, pad_h_right, pad_d_left, pad_d_right),
            mode="constant",
            value=0.0,
        )

    @staticmethod
    def _sample_from_coords(
        coords: object,
    ) -> tuple[int, int, int] | None:
        """Pick a uniform-random voxel centre from a precomputed coord tensor.

        ``coords`` is the ``(N, 3)`` tensor produced by ``AimedCropCoordsd``.
        Returns ``None`` when absent or empty so callers fall back exactly as
        they did when scanning the seg volume live.
        """
        if not isinstance(coords, torch.Tensor) or coords.numel() == 0:
            return None
        index = int(torch.randint(0, coords.shape[0], (1,)).item())
        selected = coords[index]
        return int(selected[0].item()), int(selected[1].item()), int(selected[2].item())

    def _sample_target_center(
        self,
        seg_tensor: torch.Tensor,
        labels: Sequence[int],
    ) -> tuple[int, int, int] | None:
        label_tensor = torch.tensor(
            labels, device=seg_tensor.device, dtype=seg_tensor.dtype
        )
        spatial_seg = seg_tensor[0]
        target_voxels = torch.isin(spatial_seg, label_tensor).nonzero(as_tuple=False)
        if target_voxels.numel() == 0:
            return None

        index = int(
            torch.randint(
                0, target_voxels.shape[0], (1,), device=seg_tensor.device
            ).item()
        )
        selected = target_voxels[index]
        return int(selected[0].item()), int(selected[1].item()), int(selected[2].item())

    def randomize(self, data: dict | None = None) -> None:
        """No-op: randomness is sourced from ``torch.rand`` inside ``__call__``.

        Declaring this method is enough to make MONAI's ``CacheDataset``
        recognise the transform as non-deterministic and stop the cache
        boundary before ``MixedAimedCropd``.
        """

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Crop every key to one aimed or random patch."""
        data = dict(data)  # shallow copy — preserve original data_list entry
        seg_tensor = self._spatial_tensor(data[self._seg_key]).float()
        _, depth, height, width = seg_tensor.shape

        center: tuple[int, int, int] | None = None
        if torch.rand(1, device=seg_tensor.device).item() < self._aimed_probability:
            use_kidney = (
                torch.rand(1, device=seg_tensor.device).item()
                < self._aimed_kidney_fraction
            )
            labels = self._kidney_labels if use_kidney else self._other_target_labels
            coords_key = (
                self._kidney_coords_key if use_kidney else self._other_coords_key
            )
            coords = data.get(coords_key) if coords_key is not None else None
            center = (
                self._sample_from_coords(coords)
                if coords is not None
                else self._sample_target_center(seg_tensor, labels)
            )

        if center is None:
            center = self._sample_uniform_center(
                depth,
                height,
                width,
                device=seg_tensor.device,
            )

        patch = self._resolve_patch_size(self._patch_size, (depth, height, width))
        start_d, start_h, start_w = self._crop_starts(
            center=center,
            spatial_shape=(depth, height, width),
            patch_size=patch,
        )
        end_d = min(start_d + patch[0], depth)
        end_h = min(start_h + patch[1], height)
        end_w = min(start_w + patch[2], width)

        for raw_key in self.keys:
            key = str(raw_key)
            tensor = self._spatial_tensor(data[key]).float()
            cropped = tensor[:, start_d:end_d, start_h:end_h, start_w:end_w]
            data[key] = self._pad_to_patch(cropped, patch)

        return data


class MixedLesionMapAimedCropd(Randomizable, MapTransform):
    """Patch sampler targeting kidney/lesion voxels via the multi-label lesion map.

    Uses the lesion map labels directly: 1/2 = left/right kidney, >= 3 =
    individual lesions. Falls back to uniform crop when the lesion map is absent
    or the targeted region is empty. Reuses MixedAimedCropd static helpers for
    spatial math.
    """

    def __init__(
        self,
        keys: Sequence[str],
        lesion_map_key: str,
        patch_size: tuple[int, int, int],
        aimed_probability: float,
        aimed_kidney_fraction: float,
        kidney_coords_key: str | None = None,
        lesion_coords_key: str | None = None,
    ) -> None:
        super().__init__(keys=list(keys), allow_missing_keys=False)
        self._lesion_map_key = lesion_map_key
        self._patch_size = patch_size
        self._aimed_probability = aimed_probability
        self._aimed_kidney_fraction = aimed_kidney_fraction
        # Optional keys holding kidney/lesion voxel coords precomputed once in
        # the cached prefix (see AimedCropCoordsd). When present the per-step
        # nonzero scan over the full-resolution lesion map is skipped.
        self._kidney_coords_key = kidney_coords_key
        self._lesion_coords_key = lesion_coords_key

    def randomize(self, data: dict | None = None) -> None:
        """No-op: the crop draws its randomness in ``__call__``."""
        pass

    def _sample_lesion_map_center(
        self,
        lesion_tensor: torch.Tensor,
        use_kidney: bool,
    ) -> tuple[int, int, int] | None:
        lesion_3d = lesion_tensor[0]
        kidney_mask = (lesion_3d == LESION_MAP_KIDNEY_LABELS[0]) | (
            lesion_3d == LESION_MAP_KIDNEY_LABELS[1]
        )
        lesion_mask = lesion_3d >= LESION_MIN_LABEL

        mask = kidney_mask if use_kidney else lesion_mask
        coords = mask.nonzero(as_tuple=False)
        if coords.numel() == 0:
            # fall back to the other region
            mask = lesion_mask if use_kidney else kidney_mask
            coords = mask.nonzero(as_tuple=False)

        if coords.numel() == 0:
            return None

        idx = int(
            torch.randint(0, coords.shape[0], (1,), device=lesion_tensor.device).item()
        )
        selected = coords[idx]
        return int(selected[0].item()), int(selected[1].item()), int(selected[2].item())

    def _cached_coords(
        self, data: dict[str, object], use_kidney: bool
    ) -> tuple[object, object] | None:
        """The (primary, secondary) coord arrays cached by ``AimedCropCoordsd``.

        ``None`` when neither coords key is configured or populated, which is
        the signal to scan the full-resolution lesion map instead.
        """
        kidney_coords = (
            data.get(self._kidney_coords_key)
            if self._kidney_coords_key is not None
            else None
        )
        lesion_coords = (
            data.get(self._lesion_coords_key)
            if self._lesion_coords_key is not None
            else None
        )
        if kidney_coords is None and lesion_coords is None:
            return None
        return (
            (kidney_coords, lesion_coords)
            if use_kidney
            else (lesion_coords, kidney_coords)
        )

    def _aimed_center(self, data: dict[str, object]) -> tuple[int, int, int] | None:
        """Pick a kidney/lesion-centred patch centre, or ``None`` for uniform.

        ``None`` on any of: no lesion map, the probability roll failing, or the
        targeted region being empty in this sample.
        """
        lesion_raw = data.get(self._lesion_map_key)
        if lesion_raw is None or torch.rand(1).item() >= self._aimed_probability:
            return None

        use_kidney = torch.rand(1).item() < self._aimed_kidney_fraction
        cached = self._cached_coords(data, use_kidney)
        if cached is not None:
            # Precomputed path: primary region first, then fall back to the
            # other one — mirrors _sample_lesion_map_center's fallback.
            primary, secondary = cached
            return MixedAimedCropd._sample_from_coords(
                primary
            ) or MixedAimedCropd._sample_from_coords(secondary)

        lesion_tensor = MixedAimedCropd._spatial_tensor(lesion_raw).float()
        return self._sample_lesion_map_center(lesion_tensor, use_kidney)

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Crop every key to one lesion-map-aimed or random patch."""
        data = dict(data)

        # Determine spatial dims from first key
        first_tensor = MixedAimedCropd._spatial_tensor(data[str(self.keys[0])]).float()
        _, depth, height, width = first_tensor.shape

        center = self._aimed_center(data)
        if center is None:
            center = MixedAimedCropd._sample_uniform_center(
                depth, height, width, device=first_tensor.device
            )

        patch = MixedAimedCropd._resolve_patch_size(
            self._patch_size, (depth, height, width)
        )
        start_d, start_h, start_w = MixedAimedCropd._crop_starts(
            center=center,
            spatial_shape=(depth, height, width),
            patch_size=patch,
        )
        end_d = min(start_d + patch[0], depth)
        end_h = min(start_h + patch[1], height)
        end_w = min(start_w + patch[2], width)

        for raw_key in self.keys:
            key = str(raw_key)
            tensor = MixedAimedCropd._spatial_tensor(data[key]).float()
            cropped = tensor[:, start_d:end_d, start_h:end_h, start_w:end_w]
            data[key] = MixedAimedCropd._pad_to_patch(cropped, patch)

        return data


class AimedCropCoordsd(MapTransform):
    """Precompute target-voxel coordinates for the aimed crop samplers.

    Deterministic (not ``Randomizable``) so MONAI's ``CacheDataset`` caches its
    output: the ``nonzero`` scan over the full-resolution segmentation / lesion
    map runs once per patient during cache fill instead of on every
    ``__getitem__``. ``MixedAimedCropd`` / ``MixedLesionMapAimedCropd`` then
    sample patch centres from these ``(N, 3)`` coord tensors.

    Each spec is ``(output_key, kind, labels)`` where ``kind`` is ``"isin"``
    (voxel value in ``labels``) or ``"ge"`` (voxel value ``>= labels[0]``).
    """

    def __init__(
        self,
        source_key: str,
        specs: Sequence[tuple[str, str, Sequence[int]]],
    ) -> None:
        super().__init__(keys=[source_key], allow_missing_keys=False)
        self._source_key = source_key
        self._specs = tuple(
            (str(out_key), str(kind), tuple(int(v) for v in labels))
            for out_key, kind, labels in specs
        )

    def __call__(self, data: dict[str, object]) -> dict[str, object]:
        """Store the voxel coordinates of each label set on the sample."""
        data = dict(data)
        source = data.get(self._source_key)
        if source is None:
            # Source volume absent (e.g. no lesion map): emit no coord keys so
            # the crop falls back to its live-scan / uniform path.
            return data
        spatial = MixedAimedCropd._spatial_tensor(source).float()[0]
        for out_key, kind, labels in self._specs:
            if kind == "ge":
                mask = spatial >= float(labels[0])
            else:  # "isin"
                label_tensor = torch.tensor(labels, dtype=spatial.dtype)
                mask = torch.isin(spatial, label_tensor)
            data[out_key] = mask.nonzero(as_tuple=False)
        return data


def _interpolation_modes(
    keys: Sequence[str],
    categorical_keys: set[str],
) -> tuple[str, ...]:
    return tuple("nearest" if key in categorical_keys else "bilinear" for key in keys)


def _validate_train_transform_args(
    model_input_keys: Sequence[str], crop: CropSpec
) -> None:
    """Validate train transform configuration values."""
    if not model_input_keys:
        msg = "model_input_keys must not be empty"
        raise ValueError(msg)
    if not (0.0 <= crop.foreground_prob <= 1.0):
        msg = "crop foreground_prob must be between 0 and 1"
        raise ValueError(msg)
    if crop.strategy not in {"smart", "aimed", "aimed_lesion", "none"}:
        msg = f"Unsupported crop strategy: {crop.strategy}"
        raise ValueError(msg)
    if not (0.0 <= crop.aimed_probability <= 1.0):
        msg = "aimed_probability must be between 0 and 1"
        raise ValueError(msg)
    if not (0.0 <= crop.aimed_kidney_fraction <= 1.0):
        msg = "aimed_kidney_fraction must be between 0 and 1"
        raise ValueError(msg)


def _append_input_normalization(
    transforms: list[Any],
    normalization_method: str,
    float_input_keys: tuple[str, ...],
    percentile_stats: Mapping[str, float] | None,
    clip_to_unit_range: bool,
    ct_normalization_key: str | None = None,
    ct_normalization_min: float = -1000.0,
    ct_normalization_max: float = 2000.0,
) -> None:
    """Append configured input normalization transform(s).

    When ct_normalization_key is set, that key is clamped to [min, max] and
    scaled to [0, 1] independently; it is excluded from percentile normalization.

    Only ``global_percentile`` (one dataset-level scale per key, shared by
    input and target so physical ratios survive) and ``none`` exist. The
    former per-sample z-score mode was removed: it normalised the target with
    its own statistics, so absolute activity was unlearnable and predictions
    could only be denormalised with ground-truth numbers.
    """
    if ct_normalization_key and ct_normalization_key in float_input_keys:
        transforms.append(
            ClampNormalizeKeysd(
                keys=(ct_normalization_key,),
                min_val=ct_normalization_min,
                max_val=ct_normalization_max,
            )
        )
        float_input_keys = tuple(
            k for k in float_input_keys if k != ct_normalization_key
        )

    if normalization_method == "global_percentile" and float_input_keys:
        if percentile_stats is None:
            msg = (
                "percentile_stats must be provided for global_percentile normalization"
            )
            raise ValueError(msg)
        transforms.append(
            GlobalPercentileNormalizeKeysd(
                keys=float_input_keys,
                percentiles=percentile_stats,
                clip_to_unit_range=clip_to_unit_range,
            )
        )
        return

    if normalization_method in {"none", "global_percentile"}:
        return

    msg = f"Unsupported normalization_method: {normalization_method}"
    raise ValueError(msg)


def _append_optional_crop(
    transforms: list[Any],
    crop: CropSpec,
    required: tuple[str, ...],
    lesion_map_key: str = LESION_MAP_KEY,
) -> None:
    """Append optional crop transform based on selected strategy."""
    if not crop.enabled:
        return

    if crop.strategy == "smart":
        fg_indices_key = derived_key(crop.label_key, "fg_indices")
        bg_indices_key = derived_key(crop.label_key, "bg_indices")
        # Precompute foreground/background voxel indices once in the
        # deterministic (cached) prefix. FgBgToIndicesd is not Randomizable, so
        # CacheDataset caches its output; RandCropByPosNegLabeld (the first
        # random transform, and thus the cache boundary) then samples patch
        # centres from this lookup each step instead of re-running argwhere over
        # the full-resolution body mask on every __getitem__. That per-step
        # label scan is the crop hot-path when num_workers=0.
        transforms.append(
            FgBgToIndicesd(
                keys=crop.label_key,
                fg_postfix="_fg_indices",
                bg_postfix="_bg_indices",
                image_key=None,
            )
        )
        transforms.append(
            RandCropByPosNegLabeld(
                keys=required,
                label_key=crop.label_key,
                fg_indices_key=fg_indices_key,
                bg_indices_key=bg_indices_key,
                spatial_size=crop.patch_size,
                pos=crop.foreground_prob,
                neg=1.0 - crop.foreground_prob,
                num_samples=1,
                allow_smaller=True,
            )
        )
        transforms.append(
            SpatialPadd(
                keys=required,
                spatial_size=crop.patch_size,
                mode="constant",
            )
        )
        # Drop the precomputed index arrays before batch collation: they are
        # per-sample and variable-length, which breaks default_collate.
        transforms.append(DeleteItemsd(keys=[fg_indices_key, bg_indices_key]))
        return

    if crop.strategy == "aimed":
        kidney_coords_key = derived_key(crop.aimed_label_key, "aimed_kidney_coords")
        other_coords_key = derived_key(crop.aimed_label_key, "aimed_other_coords")
        # Precompute kidney / other target voxel coords once in the cached
        # prefix so MixedAimedCropd skips the per-step isin+nonzero scan.
        transforms.append(
            AimedCropCoordsd(
                source_key=crop.aimed_label_key,
                specs=(
                    (kidney_coords_key, "isin", crop.kidney_labels),
                    (other_coords_key, "isin", crop.other_target_labels),
                ),
            )
        )
        transforms.append(
            MixedAimedCropd(
                keys=required,
                seg_key=crop.aimed_label_key,
                patch_size=crop.patch_size,
                aimed_probability=crop.aimed_probability,
                aimed_kidney_fraction=crop.aimed_kidney_fraction,
                kidney_labels=crop.kidney_labels,
                other_target_labels=crop.other_target_labels,
                kidney_coords_key=kidney_coords_key,
                other_coords_key=other_coords_key,
            )
        )
        transforms.append(DeleteItemsd(keys=[kidney_coords_key, other_coords_key]))
        return

    if crop.strategy == "aimed_lesion":
        kidney_coords_key = derived_key(lesion_map_key, "aimed_kidney_coords")
        lesion_coords_key = derived_key(lesion_map_key, "aimed_lesion_coords")
        # Precompute kidney / lesion voxel coords once in the cached prefix so
        # MixedLesionMapAimedCropd skips the per-step nonzero scan.
        transforms.append(
            AimedCropCoordsd(
                source_key=lesion_map_key,
                specs=(
                    (kidney_coords_key, "isin", LESION_MAP_KIDNEY_LABELS),
                    (lesion_coords_key, "ge", (LESION_MIN_LABEL,)),
                ),
            )
        )
        transforms.append(
            MixedLesionMapAimedCropd(
                keys=required,
                lesion_map_key=lesion_map_key,
                patch_size=crop.patch_size,
                aimed_probability=crop.aimed_probability,
                aimed_kidney_fraction=crop.aimed_kidney_fraction,
                kidney_coords_key=kidney_coords_key,
                lesion_coords_key=lesion_coords_key,
            )
        )
        transforms.append(DeleteItemsd(keys=[kidney_coords_key, lesion_coords_key]))


def _append_model_input_assembly(
    transforms: list[Any],
    model_input_keys: Sequence[str],
    resolved_categorical_keys: set[str],
) -> None:
    """Append the canonical model-input assembly transform."""
    transforms.append(
        BuildModelInputd(
            model_input_keys=model_input_keys,
            categorical_keys=resolved_categorical_keys,
        )
    )


def build_train_transforms(
    model_input_keys: Sequence[str] = (INPUT_KEY,),
    normalization_method: str = "none",
    percentile_stats: Mapping[str, float] | None = None,
    clip_to_unit_range: bool = False,
    zero_outside_body: bool = False,
    crop: CropSpec | None = None,
    augment: AugmentSpec | None = None,
    categorical_keys: set[str] | None = None,
    lesion_map_key: str | None = None,
    npz_key_map: dict[str, str] | None = None,
    ct_normalization_key: str | None = None,
    ct_normalization_min: float = -1000.0,
    ct_normalization_max: float = 2000.0,
) -> Compose:
    """Build the training transform pipeline.

    Load, channel-first, RAS orientation, normalization (inputs and target on
    the persisted global-percentile scale), float32, the patch crop, opt-in
    spatial augmentation, then model-input assembly.

    Args:
        model_input_keys: Keys concatenated into the model input, in order.
        normalization_method: ``"none"`` or ``"global_percentile"``.
        percentile_stats: Per-key scales for ``global_percentile``.
        clip_to_unit_range: Clip normalized values to ``[0, 1]``.
        zero_outside_body: Blank float input channels outside the body mask
            after normalization; the target is untouched.
        crop: Patch sampling; default smart 64³ crops.
        augment: Spatial augmentation; default none.
        categorical_keys: Extra label keys besides the canonical ones: never
            normalized, interpolated nearest.
        lesion_map_key: Batch key of the lesion map, loaded and cropped with
            the other volumes when set.
        npz_key_map: Pipeline key → NPZ member, for flat-NPZ datasets.
        ct_normalization_key: Input key clamped to the CT window, if any.
        ct_normalization_min: Lower clamp of the CT window.
        ct_normalization_max: Upper clamp of the CT window.
    """
    crop = crop or CropSpec()
    augment = augment or AugmentSpec()
    _validate_train_transform_args(model_input_keys, crop)

    resolved_categorical_keys = _resolved_categorical_keys(categorical_keys)
    required = _required_keys(model_input_keys=model_input_keys)
    float_input_keys = _float_input_keys(
        model_input_keys=model_input_keys,
        categorical_keys=resolved_categorical_keys,
    )

    # The multi-label lesion map is an integer auxiliary volume that must be
    # loaded, reoriented, and cropped alongside the other keys so it stays
    # spatially aligned with the prediction patch for the kidney/lesion L1.
    # It is categorical (nearest interpolation) and never intensity-normalized.
    load_keys = required
    if lesion_map_key:
        resolved_categorical_keys = resolved_categorical_keys | {lesion_map_key}
        load_keys = tuple(dict.fromkeys([*required, lesion_map_key]))
    interpolation_modes = _interpolation_modes(load_keys, resolved_categorical_keys)

    train_loader: Any = (
        LoadNpzKeysd(keys=load_keys, npz_key_map=npz_key_map)
        if npz_key_map is not None
        else LoadImaged(keys=load_keys)
    )
    transforms: list[Any] = [
        train_loader,
        EnsureChannelFirstd(keys=load_keys),
        Orientationd(keys=load_keys, axcodes="RAS", labels=None),
    ]

    # The target is normalised alongside the inputs with the same persisted
    # dataset scale (consistent inverse via the stats yaml); with method
    # "none" every key stays in physical units.
    norm_keys = float_input_keys + (
        (TARGET_KEY,) if TARGET_KEY not in float_input_keys else ()
    )

    _append_input_normalization(
        transforms=transforms,
        normalization_method=normalization_method,
        float_input_keys=norm_keys,
        percentile_stats=percentile_stats,
        clip_to_unit_range=clip_to_unit_range,
        ct_normalization_key=ct_normalization_key,
        ct_normalization_min=ct_normalization_min,
        ct_normalization_max=ct_normalization_max,
    )

    # Input-only: the target keeps its raw support so losses and metrics see
    # the unchanged ground truth.
    if zero_outside_body and float_input_keys:
        transforms.append(MaskOutsideBodyd(keys=float_input_keys))

    transforms.append(EnsureTyped(keys=load_keys, dtype="float32"))

    _append_optional_crop(
        transforms=transforms,
        crop=crop,
        required=load_keys,
        lesion_map_key=lesion_map_key or LESION_MAP_KEY,
    )

    # Spatial augmentation is opt-in. Resampling augmentations (RandAffine)
    # interpolate the target and so smooth the high-frequency detail a
    # PVC/deblurring model must reproduce; keep them off unless requested.
    if augment.random_flip:
        transforms.extend(
            [
                RandFlipd(keys=load_keys, spatial_axis=0, prob=augment.flip_prob),
                RandFlipd(keys=load_keys, spatial_axis=1, prob=augment.flip_prob),
                RandFlipd(keys=load_keys, spatial_axis=2, prob=augment.flip_prob),
            ]
        )
    if augment.random_affine:
        rotate_rad = augment.affine_rotate_deg * math.pi / 180.0
        transforms.append(
            RandAffined(
                keys=load_keys,
                prob=augment.affine_prob,
                translate_range=(augment.affine_translate_voxels,) * 3,
                rotate_range=(rotate_rad,) * 3,
                mode=interpolation_modes,
                padding_mode="zeros",
            )
        )

    _append_model_input_assembly(
        transforms=transforms,
        model_input_keys=model_input_keys,
        resolved_categorical_keys=resolved_categorical_keys,
    )

    return Compose(cast(Sequence[Any], transforms))


def build_eval_transforms(
    model_input_keys: Sequence[str] = (INPUT_KEY,),
    normalization_method: str = "none",
    percentile_stats: Mapping[str, float] | None = None,
    clip_to_unit_range: bool = False,
    zero_outside_body: bool = False,
    categorical_keys: set[str] | None = None,
    lesion_map_key: str | None = None,
    npz_key_map: dict[str, str] | None = None,
    passthrough_keys: Sequence[str] = (),
    ct_normalization_key: str | None = None,
    ct_normalization_min: float = -1000.0,
    ct_normalization_max: float = 2000.0,
    fast_patch_size: Sequence[int] | None = None,
) -> Compose:
    """Build the deterministic evaluation transform pipeline.

    Applied during validation and evaluation:
    1. Load all four NIfTI volumes from disk.
    2. Ensure channel-first layout.
    3. Reorient to RAS.
    4. Float-normalise input and target.
    5. Cast all tensors to float32.

    No spatial augmentation is applied during evaluation.

    Args:
        model_input_keys: Keys concatenated into the model input, in order.
        normalization_method: ``"none"`` or ``"global_percentile"``.
        percentile_stats: Per-key scales for ``global_percentile``.
        clip_to_unit_range: Clip normalized values to ``[0, 1]``.
        zero_outside_body: Blank float input channels outside the body mask
            after normalization, keeping an unmasked copy for the input
            baseline; the target is untouched.
        categorical_keys: Extra label keys besides the canonical ones.
        lesion_map_key: Batch key of the lesion map, loaded when set.
        npz_key_map: Pipeline key → NPZ member, for flat-NPZ datasets.
        passthrough_keys: Extra arrays loaded raw under their own key.
        ct_normalization_key: Input key clamped to the CT window, if any.
        ct_normalization_min: Lower clamp of the CT window.
        ct_normalization_max: Upper clamp of the CT window.
        fast_patch_size: Append a deterministic anatomy-centred crop of this
            size (tier-1 validation), drawn from exactly the volumes
            full-volume validation uses.

    Returns:
        MONAI ``Compose`` object ready to be passed to a ``CacheDataset``.
    """
    if not model_input_keys:
        msg = "model_input_keys must not be empty"
        raise ValueError(msg)

    resolved_categorical_keys = _resolved_categorical_keys(categorical_keys)
    required = _required_keys(model_input_keys=model_input_keys)
    float_input_keys = _float_input_keys(
        model_input_keys=model_input_keys,
        categorical_keys=resolved_categorical_keys,
    )
    extra_keys = tuple(passthrough_keys) + ((lesion_map_key,) if lesion_map_key else ())
    all_keys = tuple(
        dict.fromkeys([*required, *(k for k in extra_keys if k not in required)])
    )

    eval_loader: Any = (
        LoadNpzKeysd(keys=all_keys, npz_key_map=npz_key_map)
        if npz_key_map is not None
        else LoadImaged(keys=all_keys)
    )
    transforms: list[Any] = [
        eval_loader,
        EnsureChannelFirstd(keys=all_keys),
        Orientationd(keys=all_keys, axcodes="RAS", labels=None),
    ]

    eval_norm_keys = float_input_keys + (
        (TARGET_KEY,) if TARGET_KEY not in float_input_keys else ()
    )
    _append_input_normalization(
        transforms=transforms,
        normalization_method=normalization_method,
        float_input_keys=eval_norm_keys,
        percentile_stats=percentile_stats,
        clip_to_unit_range=clip_to_unit_range,
        ct_normalization_key=ct_normalization_key,
        ct_normalization_min=ct_normalization_min,
        ct_normalization_max=ct_normalization_max,
    )

    # Mirror the training-time input masking so evaluation feeds the network
    # the same support region it was trained on — but keep an unmasked copy of
    # the primary channel first, because the evaluator scores it as the
    # baseline and a blanked baseline is not measured on the same footing as
    # the (never masked) target. Only the primary channel is copied: it is the
    # only one the baseline uses.
    if zero_outside_body and float_input_keys:
        transforms.append(
            CopyItemsd(
                keys=[float_input_keys[0]],
                times=1,
                names=[f"{float_input_keys[0]}{UNMASKED_SUFFIX}"],
            )
        )
        transforms.append(MaskOutsideBodyd(keys=float_input_keys))

    transforms.append(EnsureTyped(keys=all_keys, dtype="float32"))

    # Before the channel assembly: the crop has to reach target, seg,
    # body_mask and lesion_map as separate keys, not the stacked input.
    if fast_patch_size is not None:
        transforms.append(FixedAnatomicCropd(keys=all_keys, patch_size=fast_patch_size))

    transforms.append(
        BuildModelInputd(
            model_input_keys=model_input_keys,
            categorical_keys=resolved_categorical_keys,
        )
    )

    return Compose(cast(Sequence[Any], transforms))


def build_model_input_transforms(
    model_input_keys: Sequence[str],
    normalization_method: str,
    percentile_stats: Mapping[str, float] | None = None,
    clip_to_unit_range: bool = False,
    zero_outside_body: bool = False,
    categorical_keys: set[str] | None = None,
    ct_normalization_key: str | None = None,
    ct_normalization_min: float = -1000.0,
    ct_normalization_max: float = 2000.0,
) -> Compose:
    """Intensity pipeline for an already-loaded sample (inference / salience).

    ``build_train_transforms`` / ``build_eval_transforms`` start from paths on
    disk; ``spectro infer`` and ``spectro salience`` already hold the arrays in
    memory, so the load / channel-first / RAS stages are the caller's job and
    only the intensity stages are built here.

    Everything that touches voxel values — the CT clamp, percentile or z-score
    normalization, and the post-normalization body masking — comes from the same
    helpers the training and evaluation builders call, in the same order. A model
    therefore cannot be served preprocessing that differs from what it was
    trained on: adding a normalization step to ``_append_input_normalization``
    reaches all four callers at once.

    Expects each key in *model_input_keys* to hold a channel-first tensor, plus
    ``BODY_MASK_KEY`` when *zero_outside_body* is set.
    """
    if not model_input_keys:
        msg = "model_input_keys must not be empty"
        raise ValueError(msg)

    resolved_categorical_keys = _resolved_categorical_keys(categorical_keys)
    float_input_keys = _float_input_keys(
        model_input_keys=model_input_keys,
        categorical_keys=resolved_categorical_keys,
    )

    transforms: list[Any] = []
    _append_input_normalization(
        transforms=transforms,
        normalization_method=normalization_method,
        float_input_keys=float_input_keys,
        percentile_stats=percentile_stats,
        clip_to_unit_range=clip_to_unit_range,
        ct_normalization_key=ct_normalization_key,
        ct_normalization_min=ct_normalization_min,
        ct_normalization_max=ct_normalization_max,
    )

    if zero_outside_body and float_input_keys:
        transforms.append(MaskOutsideBodyd(keys=float_input_keys))

    transforms.append(EnsureTyped(keys=tuple(model_input_keys), dtype="float32"))

    transforms.append(
        BuildModelInputd(
            model_input_keys=model_input_keys,
            categorical_keys=resolved_categorical_keys,
        )
    )

    return Compose(cast(Sequence[Any], transforms))
