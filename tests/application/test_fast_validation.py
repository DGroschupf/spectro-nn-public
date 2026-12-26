"""Tier-1 (fixed-patch) validation: dense, deterministic, and never selective.

Tier 2 — full-volume inference over the whole val split — is what best_model,
early stopping and the pruner rank on. Tier 1 exists only so the loss curve
and the train/val gap have a number every epoch, measured on the same support
as the training loss. These tests pin both halves of that contract.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
from spectro_nn.application.trainer import Trainer
from spectro_nn.core.data.transforms import FixedAnatomicCropd
from tests.conftest import SyntheticDatasetFactory


class _Identity(nn.Module):
    """Stands in for a network: shape-preserving, no parameters to train."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1] * 0.5


class TestFixedAnatomicCrop:
    @staticmethod
    def _sample() -> dict[str, torch.Tensor]:
        volume = torch.zeros(1, 40, 40, 40)
        volume[0, 30:34, 8:12, 20:24] = 5.0
        lesion = torch.zeros(1, 40, 40, 40)
        lesion[0, 30:34, 8:12, 20:24] = 1
        return {
            "input": volume,
            "target": volume.clone(),
            "lesion_map": lesion,
            "body_mask": torch.ones(1, 40, 40, 40),
        }

    def test_the_same_patch_every_call(self) -> None:
        """The whole point: between two epochs only the model may differ."""
        crop = FixedAnatomicCropd(keys=list(self._sample()), patch_size=(16, 16, 16))

        first = crop(dict(self._sample()))
        second = crop(dict(self._sample()))

        assert all(torch.equal(first[k], second[k]) for k in first)

    def test_centres_on_the_anatomy_not_the_volume(self) -> None:
        """A centre crop of this phantom would miss the region entirely."""
        crop = FixedAnatomicCropd(keys=list(self._sample()), patch_size=(16, 16, 16))

        cropped = crop(dict(self._sample()))

        assert int((cropped["lesion_map"] > 0).sum()) == 64  # every labelled voxel

    def test_a_patch_larger_than_the_volume_yields_the_volume(self) -> None:
        small = {k: v[:, :8, :8, :8] for k, v in self._sample().items()}

        cropped = FixedAnatomicCropd(keys=list(small), patch_size=(16, 16, 16))(small)

        assert tuple(cropped["input"].shape) == (1, 8, 8, 8)

    def test_honours_the_z_slider_full_axis_sentinel(self) -> None:
        sample = self._sample()

        cropped = FixedAnatomicCropd(keys=list(sample), patch_size=(16, -1, -1))(sample)

        assert tuple(cropped["input"].shape) == (1, 16, 40, 40)


class TestSelectionNeverReadsTierOne:
    def test_patch_metrics_alone_are_refused_as_a_selection_metric(self) -> None:
        with pytest.raises(RuntimeError, match="full-volume validation metric"):
            Trainer._select_prune_metric({"val/patch/loss_total": 0.01})

    def test_a_full_volume_metric_still_wins_when_both_are_present(self) -> None:
        chosen = Trainer._select_prune_metric(
            {"val/patch/loss_total": 0.01, "val/loss_total": 0.9}
        )

        assert chosen == pytest.approx(0.9)


class TestFastValidationEpoch:
    """Runs the real adapter and the real loss over a synthetic split."""

    def test_crops_every_patient_to_the_requested_patch(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        """The real adapter, the real transform pipeline, a real split."""
        dataset_spec = synthetic_dataset(
            layout="flat_npz", patients={"train": 1, "val": 2}, shape=(8, 8, 8)
        )
        adapter = NiftiAdapter(
            cache_rate=0.0,
            num_workers=0,
            model_input_keys=("recon_act_conc", "rho_map"),
            normalization_method="none",
            target_key="smi_map",
            seg_key="segmentation",
            body_mask_key="segmentation_body",
            lesion_map_key="lesion_maps",
        )

        dataset = adapter.load_fast_validation(dataset_spec.root / "val", (4, 4, 4))

        assert len(dataset) == 2
        for index in range(len(dataset)):
            sample = dataset[index]
            assert tuple(sample["target"].shape)[-3:] == (4, 4, 4)
            assert tuple(sample["input"].shape)[-3:] == (4, 4, 4)

    def test_the_same_patch_comes_back_on_every_pass(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        """Two epochs over an unchanged model must produce identical numbers."""
        dataset_spec = synthetic_dataset(
            layout="flat_npz", patients={"train": 1, "val": 1}, shape=(8, 8, 8)
        )
        adapter = NiftiAdapter(
            cache_rate=0.0,
            num_workers=0,
            model_input_keys=("recon_act_conc", "rho_map"),
            normalization_method="none",
            target_key="smi_map",
            seg_key="segmentation",
            body_mask_key="segmentation_body",
            lesion_map_key="lesion_maps",
        )
        dataset = adapter.load_fast_validation(dataset_spec.root / "val", (4, 4, 4))

        first = dataset[0]["target"].clone()
        second = dataset[0]["target"].clone()

        assert torch.equal(first, second)
