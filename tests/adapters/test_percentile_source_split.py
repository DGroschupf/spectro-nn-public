"""Normalization statistics come from the training split only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter


def _write_split(root: Path, split: str, value: float, n: int = 2) -> None:
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        np.savez(
            folder / f"p{i}.npz",
            recon_act_conc=np.full((4, 4, 4), value, dtype=np.float32),
            smi_map=np.full((4, 4, 4), value, dtype=np.float32),
            segmentation=np.ones((4, 4, 4), dtype=np.int16),
            segmentation_body=np.ones((4, 4, 4), dtype=np.int16),
        )


@pytest.fixture()
def adapter(tmp_path: Path) -> NiftiAdapter:
    _write_split(tmp_path, "train", 10.0)
    _write_split(tmp_path, "val", 1000.0)  # a val-derived scale would be ~1000
    return NiftiAdapter(
        model_input_keys=["recon_act_conc"],
        normalization_method="global_percentile",
        normalization_percentile=99.0,
        target_key="smi_map",
        seg_key="segmentation",
        body_mask_key="segmentation_body",
        output_dir=tmp_path / "out",
        train_path=tmp_path / "train",
        val_path=tmp_path / "val",
        use_body_mask_for_percentile=False,
    )


def test_scale_is_derived_from_train_only(adapter: NiftiAdapter) -> None:
    stats = adapter._ensure_percentile_stats()
    assert stats["recon_act_conc"] == pytest.approx(10.0)
    assert stats["target"] == pytest.approx(10.0)


def test_artifact_records_its_source_and_version(
    adapter: NiftiAdapter, tmp_path: Path
) -> None:
    adapter._ensure_percentile_stats()
    payload = yaml.safe_load(
        (tmp_path / "out" / "normalization_stats.yaml").read_text()
    )
    assert payload["version"] == 5
    assert payload["sources"] == ["train"]


def test_train_plus_val_artifact_is_not_reused(
    adapter: NiftiAdapter, tmp_path: Path
) -> None:
    """A v4 (train+val) artifact under the same output_dir is recomputed."""
    adapter._ensure_percentile_stats()
    path = tmp_path / "out" / "normalization_stats.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["version"] = 4
    payload["stats"]["recon_act_conc"] = 1000.0
    path.write_text(yaml.safe_dump(payload))
    fresh = NiftiAdapter(
        model_input_keys=["recon_act_conc"],
        normalization_method="global_percentile",
        normalization_percentile=99.0,
        target_key="smi_map",
        seg_key="segmentation",
        body_mask_key="segmentation_body",
        output_dir=tmp_path / "out",
        train_path=tmp_path / "train",
        val_path=tmp_path / "val",
        use_body_mask_for_percentile=False,
    )
    assert fresh._ensure_percentile_stats()["recon_act_conc"] == pytest.approx(10.0)


def test_dataset_fingerprint_ignores_the_validation_split(
    adapter: NiftiAdapter, tmp_path: Path
) -> None:
    before = adapter._dataset_fingerprint()
    _write_split(tmp_path, "val", 5.0, n=3)  # more val files, same train
    assert adapter._dataset_fingerprint() == before
