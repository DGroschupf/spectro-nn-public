"""Tests for global-percentile statistics.

Guards the first-member bug: ``_source_key_map`` used to have no entry for
model input keys, so ``_compute_global_percentiles`` loaded them with
``npz_key=None`` and ``_load_volume`` fell through to ``files[0]`` — whichever
array happened to be written first. With ``share_input_target_scale=True``
(default) that number was then copied onto the target scale as well.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectro_nn.adapters.npz_nifti_adapter import (
    NiftiAdapter,
    _build_data_list,
    _compute_global_percentiles,
)
from tests.conftest import SyntheticDatasetFactory, write_npz_patient

_INPUTS = ("recon_act_conc", "rho_map")


def _adapter(out: Path, ds_root: Path | None = None, **kw: object) -> NiftiAdapter:
    kwargs: dict[str, object] = {
        "model_input_keys": _INPUTS,
        "normalization_method": "global_percentile",
        "normalization_percentile": 99.0,
        "target_key": "smi_map",
        "seg_key": "segmentation",
        "body_mask_key": "segmentation_body",
        "lesion_map_key": "lesion_maps",
        "ct_normalization_key": "rho_map",
        "output_dir": out,
    }
    if ds_root is not None:
        kwargs["train_path"] = ds_root / "train"
        kwargs["val_path"] = ds_root / "val"
    kwargs.update(kw)
    return NiftiAdapter(**kwargs)  # type: ignore[arg-type]


def _data_lists(adapter: NiftiAdapter, root: Path) -> list[list[dict[str, str]]]:
    return [
        _build_data_list(
            root / split,
            model_input_keys=adapter._model_input_keys,
            required_file_keys=adapter._required_file_keys(),
            source_key_map=adapter._source_key_map(),
            required_flat_npz_keys=adapter._required_source_keys(),
        )
        for split in ("train", "val")
    ]


def test_percentile_keys_mix_disk_input_keys_with_the_canonical_target(
    tmp_path: Path,
) -> None:
    """``_percentile_keys`` returns disk input keys plus canonical ``target``."""
    adapter = _adapter(tmp_path)
    assert adapter._percentile_keys() == ("recon_act_conc", "target")


def test_percentile_for_input_key_reads_the_input_even_when_rho_map_is_first(
    synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
) -> None:
    """``recon_act_conc`` statistics come from ``recon_act_conc``.

    ``rho_map`` (HU, −1000…2000) is written before ``recon_act_conc``
    (0…40). Before the fix the input percentile was read from ``files[0]``
    and landed in the hundreds; it must sit inside the activity range.
    """
    ds = synthetic_dataset(
        "flat_npz",
        {"train": 2, "val": 1},
        key_order=("input_1", "input_0", "target", "seg", "body_mask", "lesion_map"),
    )
    adapter = _adapter(tmp_path / "out", ds.root)
    stats = _compute_global_percentiles(
        _data_lists(adapter, ds.root),
        keys=adapter._percentile_keys(),
        percentile=99.0,
        source_key_map=adapter._source_key_map(),
        body_mask_key="body_mask",
    )
    assert 0.0 < stats["recon_act_conc"] <= 40.0


def test_percentile_is_correct_when_the_input_happens_to_be_first(
    synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
) -> None:
    """The masking condition: with ``recon_act_conc`` first the bug is invisible."""
    ds = synthetic_dataset(
        "flat_npz",
        {"train": 2, "val": 1},
        key_order=("input_0", "input_1", "target", "seg", "body_mask", "lesion_map"),
    )
    adapter = _adapter(tmp_path / "out", ds.root)
    stats = _compute_global_percentiles(
        _data_lists(adapter, ds.root),
        keys=adapter._percentile_keys(),
        percentile=99.0,
        source_key_map=adapter._source_key_map(),
        body_mask_key="body_mask",
    )
    assert 0.0 < stats["recon_act_conc"] <= 40.0


def test_shared_scale_copies_the_primary_input_scale_onto_the_target(
    synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
) -> None:
    """End-to-end through the adapter: target scale == primary input scale.

    Before the fix ``recon_act_conc`` read ``rho_map`` and the shared-scale
    policy propagated that HU-range number onto ``target``.
    """
    ds = synthetic_dataset(
        "flat_npz",
        {"train": 2, "val": 1},
        key_order=("input_1", "input_0", "target", "seg", "body_mask", "lesion_map"),
    )
    adapter = _adapter(tmp_path / "out", ds.root, share_input_target_scale=True)
    stats = adapter._ensure_percentile_stats()
    assert stats["target"] == stats["recon_act_conc"]
    assert 0.0 < stats["target"] <= 40.0


def test_apply_shared_target_scale_is_a_no_op_when_disabled(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, share_input_target_scale=False)
    stats = {"recon_act_conc": 12.0, "target": 3.0}
    assert adapter._apply_shared_target_scale(dict(stats)) == stats


def test_apply_shared_target_scale_skips_the_ct_key(tmp_path: Path) -> None:
    """The primary key is the first non-CT float input."""
    adapter = _adapter(tmp_path, model_input_keys=("rho_map", "recon_act_conc"))
    stats = {"recon_act_conc": 12.0, "target": 3.0}
    assert adapter._apply_shared_target_scale(stats)["target"] == 12.0


def test_body_mask_restricts_the_percentile_to_body_voxels(tmp_path: Path) -> None:
    """Huge values outside the body must not move the body-masked percentile."""
    shape = (8, 8, 8)
    recon = np.full(shape, 10.0, dtype=np.float32)
    body = np.zeros(shape, dtype=np.float32)
    body[2:6, 2:6, 2:6] = 1.0
    recon[body == 0] = 1e6
    (tmp_path / "train").mkdir()
    write_npz_patient(
        tmp_path / "train" / "p.npz",
        disk_keys={
            "input": ["dummy"],
            "target": "smi_map",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
            "lesion_map": None,
        },
        extra={"recon_act_conc": recon},
    )
    # Overwrite the body mask with the crafted one.
    with np.load(tmp_path / "train" / "p.npz") as loaded:
        members = {k: loaded[k] for k in loaded.files}
    members["segmentation_body"] = body
    np.savez(tmp_path / "train" / "p.npz", **members)

    entry = {
        "recon_act_conc": str(tmp_path / "train" / "p.npz"),
        "body_mask": str(tmp_path / "train" / "p.npz"),
    }
    source_map = {"recon_act_conc": "recon_act_conc", "body_mask": "segmentation_body"}
    masked = _compute_global_percentiles(
        [[entry]], ("recon_act_conc",), 99.0, source_map, body_mask_key="body_mask"
    )
    unmasked = _compute_global_percentiles(
        [[entry]], ("recon_act_conc",), 99.0, source_map, body_mask_key=None
    )
    assert masked["recon_act_conc"] == 10.0
    assert unmasked["recon_act_conc"] == 1e6
