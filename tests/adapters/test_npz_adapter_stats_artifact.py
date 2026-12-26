"""Tests for the ``normalization_stats.yaml`` artifact.

Round-trip (v4 payload), reuse-without-recompute, the ``_artifact_matches``
staleness matrix, the asymmetric ``None`` policy for ``dataset_fingerprint``
and ``normalized_source_keys``, and the fingerprint being ``name:size`` only.
Guards the stale-target-scale hole: ``normalized_keys`` holds the literal
``"target"`` and could not tell ``target_key=true_act_conc`` from
``target_key=smi_map``; v4 records ``normalized_source_keys`` for that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
from tests.conftest import SyntheticDatasetFactory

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


def _payload(adapter: NiftiAdapter, **overrides: object) -> dict[str, object]:
    """A payload that matches ``adapter`` exactly, with optional edits."""
    base: dict[str, object] = {
        "version": 5,
        "method": "global_percentile",
        "percentile": adapter._normalization_percentile,
        "input_keys": list(adapter._model_input_keys),
        "normalized_keys": list(adapter._percentile_keys()),
        "use_body_mask": adapter._use_body_mask_for_percentile,
        "share_input_target_scale": adapter._share_input_target_scale,
        "dataset_fingerprint": adapter._dataset_fingerprint(),
        "stats": {"recon_act_conc": 1.0, "target": 1.0},
    }
    base.update(overrides)
    return base


def test_artifact_round_trip_has_the_v5_payload_shape(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    adapter._write_percentile_artifact({"recon_act_conc": 12.0, "target": 12.0})
    payload = yaml.safe_load((tmp_path / "normalization_stats.yaml").read_text())
    assert payload["version"] == 5
    assert payload["sources"] == ["train"]
    assert payload["method"] == "global_percentile"
    assert payload["percentile"] == 99.0
    assert payload["input_keys"] == list(_INPUTS)
    assert payload["normalized_keys"] == ["recon_act_conc", "target"]
    assert payload["use_body_mask"] is True
    assert payload["share_input_target_scale"] is True
    assert payload["dataset_fingerprint"] is None
    assert payload["stats"] == {"recon_act_conc": 12.0, "target": 12.0}
    # v4 provenance: which disk key each scale came from, and the role schema.
    assert payload["normalized_source_keys"] == {
        "recon_act_conc": "recon_act_conc",
        "target": "smi_map",
    }
    assert payload["volume_schema"] == {
        "input": ["recon_act_conc", "rho_map"],
        "target": "smi_map",
        "seg": "segmentation",
        "body_mask": "segmentation_body",
        "lesion_map": "lesion_maps",
        "passthrough": [],
    }
    assert adapter._read_percentile_artifact(tmp_path / "normalization_stats.yaml") == {
        "recon_act_conc": 12.0,
        "target": 12.0,
    }


def test_matching_artifact_is_reused_without_recompute(
    synthetic_dataset: SyntheticDatasetFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
    out = tmp_path / "out"
    _adapter(out, ds.root)._ensure_percentile_stats()

    def boom(*_: object, **__: object) -> dict[str, float]:
        raise AssertionError("recompute must not run")

    monkeypatch.setattr(
        "spectro_nn.adapters.npz_nifti_adapter._compute_global_percentiles", boom
    )
    stats = _adapter(out, ds.root)._ensure_percentile_stats()
    assert set(stats) == {"recon_act_conc", "target"}


def test_pre_v5_artifact_is_recomputed_from_train_only(
    synthetic_dataset: SyntheticDatasetFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Artifacts older than v5 were computed over train+val — never reused."""
    ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
    out = tmp_path / "out"
    adapter = _adapter(out, ds.root)
    payload = _payload(adapter, version=3, stats={"recon_act_conc": 5.0, "target": 5.0})
    out.mkdir()
    (out / "normalization_stats.yaml").write_text(yaml.safe_dump(payload))

    seen: dict[str, object] = {}

    def fake_compute(**kwargs: object) -> dict[str, float]:
        seen.update(kwargs)
        return {"recon_act_conc": 7.0, "target": 7.0}

    monkeypatch.setattr(
        "spectro_nn.adapters.npz_nifti_adapter._compute_global_percentiles",
        fake_compute,
    )
    assert adapter._ensure_percentile_stats() == {"recon_act_conc": 7.0, "target": 7.0}
    # Only the training split feeds the statistics.
    data_lists = seen["data_lists"]
    assert isinstance(data_lists, list) and len(data_lists) == 1


def test_stale_artifact_triggers_recompute(
    synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
) -> None:
    ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
    out = tmp_path / "out"
    adapter = _adapter(out, ds.root)
    out.mkdir()
    (out / "normalization_stats.yaml").write_text(
        yaml.safe_dump(
            _payload(
                adapter,
                percentile=50.0,
                stats={"recon_act_conc": 999.0, "target": 999.0},
            )
        )
    )
    stats = adapter._ensure_percentile_stats()
    assert stats["recon_act_conc"] != 999.0


class TestArtifactMatches:
    def test_identical_provenance_matches(self, tmp_path: Path) -> None:
        adapter = _adapter(tmp_path)
        assert adapter._artifact_matches(_payload(adapter)) is True

    @pytest.mark.parametrize(
        "edit",
        [
            {"method": "none"},
            {"percentile": 99.9},
            {"input_keys": ["recon_act_conc"]},
            {"input_keys": ["rho_map", "recon_act_conc"]},
            {"normalized_keys": ["recon_act_conc"]},
            {"use_body_mask": False},
            {"share_input_target_scale": False},
        ],
        ids=lambda e: next(iter(e)),
    )
    def test_any_provenance_change_is_a_mismatch(
        self, tmp_path: Path, edit: dict[str, object]
    ) -> None:
        adapter = _adapter(tmp_path)
        assert adapter._artifact_matches(_payload(adapter, **edit)) is False

    def test_missing_fingerprint_in_payload_is_not_a_mismatch(
        self, synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
        adapter = _adapter(tmp_path, ds.root)
        assert adapter._dataset_fingerprint() is not None
        assert adapter._artifact_matches(_payload(adapter, dataset_fingerprint=None))

    def test_unavailable_splits_ignore_a_stored_fingerprint(
        self, tmp_path: Path
    ) -> None:
        adapter = _adapter(tmp_path)
        assert adapter._dataset_fingerprint() is None
        assert adapter._artifact_matches(_payload(adapter, dataset_fingerprint="abc"))

    def test_differing_fingerprints_are_a_mismatch(
        self, synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
        adapter = _adapter(tmp_path, ds.root)
        assert not adapter._artifact_matches(
            _payload(adapter, dataset_fingerprint="0000000000000000")
        )

    def test_changed_target_key_invalidates_the_artifact(self, tmp_path: Path) -> None:
        """``normalized_keys`` holds the literal ``"target"``; before v4 an
        artifact computed for ``true_act_conc`` was reused for ``smi_map``.
        """
        writer = _adapter(
            tmp_path, target_key="true_act_conc", share_input_target_scale=False
        )
        writer._write_percentile_artifact({"recon_act_conc": 1.0, "target": 2.0})
        payload = yaml.safe_load((tmp_path / "normalization_stats.yaml").read_text())

        reader = _adapter(
            tmp_path, target_key="smi_map", share_input_target_scale=False
        )
        assert reader._percentile_keys() == writer._percentile_keys()
        assert reader._artifact_matches(payload) is False

    def test_artifact_without_source_keys_matches_when_the_rest_agrees(
        self, tmp_path: Path
    ) -> None:
        """Mirror of the fingerprint policy: absent provenance is not a mismatch."""
        adapter = _adapter(tmp_path)
        payload = _payload(adapter)
        assert "normalized_source_keys" not in payload
        assert adapter._artifact_matches(payload) is True

    def test_volume_schema_is_provenance_only(self, tmp_path: Path) -> None:
        """A different (non-normalized) role, e.g. lesion_map, must not invalidate."""
        adapter = _adapter(tmp_path)
        payload = _payload(
            adapter,
            normalized_source_keys=adapter._normalized_source_keys(),
            volume_schema={**adapter._volume_schema_provenance(), "lesion_map": None},
        )
        assert adapter._artifact_matches(payload) is True

    def test_changed_input_source_is_a_mismatch(self, tmp_path: Path) -> None:
        adapter = _adapter(tmp_path)
        payload = _payload(
            adapter,
            normalized_source_keys={
                "recon_act_conc": "recon_noisy_act_conc",
                "target": "smi_map",
            },
        )
        assert adapter._artifact_matches(payload) is False


class TestDatasetFingerprint:
    def test_none_without_split_paths(self, tmp_path: Path) -> None:
        assert _adapter(tmp_path)._dataset_fingerprint() is None

    def test_none_when_splits_hold_no_npz(self, tmp_path: Path) -> None:
        (tmp_path / "train").mkdir()
        (tmp_path / "val").mkdir()
        assert _adapter(tmp_path, tmp_path)._dataset_fingerprint() is None

    def test_is_name_and_size_only(
        self, synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1})
        adapter = _adapter(tmp_path, ds.root)
        before = adapter._dataset_fingerprint()
        assert before is not None and len(before) == 16

        # Same name + same byte size, different contents -> same fingerprint.
        target = ds.patient_files("train")[0]
        with np.load(target) as loaded:
            members = {k: loaded[k] for k in loaded.files}
        members["smi_map"] = members["smi_map"] * 2.0
        np.savez(target, **members)
        assert adapter._dataset_fingerprint() == before

        # Rename -> different fingerprint.
        target.rename(target.with_name("renamed.npz"))
        assert adapter._dataset_fingerprint() != before
