"""Default test split for the Evaluate page, from a model's catalog config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectro_nn.config import data_locations
from spectro_ui import config as ui_config


@pytest.fixture
def local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "local"
    monkeypatch.setattr(
        data_locations,
        "detect_locations",
        lambda: {"training_data_root": str(root), "training_data": "default_ds"},
    )
    return root


def test_existing_eval_path_wins(tmp_path: Path, local_root: Path) -> None:
    eval_dir = tmp_path / "custom_test"
    eval_dir.mkdir()
    (local_root / "ds" / "test").mkdir(parents=True)
    cfg = {"data": {"eval_path": str(eval_dir), "training_data": "ds"}}

    assert ui_config.model_test_data_dir(cfg) == eval_dir


def test_remote_eval_path_resolves_dataset_locally(local_root: Path) -> None:
    local_test = local_root / "ds" / "test"
    local_test.mkdir(parents=True)
    cfg = {
        "data": {
            "eval_path": "/cluster/data/ds/test",
            "training_data_root": "/cluster/data",
            "training_data": "ds",
        }
    }

    assert ui_config.model_test_data_dir(json.dumps(cfg)) == local_test


def test_flat_catalog_params_resolve_dataset_locally(local_root: Path) -> None:
    """The catalog stores ``data_*`` params flat, not a nested ``data`` block."""
    local_test = local_root / "ds" / "test"
    local_test.mkdir(parents=True)
    cfg = {"data_eval_path": "/cluster/data/ds/test", "model": "unet"}

    assert ui_config.model_test_data_dir(json.dumps(cfg)) == local_test


def test_missing_dataset_keeps_the_trained_with_path(local_root: Path) -> None:
    cfg = {"data": {"eval_path": "/nowhere/test", "training_data": "missing"}}

    assert ui_config.model_test_data_dir(cfg) == Path("/nowhere/test")
    assert ui_config.model_test_data_dir({"data_eval_path": "/nowhere/test"}) == (
        Path("/nowhere/test")
    )


def test_falls_back_to_machine_default(local_root: Path) -> None:
    assert ui_config.model_test_data_dir({"data": {}}) == (
        local_root / "default_ds" / "test"
    )
    assert ui_config.model_test_data_dir(None) == local_root / "default_ds" / "test"
    assert ui_config.model_test_data_dir("not json") == (
        local_root / "default_ds" / "test"
    )
