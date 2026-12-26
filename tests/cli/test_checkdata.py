"""Wiring tests for ``spectro check-data`` and its helper module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from spectro_nn.cli import app as app_module
from spectro_nn.cli._checkdata import resolve_path_splits
from tests.conftest import SyntheticDatasetFactory

runner = CliRunner()


class TestResolvePathSplits:
    def test_root_with_split_dirs_checks_all_three(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1, "test": 1})
        splits = resolve_path_splits(ds.root)
        assert set(splits) == {"train", "val", "eval"}
        assert splits["eval"] == ds.root / "test"

    def test_split_filter_accepts_both_spellings(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1, "test": 1})
        assert set(resolve_path_splits(ds.root, ["eval"])) == {"eval"}
        assert set(resolve_path_splits(ds.root, ["test", "train"])) == {"eval", "train"}

    def test_bare_split_dir_is_one_split_named_after_it(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1})
        assert resolve_path_splits(ds.split_path("train")) == {
            "train": ds.split_path("train")
        }

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            resolve_path_splits(tmp_path / "nope")


class TestCommand:
    def test_clean_path_exits_zero_and_leads_with_the_role_table(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 2, "val": 1, "test": 1})
        result = runner.invoke(
            app_module.app, ["check-data", "--path", str(ds.root), "--mode", "full"]
        )
        assert result.exit_code == 0, result.output
        assert "role -> disk key" in result.output
        assert "eval: 1 patients" in result.output

    def test_broken_path_exits_one_with_a_readable_report(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 3},
            per_patient={
                "train/patient_001": {"omit": ("target",)},
                "train/patient_002": {"corrupt": {"body_mask": "zeros"}},
            },
        )
        result = runner.invoke(
            app_module.app, ["check-data", "--path", str(ds.split_path("train"))]
        )
        assert result.exit_code == 1
        assert "missing_key (1)" in result.output
        assert "empty_body_mask (1)" in result.output
        assert "patient_001" in result.output and "patient_002" in result.output
        assert "data.check.mode=keys / off" in result.output

    def test_json_output(self, synthetic_dataset: SyntheticDatasetFactory) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1})
        result = runner.invoke(
            app_module.app,
            ["check-data", "--path", str(ds.split_path("train")), "--json"],
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["n_errors"] == 0
        assert payload["patients_seen"] == {"train": 1}

    def test_strict_turns_warnings_into_failure(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 1, "val": 1, "test": 1})
        overrides = [
            f"+data.train_path={ds.split_path('train')}",
            f"+data.val_path={ds.split_path('val')}",
            f"+data.eval_path={ds.split_path('test')}",
            "data.check.target_value_range=[1000,2000]",
        ]
        ok = runner.invoke(app_module.app, ["check-data", *overrides])
        assert ok.exit_code == 0, ok.output
        assert "value_range_gap" in ok.output
        strict = runner.invoke(app_module.app, ["check-data", *overrides, "--strict"])
        assert strict.exit_code == 1

    def test_composed_config_uses_its_split_paths_and_schema(
        self, synthetic_dataset: SyntheticDatasetFactory, tmp_path: Path
    ) -> None:
        ds = synthetic_dataset("flat_npz", {"train": 2, "val": 1, "test": 1})
        result = runner.invoke(
            app_module.app,
            [
                "check-data",
                f"+data.train_path={ds.split_path('train')}",
                f"+data.val_path={ds.split_path('val')}",
                f"+data.eval_path={ds.split_path('test')}",
                "--split",
                "train",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "train: 2 patients" in result.output
        assert "val:" not in result.output
        assert "target       smi_map" in result.output
        # validate-style: no run.log was created in the composed output_dir.
        assert not list(tmp_path.rglob("run.log"))

    def test_bad_override_exits_two(self) -> None:
        result = runner.invoke(app_module.app, ["check-data", "training.num_epochz=1"])
        assert result.exit_code == 2

    def test_missing_path_exits_two(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app_module.app, ["check-data", "--path", str(tmp_path / "nope")]
        )
        assert result.exit_code == 2
