"""Tests for the dataset precheck use case (``application/data_precheck.py``)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from spectro_nn.application.data_precheck import (
    DatasetCheckError,
    DatasetCheckReport,
    inspect_splits,
    policy_from_config,
    reset_precheck_cache,
    run_dataset_precheck,
    split_paths_from_config,
)
from spectro_nn.config.experiment import DatasetSchema, ExperimentConfig
from spectro_nn.core.dataset_checks import DatasetIssue, Severity, SplitInspection
from tests.conftest import SyntheticDataset, SyntheticDatasetFactory, TinyConfigFactory


class _FakePort:
    """Returns canned inspections; records every call."""

    def __init__(self, issues: dict[str, list[DatasetIssue]] | None = None) -> None:
        self.issues = issues or {}
        self.calls: list[tuple[str, Path, str, int]] = []

    def inspect_split(
        self,
        split: str,
        root: Path,
        schema: DatasetSchema,
        *,
        mode: str,
        max_patients: int,
        policy: object,
    ) -> SplitInspection:
        self.calls.append((split, root, mode, max_patients))
        return SplitInspection(split, 3, 2, tuple(self.issues.get(split, [])))


def _issue(
    code: str, split: str = "train", severity: Severity = Severity.ERROR
) -> DatasetIssue:
    return DatasetIssue(severity, code, split, "patient_000", f"{code} happened")


@pytest.fixture(autouse=True)
def _clean_cache() -> None:
    reset_precheck_cache()


@pytest.fixture
def config(
    synthetic_dataset: SyntheticDatasetFactory,
    tiny_experiment_config: TinyConfigFactory,
) -> ExperimentConfig:
    ds: SyntheticDataset = synthetic_dataset(
        "flat_npz", {"train": 2, "val": 1, "test": 1}
    )
    return ExperimentConfig.model_validate(
        tiny_experiment_config("volumes", dataset=ds)
    )


class TestRunDatasetPrecheck:
    def test_off_returns_none_without_touching_the_port(
        self, config: ExperimentConfig
    ) -> None:
        config.data.check.mode = "off"  # type: ignore[assignment]
        port = _FakePort()
        assert run_dataset_precheck(config, port) is None
        assert port.calls == []

    def test_unwired_port_skips_with_a_warning(
        self, config: ExperimentConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="spectro_nn.application.data_precheck"):
            assert run_dataset_precheck(config, None) is None
        assert any("no DatasetCheckPort" in r.getMessage() for r in caplog.records)

    def test_clean_report_is_returned_for_the_configured_splits(
        self, config: ExperimentConfig
    ) -> None:
        port = _FakePort()
        report = run_dataset_precheck(config, port)
        assert report is not None and report.ok
        assert report.splits_checked == ("train", "val")
        assert [c[0] for c in port.calls] == ["train", "val"]
        assert port.calls[0][1] == config.data.train_path
        assert port.calls[0][2:] == ("schema", 8)
        assert report.role_keys["target"] == "smi_map"
        assert report.patients_seen == {"train": 3, "val": 3}

    def test_errors_raise_with_a_rendered_report(
        self, config: ExperimentConfig
    ) -> None:
        port = _FakePort({"train": [_issue("missing_key"), _issue("nan")]})
        with pytest.raises(DatasetCheckError, match="missing_key") as excinfo:
            run_dataset_precheck(config, port)
        assert "role -> disk key" in str(excinfo.value)
        assert excinfo.value.report.errors[0].code == "missing_key"

    def test_warnings_only_pass_unless_fail_on_warning(
        self, config: ExperimentConfig
    ) -> None:
        port = _FakePort(
            {"train": [_issue("value_range_gap", severity=Severity.WARNING)]}
        )
        report = run_dataset_precheck(config, port)
        assert report is not None and report.ok and len(report.warnings) == 1
        config.data.check.fail_on_warning = True
        with pytest.raises(DatasetCheckError):
            run_dataset_precheck(config, port, force=True)

    def test_memoized_across_calls_with_the_same_key(
        self, config: ExperimentConfig
    ) -> None:
        port = _FakePort()
        run_dataset_precheck(config, port)
        run_dataset_precheck(config, port)
        assert len(port.calls) == 2  # train + val, once
        run_dataset_precheck(config, port, force=True)
        assert len(port.calls) == 4

    def test_cache_key_includes_the_schema(self, config: ExperimentConfig) -> None:
        port = _FakePort()
        run_dataset_precheck(config, port)
        assert config.data.volumes is not None
        config.data.volumes.target = "true_act_conc"
        run_dataset_precheck(config, port)
        assert len(port.calls) == 4

    def test_explicit_splits_override_the_config(
        self, config: ExperimentConfig
    ) -> None:
        port = _FakePort()
        report = run_dataset_precheck(config, port, splits=["eval"])
        assert report is not None
        assert report.splits_checked == ("eval",)
        assert port.calls[0][1] == config.data.eval_path


class TestPolicyFromConfig:
    def test_defaults_derive_from_schema_and_cropping(
        self, config: ExperimentConfig
    ) -> None:
        policy = policy_from_config(config)
        assert policy.kidney_labels == tuple(config.cropping.kidney_labels)
        assert policy.allow_all_zero_keys == {
            "segmentation",
            "segmentation_body",
            "lesion_maps",
        }
        assert policy.target_value_range is None

    def test_explicit_allow_all_zero_roles_map_to_disk_keys(
        self, config: ExperimentConfig
    ) -> None:
        config.data.check.allow_all_zero_roles = ["seg"]
        assert policy_from_config(config).allow_all_zero_keys == {"segmentation"}

    def test_ct_window_is_carried_over_when_enabled(
        self, config: ExperimentConfig
    ) -> None:
        assert policy_from_config(config).clamp_window is None  # ct off by default
        config.input_normalization.ct.enabled = True
        config.input_normalization.ct.key = "rho_map"
        config.input_normalization.ct.min_val = 0.0
        config.input_normalization.ct.max_val = 2.7
        policy = policy_from_config(config)
        assert policy.clamp_window_key == "rho_map"
        assert policy.clamp_window == (0.0, 2.7)

    def test_ct_window_ignored_for_a_key_the_pipeline_never_clamps(
        self, config: ExperimentConfig
    ) -> None:
        """``_append_input_normalization`` only clamps *float input* keys."""
        config.input_normalization.ct.enabled = True
        config.input_normalization.ct.key = "not_an_input"
        assert policy_from_config(config).clamp_window is None
        assert config.data.volumes is not None
        seg_key = config.data.volumes.seg
        config.data.volumes.input = [*config.data.volumes.input, seg_key]
        config.input_normalization.ct.key = seg_key  # categorical: not clamped
        assert policy_from_config(config).clamp_window is None

    def test_split_paths(self, config: ExperimentConfig) -> None:
        paths = split_paths_from_config(config)
        assert set(paths) == {"train", "val"}
        assert (
            split_paths_from_config(config, ["train", "eval"])["eval"]
            == config.data.eval_path
        )


class TestReport:
    def _report(self, issues: list[DatasetIssue]) -> DatasetCheckReport:
        port = _FakePort({"train": issues})
        return inspect_splits(
            {"train": Path("/x")}, DatasetSchema(target="smi_map"), port
        )

    def test_render_leads_with_the_role_table_and_truncates(self) -> None:
        issues = [_issue("nan") for _ in range(7)]
        text = self._report(issues).render(max_per_code=5)
        lines = text.splitlines()
        assert lines[1].strip() == "role -> disk key"
        assert any("target       smi_map" in line for line in lines)
        assert "nan (7)" in text
        assert "… and 2 more" in text
        assert "data.check.mode=keys / off" in text

    def test_to_dict_round_trips_through_json(self) -> None:
        import json

        payload = self._report(
            [_issue("nan"), _issue("gap", severity=Severity.WARNING)]
        ).to_dict()
        loaded = json.loads(json.dumps(payload))
        assert loaded["n_errors"] == 1 and loaded["n_warnings"] == 1
        assert loaded["issues"][0]["severity"] == "error"
        assert loaded["role_keys"]["target"] == "smi_map"
        assert loaded["patients_seen"] == {"train": 3}

    def test_error_message_counts_by_code(self) -> None:
        report = self._report([_issue("nan"), _issue("nan"), _issue("inf")])
        message = str(DatasetCheckError(report))
        assert message.startswith("Dataset check failed (3 errors: nan×2, inf×1)")


def test_end_to_end_with_the_real_inspector(
    synthetic_dataset: SyntheticDatasetFactory,
    tiny_experiment_config: TinyConfigFactory,
) -> None:
    from spectro_nn.adapters.dataset_inspector import NpzDatasetInspector

    ds = synthetic_dataset(
        "flat_npz",
        {"train": 3, "val": 2},
        per_patient={"val/patient_001": {"omit": ("body_mask",)}},
    )
    config = ExperimentConfig.model_validate(
        tiny_experiment_config("volumes", dataset=ds)
    )
    with pytest.raises(DatasetCheckError) as excinfo:
        run_dataset_precheck(config, NpzDatasetInspector())
    (error,) = excinfo.value.report.errors
    assert (error.split, error.patient, error.code) == (
        "val",
        "patient_001",
        "missing_key",
    )
    assert "segmentation_body" in error.message


def test_end_to_end_ct_window_mismatch_is_reported(
    synthetic_dataset: SyntheticDatasetFactory,
    tiny_experiment_config: TinyConfigFactory,
) -> None:
    """Config → policy → inspector → rule, on a window in the wrong unit.

    The synthetic ``rho_map`` is HU-like; the density window clamps nearly
    every voxel onto the 0/1 rails. Warnings only — the run is not blocked.
    """
    from spectro_nn.adapters.dataset_inspector import NpzDatasetInspector

    ds = synthetic_dataset("flat_npz", {"train": 2})
    config = ExperimentConfig.model_validate(
        tiny_experiment_config("volumes", dataset=ds)
    )
    config.data.check.splits = ["train"]
    config.input_normalization.ct.enabled = True
    config.input_normalization.ct.key = "rho_map"
    report = run_dataset_precheck(config, NpzDatasetInspector())
    assert report is not None and report.ok
    assert {i.code for i in report.warnings} == {"norm_window_clipping"}
    assert "rho_map" in report.warnings[0].message


def test_mock_port_is_passed_through(config: ExperimentConfig) -> None:
    port = MagicMock()
    port.inspect_split.return_value = SplitInspection("train", 1, 1, ())
    run_dataset_precheck(config, port, splits=["train"])
    port.inspect_split.assert_called_once()
