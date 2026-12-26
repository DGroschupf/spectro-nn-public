"""Wiring tests for ``spectro eval-preds``: where the target/input keys come from."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from spectro_nn.cli import _evalpreds
from spectro_nn.cli import app as app_module
from spectro_nn.config.install_paths import eval_preds_input_cache_dir

runner = CliRunner()


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    seen: dict[str, object] = {}

    def fake_run(
        folder_preds: Path, output: Path, cnr_dilation_radius: int, **kwargs: object
    ) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(_evalpreds, "run_eval_preds", fake_run)
    return seen


def _invoke(tmp_path: Path, *overrides: str) -> None:
    result = runner.invoke(
        app_module.app,
        [
            "eval-preds",
            *overrides,
            "--folder-preds",
            str(tmp_path),
            "--output",
            str(tmp_path / "m.json"),
        ],
    )
    assert result.exit_code == 0, result.output


def test_composed_config_pins_the_trained_target_and_input(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    _invoke(tmp_path, "data.volumes.target=true_act_conc")
    assert captured["target_key"] == "true_act_conc"
    assert isinstance(captured["input_key"], str)


def test_without_overrides_keys_fall_back_to_aliases(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    _invoke(tmp_path)
    assert captured["input_key"] is None
    assert captured["target_key"] is None
    assert captured["objective_params"] is None


def test_composed_config_sets_the_objective_parameters(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    # The run's own lesion floor, not the schema default, decides which
    # lesions the per-lesion term scores.
    _invoke(tmp_path, "optimization.objective_weights.lesion_min_voxels=5")
    params = captured["objective_params"]
    assert isinstance(params, dict)
    assert params["lesion_min_voxels"] == 5.0
    assert "false_positive" in params


def test_defaults_run_one_worker_with_the_input_cache(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    _invoke(tmp_path)
    assert captured["workers"] == 1
    assert captured["input_cache_dir"] == eval_preds_input_cache_dir()


def test_workers_and_cache_flags_reach_the_run(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    _invoke(tmp_path, "--workers", "0", "--no-input-cache")
    assert captured["workers"] == 0
    assert captured["input_cache_dir"] is None


def test_bad_override_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(
        app_module.app,
        [
            "eval-preds",
            "training.num_epochz=1",
            "--folder-preds",
            str(tmp_path),
            "--output",
            str(tmp_path / "m.json"),
        ],
    )
    assert result.exit_code == 2


def test_run_config_pins_keys_and_objective_like_a_preset(
    tmp_path: Path, captured: dict[str, object]
) -> None:
    """``--config <run>/checkpoints/config.json`` re-scores with the run's own setup."""
    trained = app_module.compose_config(
        [
            "data.volumes.target=true_act_conc",
            "optimization.objective_weights.lesion_min_voxels=5",
        ],
        attach_file_log=False,
    )
    config = tmp_path / "config.json"
    config.write_text(trained.model_dump_json(), encoding="utf-8")

    _invoke(tmp_path, "--config", str(config))

    assert captured["target_key"] == "true_act_conc"
    params = captured["objective_params"]
    assert isinstance(params, dict)
    assert params["lesion_min_voxels"] == 5.0


def test_config_and_overrides_together_exit_two(tmp_path: Path) -> None:
    result = runner.invoke(
        app_module.app,
        [
            "eval-preds",
            "data.volumes.target=true_act_conc",
            "--config",
            str(tmp_path / "config.json"),
            "--folder-preds",
            str(tmp_path),
            "--output",
            str(tmp_path / "m.json"),
        ],
    )
    assert result.exit_code == 2
