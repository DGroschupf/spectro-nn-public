"""Wiring tests for the unified ``spectro`` Typer app.

These check that each subcommand composes the config and dispatches to the
right runner / module with the parsed arguments — the heavy compute is mocked.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from spectro_nn.cli import app as app_module

runner = CliRunner()


@pytest.fixture
def mock_runner(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the application runner so commands never touch real compute."""
    fake = MagicMock()
    fake.run_training.return_value = MagicMock(train_loss=0.5)
    fake.run_evaluation.return_value = MagicMock(ssim=0.9, dice=0.8, vaa=95.0)
    fake.run_optimization.return_value = {"objective": 0.1}
    monkeypatch.setattr(app_module, "_build_runner", lambda _config: fake)
    return fake


def test_help_lists_all_subcommands() -> None:
    result = runner.invoke(app_module.app, ["--help"])
    assert result.exit_code == 0
    for cmd in (
        "train",
        "infer-eval",
        "optimize",
        "infer",
        "eval-preds",
        "dosimetry",
        "check-data",
        "manual",
    ):
        assert cmd in result.output


def test_train_composes_and_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    # ``train`` routes through the distributed launcher, not ``_build_runner``.
    fake_launch = MagicMock(return_value=MagicMock(train_loss=0.5))
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        fake_launch,
    )
    result = runner.invoke(
        app_module.app, ["train", "+experiment=archived/exp1_unet_l1_leg"]
    )
    assert result.exit_code == 0
    fake_launch.assert_called_once()
    # The composed config carries the preset's model.
    (config,), _ = fake_launch.call_args
    assert config.model.name.value == "unet"


def _write_resume_config(output_dir: Path) -> None:
    """Write a minimal valid config.json as a prior ``spectro train`` run would.

    Mirrors ``Trainer._save_config_json``: ``json.dump`` on the ``mode="json"``
    dump, not ``model_dump_json()`` — the latter nulls out ``float("inf")``
    fields (e.g. ``training.gradient_clip_norm``'s default), which stdlib
    ``json`` preserves as the non-standard ``Infinity`` literal on write and
    reads back correctly on load.
    """
    import json

    from spectro_nn.config.experiment import ExperimentConfig

    config = ExperimentConfig.model_validate(
        {
            "runtime": {"device": "cpu"},
            "data": {
                "output_dir": str(output_dir),
                "train_path": str(output_dir / "train"),
                "val_path": str(output_dir / "val"),
                "eval_path": str(output_dir / "eval"),
            },
        }
    )
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (checkpoint_dir / "config.json").open("w") as f:
        json.dump(config.model_dump(mode="json"), f, default=str)


def test_train_resume_reads_saved_config_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--resume rebuilds the prior run's own config instead of Hydra groups."""
    _write_resume_config(tmp_path)
    fake_launch = MagicMock(return_value=MagicMock(train_loss=0.5, preempted=False))
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        fake_launch,
    )

    result = runner.invoke(app_module.app, ["train", "--resume", str(tmp_path)])

    assert result.exit_code == 0
    fake_launch.assert_called_once()
    (config,), kwargs = fake_launch.call_args
    assert config.data.output_dir == tmp_path
    assert kwargs["resume"] is True


def test_train_resume_accepts_latest_pt_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pointing --resume at checkpoints/latest.pt resolves to its output_dir."""
    _write_resume_config(tmp_path)
    fake_launch = MagicMock(return_value=MagicMock(train_loss=0.5, preempted=False))
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        fake_launch,
    )
    latest_pt = tmp_path / "checkpoints" / "latest.pt"
    latest_pt.write_bytes(b"")

    result = runner.invoke(app_module.app, ["train", "--resume", str(latest_pt)])

    assert result.exit_code == 0
    (config,), _ = fake_launch.call_args
    assert config.data.output_dir == tmp_path


def test_train_resume_applies_extra_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extra Hydra-style overrides still layer on top of the saved config."""
    _write_resume_config(tmp_path)
    fake_launch = MagicMock(return_value=MagicMock(train_loss=0.5, preempted=False))
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        fake_launch,
    )

    result = runner.invoke(
        app_module.app,
        ["train", "--resume", str(tmp_path), "training.num_epochs=77"],
    )

    assert result.exit_code == 0
    (config,), _ = fake_launch.call_args
    assert config.training.num_epochs == 77


def test_train_resume_configures_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resumed run logs INFO like a fresh one, not only warnings."""
    _write_resume_config(tmp_path)
    configure = MagicMock()
    monkeypatch.setattr(app_module, "configure_logging", configure)
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        MagicMock(return_value=MagicMock(train_loss=0.5, preempted=False)),
    )

    result = runner.invoke(app_module.app, ["train", "--resume", str(tmp_path)])

    assert result.exit_code == 0
    configure.assert_called()


def test_train_resume_accepts_a_preset_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--resume exp1`` finds the run in the preset's own output_dir."""
    monkeypatch.chdir(tmp_path)  # exp1's output_dir is the relative outputs/exp1
    run_dir = tmp_path / "outputs" / "exp1"
    _write_resume_config(run_dir)
    fake_launch = MagicMock(return_value=MagicMock(train_loss=0.5, preempted=False))
    monkeypatch.setattr(
        "spectro_nn.orchestration.launcher.run_training_distributed",
        fake_launch,
    )

    result = runner.invoke(app_module.app, ["train", "--resume", "exp1"])

    assert result.exit_code == 0
    (config,), kwargs = fake_launch.call_args
    assert config.data.output_dir == run_dir
    assert kwargs["resume"] is True


def test_train_resume_unknown_preset_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bare name that is neither a path nor a preset fails at compose time."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app_module.app, ["train", "--resume", "no_such_preset"])
    assert result.exit_code == 2


def test_train_resume_missing_config_json_exits_two(tmp_path: Path) -> None:
    """A --resume dir without its own config.json fails loudly, not silently."""
    result = runner.invoke(app_module.app, ["train", "--resume", str(tmp_path)])
    assert result.exit_code == 2


def test_infer_eval_composes_and_runs(mock_runner: MagicMock, tmp_path: Path) -> None:
    # The run log lands under data.output_dir; point it away from the repo.
    result = runner.invoke(
        app_module.app,
        ["infer-eval", "+experiment=eval_exp1", f"data.output_dir={tmp_path / 'run'}"],
    )
    assert result.exit_code == 0
    mock_runner.run_evaluation.assert_called_once()
    assert (tmp_path / "run" / "run.log").is_file()


def test_optimize_requires_enabled_optimization(mock_runner: MagicMock) -> None:
    # The default (disabled) optimization must abort before any run.
    result = runner.invoke(app_module.app, ["optimize"])
    assert result.exit_code == 2
    mock_runner.run_optimization.assert_not_called()


def test_optimize_runs_when_enabled(
    mock_runner: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "spectro_nn.slurm_signals.install_shutdown_handlers",
        lambda: None,
    )
    result = runner.invoke(
        app_module.app, ["optimize", "+experiment=archived/search_l1_v5"]
    )
    assert result.exit_code == 0
    mock_runner.run_optimization.assert_called_once()


def test_bad_override_exits_two() -> None:
    result = runner.invoke(app_module.app, ["train", "training.does_not_exist=1"])
    assert result.exit_code == 2


@pytest.fixture
def infer_paths(tmp_path: Path) -> tuple[Path, Path]:
    """An existing run dir and input NPZ.

    ``spectro infer`` treats a ``--model`` / ``--input`` value that does not
    exist on disk as a *catalog alias* and then needs a workstation catalog, so
    plain-path tests must hand it real files.
    """
    run_dir = tmp_path / "runs" / "exp1"
    run_dir.mkdir(parents=True)
    sample = tmp_path / "data" / "sample.npz"
    sample.parent.mkdir()
    sample.write_bytes(b"")
    return run_dir, sample


def test_infer_dispatches_to_run_inference(
    monkeypatch: pytest.MonkeyPatch, infer_paths: tuple[Path, Path]
) -> None:
    run_dir, sample = infer_paths
    captured = {}

    def fake_run_inference(**kwargs: object) -> list[Path]:
        captured.update(kwargs)
        return [Path("out/sample_pred.npz")]

    monkeypatch.setattr(
        "spectro_nn.application.inference.run_inference", fake_run_inference
    )
    result = runner.invoke(
        app_module.app,
        ["infer", "--run", str(run_dir), "--input", str(sample)],
    )
    assert result.exit_code == 0
    assert captured["run_dir"] == run_dir
    assert captured["npz_input"] == sample


def test_infer_unregistered_alias_falls_through_and_exits_two(
    monkeypatch: pytest.MonkeyPatch, infer_paths: tuple[Path, Path], tmp_path: Path
) -> None:
    """A non-existent --input is tried as a catalog alias. Off the known sites
    the catalog is the (empty) ``local`` one, so an unregistered name comes
    back as a plain path and the missing file fails loudly instead of being
    guessed at."""
    run_dir, _ = infer_paths
    seen: dict[str, object] = {}

    def fake_run_inference(**kwargs: object) -> list[Path]:
        seen.update(kwargs)
        raise FileNotFoundError(f"No such input: {kwargs['npz_input']}")

    monkeypatch.setattr(
        "spectro_nn.application.inference.run_inference", fake_run_inference
    )
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(tmp_path / "missing.yaml"))
    # On a developer Mac ("MacBook-...") the hostname hint names the "mac"
    # site, whose built-in base dir exists there, and the real catalog answers.
    monkeypatch.setattr(
        "spectro_db.io.paths.socket.gethostname", lambda: "random-box-42"
    )

    result = runner.invoke(
        app_module.app,
        ["infer", "--run", str(run_dir), "--input", "patient1_recon1e8"],
    )

    assert result.exit_code == 2
    assert seen["npz_input"] == Path("patient1_recon1e8")


def test_infer_forwards_rescale_shaping_flags(
    monkeypatch: pytest.MonkeyPatch, infer_paths: tuple[Path, Path]
) -> None:
    run_dir, sample = infer_paths
    captured = {}

    def fake_run_inference(**kwargs: object) -> list[Path]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        "spectro_nn.application.inference.run_inference", fake_run_inference
    )
    result = runner.invoke(
        app_module.app,
        [
            "infer",
            "--run",
            str(run_dir),
            "--input",
            str(sample),
            "--rescale-to-input",
            "--rescale-scope",
            "body",
            "--rescale-in-scope",
            "--rescale-feather",
            "5",
            "--rescale-zero-outside",
        ],
    )
    assert result.exit_code == 0
    assert captured["rescale_to_input"] is True
    assert captured["rescale_scope"] == "body"
    assert captured["rescale_in_scope"] is True
    assert captured["rescale_feather"] == 5.0
    assert captured["rescale_zero_outside"] is True


def test_dosimetry_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_dosimetry(
        folder: Path,
        output: Path | None,
        true_source: str = "auto",
        with_dose: bool = False,
        require_lesion_map: bool = True,
        voxel_size_mm: float = 4.0,
    ) -> dict:
        captured["folder"] = folder
        captured["output"] = output
        captured["true_source"] = true_source
        captured["with_dose"] = with_dose
        captured["require_lesion_map"] = require_lesion_map
        captured["voxel_size_mm"] = voxel_size_mm
        return {"rois": {}}

    monkeypatch.setattr("spectro_nn.cli._dosimetry.run_dosimetry", fake_run_dosimetry)
    result = runner.invoke(
        app_module.app,
        [
            "dosimetry",
            "--folder",
            "data/tp",
            "--output",
            "out/dose.json",
            "--true-source",
            "smi_map",
        ],
    )
    assert result.exit_code == 0
    assert captured["folder"] == Path("data/tp")
    assert captured["output"] == Path("out/dose.json")
    assert captured["true_source"] == "smi_map"
    # Absorbed dose stays off unless --dose is passed.
    assert captured["with_dose"] is False

    result = runner.invoke(
        app_module.app,
        ["dosimetry", "--folder", "data/tp", "--dose"],
    )
    assert result.exit_code == 0
    assert captured["with_dose"] is True
    # --real-data inverts into require_lesion_map for run_dosimetry.
    assert captured["require_lesion_map"] is True

    result = runner.invoke(
        app_module.app,
        ["dosimetry", "--folder", "data/tp", "--real-data"],
    )
    assert result.exit_code == 0
    assert captured["require_lesion_map"] is False


def test_dosimetry_missing_folder_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(
        folder: Path,
        output: Path | None,
        true_source: str = "auto",
        with_dose: bool = False,
        require_lesion_map: bool = True,
        voxel_size_mm: float = 4.0,
    ) -> dict:
        raise FileNotFoundError(f"folder not found: {folder}")

    monkeypatch.setattr("spectro_nn.cli._dosimetry.run_dosimetry", boom)
    result = runner.invoke(
        app_module.app, ["dosimetry", "--folder", "nope", "--output", "x.json"]
    )
    assert result.exit_code == 2


def test_manual_prints_reference() -> None:
    result = runner.invoke(app_module.app, ["manual"])
    assert result.exit_code == 0
    assert "configuration manual" in result.output
    assert "Hydra groups" in result.output


def test_a_preset_in_the_user_config_dir_composes_and_is_listed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SPECTRO_CONFIG_DIR is on the search path: an installed package runs the
    user's own presets without anyone editing site-packages."""
    user = tmp_path / "configs"
    (user / "experiment").mkdir(parents=True)
    (user / "experiment" / "my_run.yaml").write_text(
        "# @package _global_\n# My own run.\ntraining:\n  num_epochs: 7\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_CONFIG_DIR", str(user))

    config = app_module.compose_config(["my_run"], attach_file_log=False)
    assert config.training.num_epochs == 7

    listed = runner.invoke(app_module.app, ["presets"])
    assert listed.exit_code == 0
    assert "my_run" in listed.output and "My own run." in listed.output
    assert "exp1" in listed.output


def test_ui_without_streamlit_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        return None if name == "streamlit" else real_find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    result = runner.invoke(app_module.app, ["ui"])
    assert result.exit_code == 2
    assert "spectro-nn[ui]" in result.output


def test_ui_launches_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_call(cmd: list[str], **kwargs: object) -> int:
        captured["cmd"] = cmd
        return 0

    monkeypatch.setattr("subprocess.call", fake_call)
    result = runner.invoke(app_module.app, ["ui", "--port", "9999"])
    assert result.exit_code == 0
    cmd = captured["cmd"]
    assert "streamlit" in cmd and "run" in cmd
    assert cmd[-1] == "9999"
    assert any(part.endswith("spectro_ui/app.py") for part in cmd)


class TestInferStatsDir:
    """``_infer_stats_dir`` locates the normalization-stats sidecar for a
    catalog model whose checkpoint and config may live in different dirs."""

    def test_prefers_dir_with_stats_next_to_config(self, tmp_path: Path) -> None:
        run = tmp_path / "run"
        (run / "checkpoints").mkdir(parents=True)
        (run / "normalization_stats.yaml").write_text("stats: {}", encoding="utf-8")
        ckpt = run / "checkpoints" / "best_model.pt"
        ckpt.write_bytes(b"")
        config = run / "checkpoints" / "config.json"
        config.write_text("{}", encoding="utf-8")

        # config.parent.parent == run, which holds the stats file.
        assert app_module._infer_stats_dir(ckpt, config) == run

    def test_finds_stats_beside_checkpoint(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "weights" / "model.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"")
        (ckpt.parent / "normalization_stats.json").write_text("{}", encoding="utf-8")

        assert app_module._infer_stats_dir(ckpt, None) == ckpt.parent

    def test_falls_back_to_grandparent_when_no_stats(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "a" / "b" / "model.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"")

        # Legacy <run>/checkpoints/model.pt layout: grandparent is the run dir.
        assert app_module._infer_stats_dir(ckpt, None) == ckpt.parent.parent


class TestRegisterSalienceMaps:
    """``_register_salience_maps`` pairs each written map with its overlay and
    the source npz before logging it to the catalog."""

    def test_pairs_map_overlay_and_source_for_a_folder(self, tmp_path: Path) -> None:
        inputs = tmp_path / "in"
        (inputs / "nested").mkdir(parents=True)
        source = inputs / "nested" / "p1.npz"
        source.write_bytes(b"")
        out = tmp_path / "out"
        out.mkdir()
        map_path = out / "p1_salience.npz"
        png_path = out / "p1_salience.png"
        for p in (map_path, png_path):
            p.write_bytes(b"")

        catalog = MagicMock()
        app_module._register_salience_maps(
            catalog,
            model_ref="exp1",
            inputs=inputs,
            written=[map_path, png_path],
            target="lesion",
            method="smoothgrad",
            samples=8,
            noise=0.2,
        )

        catalog.register_salience_record.assert_called_once_with(
            model_ref="exp1",
            input_path=source,
            map_path=map_path,
            overlay_path=png_path,
            target="lesion",
            method="smoothgrad",
            samples=8,
            noise=0.2,
            input_alias="p1",
        )

    def test_single_file_input_without_png(self, tmp_path: Path) -> None:
        source = tmp_path / "p1.npz"
        source.write_bytes(b"")
        map_path = tmp_path / "out" / "p1_salience.npz"
        map_path.parent.mkdir()
        map_path.write_bytes(b"")

        catalog = MagicMock()
        app_module._register_salience_maps(
            catalog,
            model_ref="exp1",
            inputs=source,
            written=[map_path],
            target="whole",
            method="vanilla",
            samples=None,
            noise=None,
        )

        kwargs = catalog.register_salience_record.call_args.kwargs
        assert kwargs["input_path"] == source
        assert kwargs["overlay_path"] is None
        assert kwargs["samples"] is None
