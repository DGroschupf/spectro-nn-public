"""Manual `register-model` CLI and legacy run-dir migration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from spectro_db.cli.app import db_app
from spectro_db.io.paths import WorkstationRegistry
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_db.services.migration import import_run_dirs

runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "mac_base"
    base.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    return base


def _cat(base: Path) -> Catalog:
    return Catalog(connect(default_db_path(base)), machine="mac")


def test_register_model_manual(env: Path) -> None:
    ckpt = env / "legacy" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"\x00")

    res = runner.invoke(
        db_app,
        [
            "register-model",
            "--id",
            "legacy1",
            "--checkpoint",
            str(ckpt),
            "--alias",
            "old-l1",
            "--metrics",
            '{"val_loss": 0.42}',
        ],
    )
    assert res.exit_code == 0, res.output
    model = _cat(env).get_model("old-l1")
    assert model["id"] == "legacy1"
    assert model["checkpoint_path_relative"] == "legacy/best.pt"
    assert model["metrics"] == {"val_loss": 0.42}


def test_register_model_prompts_for_missing_id_and_checkpoint(env: Path) -> None:
    ckpt = env / "best.pt"
    ckpt.write_bytes(b"\x00")
    # Provide id + checkpoint via stdin prompts (no --id/--checkpoint flags).
    res = runner.invoke(db_app, ["register-model"], input=f"promptid\n{ckpt}\n")
    assert res.exit_code == 0, res.output
    assert _cat(env).get_model("promptid")["id"] == "promptid"


def test_register_model_missing_file_errors(env: Path) -> None:
    res = runner.invoke(
        db_app,
        ["register-model", "--id", "x", "--checkpoint", str(env / "nope.pt")],
    )
    assert res.exit_code == 2
    assert "checkpoint not found" in res.output
    assert "--skip-verify" in res.output


def test_register_model_skip_verify(env: Path) -> None:
    res = runner.invoke(
        db_app,
        [
            "register-model",
            "--id",
            "x",
            "--checkpoint",
            str(env / "outputs" / "ghost.pt"),
            "--skip-verify",
        ],
    )
    assert res.exit_code == 0, res.output
    assert _cat(env).get_model("x")["checkpoint_path_relative"] == "outputs/ghost.pt"


def test_register_model_outside_base_errors(env: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere" / "best.pt"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"\x00")
    res = runner.invoke(
        db_app, ["register-model", "--id", "x", "--checkpoint", str(outside)]
    )
    assert res.exit_code == 2
    assert "base dir" in res.output


def test_register_model_overwrite_needs_force(env: Path) -> None:
    ckpt = env / "best.pt"
    ckpt.write_bytes(b"\x00")
    args = ["register-model", "--id", "dup", "--checkpoint", str(ckpt)]
    assert runner.invoke(db_app, args).exit_code == 0
    again = runner.invoke(db_app, args)
    assert again.exit_code == 2
    assert "--force" in again.output
    forced = runner.invoke(db_app, [*args, "--force"])
    assert forced.exit_code == 0


def _make_legacy_run(base: Path, name: str, *, with_metrics: bool = True) -> None:
    run = base / "outputs" / name
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    (run / "checkpoints" / "config.json").write_text(
        json.dumps({"model": {"name": "unet"}}), encoding="utf-8"
    )
    if with_metrics:
        (run / "metrics.json").write_text(
            json.dumps({"ssim": 0.9, "dice": 0.8, "note": "skip"}), encoding="utf-8"
        )


def test_migrate_from_runs(env: Path) -> None:
    _make_legacy_run(env, "exp1")
    _make_legacy_run(env, "exp2", with_metrics=False)

    report = import_run_dirs(
        _cat(env), env / "outputs", "mac", WorkstationRegistry.load()
    )

    assert report["runs_found"] == 2
    assert report["models_created"] == 2
    m = _cat(env).get_model("exp1")
    assert m["checkpoint_path_relative"] == "outputs/exp1/checkpoints/best_model.pt"
    assert m["metrics"] == {"ssim": 0.9, "dice": 0.8}  # non-numeric "note" dropped
    assert json.loads(m["config"]) == {"model": {"name": "unet"}}


def test_migrate_from_runs_nested_evaluation_metrics(env: Path) -> None:
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    (run / "checkpoints" / "config.json").write_text(
        json.dumps({"model": {"name": "unet"}}), encoding="utf-8"
    )
    eval_dir = run / "checkpoints" / "evaluation" / "test"
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.json").write_text(json.dumps({"dice": 0.5}), encoding="utf-8")

    report = import_run_dirs(
        _cat(env), env / "outputs", "mac", WorkstationRegistry.load()
    )

    assert report["models_created"] == 1
    assert report["evaluations_created"] == 1


def test_migrate_from_runs_nested_inference_npz(env: Path) -> None:
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    (run / "checkpoints" / "config.json").write_text(
        json.dumps({"model": {"name": "unet"}}), encoding="utf-8"
    )
    pred_dir = run / "checkpoints" / "evaluation" / "test" / "test"
    pred_dir.mkdir(parents=True)
    (pred_dir / "patient-007_something.npz").write_bytes(b"\x00")

    report = import_run_dirs(
        _cat(env), env / "outputs", "mac", WorkstationRegistry.load()
    )

    assert report["models_created"] == 1
    assert report["inferences_created"] == 1
    inf = _cat(env).list_inferences(model_ref="exp1")
    assert inf[0]["input_path_relative"] == inf[0]["output_path_relative"]
    assert inf[0]["input_alias"] == "patient-007_something"


def test_migrate_from_runs_idempotent(env: Path) -> None:
    _make_legacy_run(env, "exp1")
    reg = WorkstationRegistry.load()
    import_run_dirs(_cat(env), env / "outputs", "mac", reg)
    second = import_run_dirs(_cat(env), env / "outputs", "mac", reg)
    assert second["models_created"] == 0
    assert second["skipped"] == 1


def test_migrate_from_runs_via_cli(env: Path) -> None:
    _make_legacy_run(env, "exp1")
    res = runner.invoke(db_app, ["migrate-from-runs", "--root", str(env / "outputs")])
    assert res.exit_code == 0, res.output
    assert '"models_created": 1' in res.output


def _evaluator_metrics_payload(split: str, *, kidney_rc: float) -> dict:
    """The shape spectro_nn.application.evaluator._write_metrics_json writes.

    Only ssim / dice / vaa are scalars at the top level; everything else is
    nested one or two deep.
    """
    return {
        "split": split,
        "ssim": 0.91,
        "dice": 0.80,
        "vaa": 4.2,
        "output_metrics_mean": {"rc_global": 0.97, "nmae_body": 0.033},
        "output_metrics_std": {"rc_global": 0.04, "nmae_body": 0.007},
        "organ_metrics": {
            "kidney": {
                "rc": {"output": kidney_rc, "input": 0.71, "delta": kidney_rc - 0.71}
            },
            "lesion": {"rc": {"output": 0.88, "input": 0.55, "delta": 0.33}},
        },
        "loss_metrics": {"total": 0.012},
        "paths": {"inference_output_dir": "whatever"},
    }


def _write_split_metrics(run: Path, split: str, payload: dict) -> None:
    eval_dir = run / "checkpoints" / "evaluation" / split
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_import_keeps_the_recovery_coefficients(env: Path) -> None:
    """Imported metrics must carry more than ssim / dice / vaa.

    The reader kept ``{k: float(v) for k, v in data.items() if isinstance(...)}``
    over the TOP level of the evaluator payload, where exactly three scalars
    live. Every recovery coefficient, NMAE and organ number is nested, so an
    imported run landed in the catalog with three numbers while a
    live-registered one carried the whole payload -- and the Compare page
    could not rank imported models on RC at all.
    """
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    _write_split_metrics(run, "val", _evaluator_metrics_payload("val", kidney_rc=0.93))

    import_run_dirs(_cat(env), env / "outputs", "mac", WorkstationRegistry.load())

    metrics = _cat(env).get_model("exp1")["metrics"]
    assert metrics["ssim"] == 0.91
    assert metrics["rc_global"] == 0.97  # from output_metrics_mean
    assert metrics["nmae_body"] == 0.033
    assert metrics["kidney_rc"] == 0.93  # from organ_metrics, prediction column
    assert metrics["lesion_rc"] == 0.88
    # The baseline's own numbers are not the model's.
    assert "kidney_rc_input" not in metrics
    # "split" is a string and "paths" a dict: neither is a measurement.
    assert "split" not in metrics
    assert "paths" not in metrics


def test_import_prefers_validation_over_the_held_out_test_split(env: Path) -> None:
    """test-first was the same leak configs/hydra/base.yaml had.

    The catalog's numbers are what the Compare page ranks models on, so
    importing a milestone run that scored both splits put its held-out test
    metrics in front of every architecture and loss decision taken afterwards.
    """
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    _write_split_metrics(run, "val", _evaluator_metrics_payload("val", kidney_rc=0.93))
    _write_split_metrics(
        run, "test", _evaluator_metrics_payload("test", kidney_rc=0.71)
    )

    import_run_dirs(_cat(env), env / "outputs", "mac", WorkstationRegistry.load())

    assert _cat(env).get_model("exp1")["metrics"]["kidney_rc"] == 0.93
    evaluation = _cat(env).list_evaluations(model_ref="exp1")[0]
    assert "val split" in evaluation["notes"]


def test_import_falls_back_to_test_when_it_is_all_there_is(env: Path) -> None:
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    _write_split_metrics(
        run, "test", _evaluator_metrics_payload("test", kidney_rc=0.71)
    )

    import_run_dirs(_cat(env), env / "outputs", "mac", WorkstationRegistry.load())

    assert _cat(env).get_model("exp1")["metrics"]["kidney_rc"] == 0.71
    assert "test split" in _cat(env).list_evaluations(model_ref="exp1")[0]["notes"]


def test_import_does_not_read_a_bool_flag_as_a_measurement(env: Path) -> None:
    run = env / "outputs" / "exp1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pt").write_bytes(b"\x00")
    (run / "metrics.json").write_text(
        json.dumps({"ssim": 0.9, "renormalized": True, "note": "skip"}),
        encoding="utf-8",
    )

    import_run_dirs(_cat(env), env / "outputs", "mac", WorkstationRegistry.load())

    assert _cat(env).get_model("exp1")["metrics"] == {"ssim": 0.9}
