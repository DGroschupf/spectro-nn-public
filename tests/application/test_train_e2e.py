"""A real (tiny, CPU) training run through the Typer CLI.

Drives ``spectro train`` end to end — ``compose_config`` → ``hydra.compose``
→ ``hydra_zen.instantiate`` → ``ExperimentConfig`` → ``TrainingService`` →
``NiftiAdapter`` → real MONAI transforms → real UNet → ``Evaluator`` — with no
``MagicMock`` anywhere. The dataset uses the shipped production key set so the
test proves the default composition trains on a conforming dataset.

Marked ``slow``; run with ``uv run pytest -m slow tests/application/test_train_e2e.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from tests.conftest import SyntheticDataset, SyntheticDatasetFactory

_SHAPE = (16, 16, 16)
_PATCH = 8


def _overrides(ds: SyntheticDataset, output_dir: Path) -> list[str]:
    return [
        # data=auto derives the split paths, so these are appended (+), not set.
        f"+data.train_path={ds.split_path('train')}",
        f"+data.val_path={ds.split_path('val')}",
        f"+data.eval_path={ds.split_path('test')}",
        f"data.output_dir={output_dir}",
        "runtime.device=cpu",
        "runtime.distributed=off",
        "training.num_epochs=2",
        "training.batch_size=1",
        "training.num_workers=0",
        f"training.patch_size={_PATCH}",
        "training.use_amp=false",
        "training.compile_model=false",
        "training.cache_rate=0.0",
        f"cropping.patch_size=[{_PATCH},{_PATCH},{_PATCH}]",
        "model.unet.num_filters=4",
        "model.unet.num_blocks=2",
        "evaluation.compute_ssim=false",
    ]


@pytest.fixture
def dataset(synthetic_dataset: SyntheticDatasetFactory) -> SyntheticDataset:
    return synthetic_dataset(
        "flat_npz", {"train": 3, "val": 2, "test": 2}, shape=_SHAPE
    )


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SPECTRO_WORKSTATION", str(tmp_path / "workstation"))
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _invoke(overrides: list[str]) -> object:
    from spectro_nn.cli.app import app

    return CliRunner().invoke(app, ["train", *overrides], catch_exceptions=False)


@pytest.mark.slow
def test_tiny_cpu_training_run_writes_checkpoint_stats_and_metrics(
    dataset: SyntheticDataset, cli_env: Path
) -> None:
    output_dir = cli_env / "run"
    result = _invoke(_overrides(dataset, output_dir))
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]

    checkpoints = output_dir / "checkpoints"
    assert (checkpoints / "best_model.pt").exists()
    assert (checkpoints / "final_model.pt").exists()
    assert (checkpoints / "config.json").exists()
    assert (checkpoints / "dataset_names.json").exists()

    stats = yaml.safe_load(
        (output_dir / "normalization_stats.yaml").read_text(encoding="utf-8")
    )
    assert stats["version"] >= 3
    assert set(stats["stats"]) >= {"recon_act_conc", "target"}
    # The recon percentile must be in the activity range, not the HU range.
    assert 0.0 < stats["stats"]["recon_act_conc"] <= 40.0

    metrics = list(output_dir.rglob("metrics.json"))
    assert metrics, f"no metrics.json under {output_dir}"

    import json

    data_check = json.loads((checkpoints / "data_check.json").read_text())
    assert data_check["mode"] == "schema"
    assert data_check["n_errors"] == 0
    assert data_check["role_keys"]["target"] == "smi_map"
    assert set(data_check["patients_seen"]) == {"train", "val"}


@pytest.mark.slow
def test_second_run_into_the_same_output_dir_is_refused(
    dataset: SyntheticDataset, cli_env: Path
) -> None:
    output_dir = cli_env / "run"
    assert _invoke(_overrides(dataset, output_dir)).exit_code == 0  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        _invoke(_overrides(dataset, output_dir))


@pytest.mark.slow
def test_broken_dataset_fails_before_any_run_artifact(
    synthetic_dataset: SyntheticDatasetFactory, cli_env: Path
) -> None:
    """A patient missing the target key stops the run in the dataset check —
    before checkpoints/, config.json or normalization_stats.yaml exist."""
    from spectro_nn.application.data_precheck import DatasetCheckError

    ds = synthetic_dataset(
        "flat_npz",
        {"train": 3, "val": 2, "test": 2},
        shape=_SHAPE,
        per_patient={"train/patient_002": {"omit": ("target",)}},
    )
    output_dir = cli_env / "run"
    with pytest.raises(DatasetCheckError, match="missing_key"):
        _invoke(_overrides(ds, output_dir))
    assert not (output_dir / "checkpoints").exists()
    assert not (output_dir / "normalization_stats.yaml").exists()
