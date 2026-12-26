"""Locating a downloaded run dir under the local outputs tree."""

from __future__ import annotations

from pathlib import Path

from spectro_ui.services import metric_service


def _run(path: Path) -> Path:
    (path / "checkpoints").mkdir(parents=True)
    return path


def test_prediction_folder_of_same_name_is_not_the_run(tmp_path: Path) -> None:
    """``thesis_patients/<run>`` holds predictions only — never a match."""
    (tmp_path / "thesis_patients" / "exp").mkdir(parents=True)
    run = _run(tmp_path / "hydra-run" / "hydra-run" / "exp")

    assert metric_service.find_run_dir(tmp_path, "cluster", "exp") == run


def test_mirror_path_wins_over_name_search(tmp_path: Path) -> None:
    mirror = _run(tmp_path / "hydra-run" / "exp")
    _run(tmp_path / "hydra-run" / "hydra-run" / "exp")

    found = metric_service.find_run_dir(
        tmp_path,
        "cluster",
        "exp",
        remote_outputs_base="/remote/outputs",
        output_dir="/remote/outputs/hydra-run/exp",
    )

    assert found == mirror


def test_locate_run_dir_is_depth_bounded(tmp_path: Path) -> None:
    _run(tmp_path / "a" / "b" / "c" / "exp")

    assert metric_service.locate_run_dir(tmp_path, "exp") is None
    assert metric_service.locate_run_dir(tmp_path, "exp", max_depth=4) == (
        tmp_path / "a" / "b" / "c" / "exp"
    )
