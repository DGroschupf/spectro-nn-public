"""A per-timepoint dataset is the full cohort filtered by file name, nothing else.

The split must keep every file's name and split folder (so no patient changes
sides between the all-timepoints model and the timepoint-specific ones), must
never write to the source, and must refuse to guess when a file name carries
no timepoint.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "split_dataset_by_timepoint.py"
)
_STEM = "_spectro-nn8-osempquad20iter0_05beta-smimaponly"


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_split_by_timepoint", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _cohort(root: Path) -> Path:
    """Two train patients and one val patient; patient-003 has no t168."""
    dataset = root / "cohort_all_timepoints"
    layout = {
        "train": {"patient-001": (24, 48, 72, 168), "patient-003": (24, 48, 72)},
        "val": {"patient-002": (24, 48, 72, 168)},
    }
    for split, patients in layout.items():
        (dataset / split).mkdir(parents=True)
        for patient, timepoints in patients.items():
            for hours in timepoints:
                name = f"{patient}{_STEM}-t{hours}.npz"
                (dataset / split / name).write_bytes(f"{patient}-{hours}".encode())
    (dataset / "manifest.json").write_text(
        json.dumps({"dataset_id": 2, "name": "cohort", "samples": [{"path": "x"}]})
    )
    return dataset


def _tree(dataset: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(dataset)): p.read_bytes()
        for p in sorted(dataset.rglob("*"))
        if p.is_file()
    }


@pytest.mark.parametrize(
    ("filename", "hours"),
    [
        (f"patient-001{_STEM}-t24.npz", 24),
        (f"patient-001{_STEM}-t168.npz", 168),
        ("patient-001_t48.npz", 48),
        ("patient-001-t72h.npz", 72),
        ("patient-001-T24.NPZ", 24),
        ("patient-001.npz", None),
        # "t" has to start the token: a name that merely ends in digits is not
        # a timepoint, and neither is a timepoint in the middle of the name.
        ("patient-001_test24.npz", None),
        ("patient-001-t24_smoothed.npz", None),
    ],
)
def test_the_timepoint_is_the_token_that_ends_the_file_name(
    filename: str, hours: int | None
) -> None:
    assert script.timepoint_hours(filename) == hours


def test_each_timepoint_becomes_a_sibling_dataset_with_the_same_files(
    tmp_path: Path,
) -> None:
    dataset = _cohort(tmp_path)
    before = _tree(dataset)

    assert script.main([str(dataset)]) == 0

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cohort_all_timepoints",
        "cohort_all_timepoints_168h",
        "cohort_all_timepoints_24h",
        "cohort_all_timepoints_48h",
        "cohort_all_timepoints_72h",
    ]
    day1 = tmp_path / "cohort_all_timepoints_24h"
    assert sorted(p.name for p in (day1 / "train").iterdir()) == [
        f"patient-001{_STEM}-t24.npz",
        f"patient-003{_STEM}-t24.npz",
    ]
    assert [p.name for p in (day1 / "val").iterdir()] == [f"patient-002{_STEM}-t24.npz"]
    # patient-003 has no t168: the 168 h training split holds patient-001 only.
    late = tmp_path / "cohort_all_timepoints_168h" / "train"
    assert [p.name for p in late.iterdir()] == [f"patient-001{_STEM}-t168.npz"]
    # The loader's own test for a case: a regular file ending in .npz.
    linked = day1 / "train" / f"patient-001{_STEM}-t24.npz"
    assert linked.is_file() and linked.read_bytes() == b"patient-001-24"
    assert _tree(dataset) == before, "the source dataset was modified"


def test_links_are_relative_so_the_folder_can_move(tmp_path: Path) -> None:
    root = tmp_path / "training_data"
    root.mkdir()
    dataset = _cohort(root)
    assert script.main([str(dataset)]) == 0

    moved = tmp_path / "moved"
    root.rename(moved)

    link = moved / "cohort_all_timepoints_48h" / "val" / f"patient-002{_STEM}-t48.npz"
    assert link.is_symlink()
    assert not Path(link.readlink()).is_absolute()
    assert link.read_bytes() == b"patient-002-48"


def test_provenance_names_the_source_and_the_counts(tmp_path: Path) -> None:
    dataset = _cohort(tmp_path)
    assert script.main([str(dataset)]) == 0

    record = json.loads(
        (tmp_path / "cohort_all_timepoints_72h" / "timepoint_split.json").read_text()
    )
    assert record["source_dataset"] == "cohort_all_timepoints"
    assert record["timepoint"] == "t72"
    assert record["counts"] == {"train": 2, "val": 1}
    assert record["source_manifest"] == {"dataset_id": 2, "name": "cohort"}


def test_a_second_run_keeps_what_is_there_and_adds_new_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _cohort(tmp_path)
    assert script.main([str(dataset)]) == 0
    (dataset / "train" / f"patient-004{_STEM}-t24.npz").write_bytes(b"new")
    capsys.readouterr()

    assert script.main([str(dataset)]) == 0

    assert "1 new, 11 already in place, 0 replaced" in capsys.readouterr().out
    added = tmp_path / "cohort_all_timepoints_24h" / "train"
    assert (added / f"patient-004{_STEM}-t24.npz").read_bytes() == b"new"


def test_copy_mode_writes_regular_files(tmp_path: Path) -> None:
    dataset = _cohort(tmp_path)
    assert script.main([str(dataset), "--mode", "copy"]) == 0

    copied = (
        tmp_path / "cohort_all_timepoints_24h" / "val" / f"patient-002{_STEM}-t24.npz"
    )
    assert copied.is_file() and not copied.is_symlink()
    assert copied.read_bytes() == b"patient-002-24"


def test_switching_the_mode_needs_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _cohort(tmp_path)
    assert script.main([str(dataset)]) == 0

    assert script.main([str(dataset), "--mode", "copy"]) == 2
    assert "--force" in capsys.readouterr().err

    assert script.main([str(dataset), "--mode", "copy", "--force"]) == 0
    target = (
        tmp_path / "cohort_all_timepoints_24h" / "val" / f"patient-002{_STEM}-t24.npz"
    )
    assert not target.is_symlink()


def test_a_file_without_a_timepoint_stops_the_split_before_it_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _cohort(tmp_path)
    (dataset / "val" / "patient-009.npz").write_bytes(b"?")

    assert script.main([str(dataset)]) == 2

    assert "patient-009.npz" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["cohort_all_timepoints"]


def test_dry_run_reports_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _cohort(tmp_path)

    assert script.main([str(dataset), "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "cohort_all_timepoints_168h" in out
    assert "1 case(s) lack a timepoint" in out and "no t168" in out
    assert [p.name for p in tmp_path.iterdir()] == ["cohort_all_timepoints"]


def test_a_single_timepoint_dataset_is_not_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "cohort_24h"
    (dataset / "train").mkdir(parents=True)
    (dataset / "train" / "patient-001-t24.npz").write_bytes(b"x")

    assert script.main([str(dataset)]) == 2

    assert "nothing to split" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["cohort_24h"]
