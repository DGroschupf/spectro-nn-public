"""Functional tests for spectro_ui.services.prefs_service.

Favorites used to be written into the (sidebar-settable, possibly read-only)
outputs dir with every ``OSError`` swallowed, so a pin could silently vanish.
These cover the stable location, the legacy import, atomic writes and the
error reporting callers now rely on to tell the user a pin did not stick.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectro_ui.services import prefs_service as prefs


@pytest.fixture
def prefs_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "prefs" / "prefs.json"
    monkeypatch.setenv(prefs.PREFS_ENV_VAR, str(path))
    return path


def test_pins_round_trip_and_survive_outputs_dir_change(prefs_path: Path) -> None:
    assert prefs.set_favorite_metrics(Path("/outputs/a"), "scalar", ["nmae"]) is None
    # A different local_root must not change where prefs are read from.
    assert prefs.get_favorite_metrics(Path("/outputs/b"), "scalar") == ["nmae"]
    assert prefs_path.is_file()


def test_unrelated_writes_keep_other_categories(prefs_path: Path) -> None:
    prefs.set_favorite_metrics(None, "scalar", ["nmae"])
    prefs.set_favorite_metrics(None, "organ", ["rc"])
    prefs.set_last_used(None, "sel_compare_runs", ["abc"])

    assert prefs.get_favorite_metrics(None, "scalar") == ["nmae"]
    assert prefs.get_favorite_metrics(None, "organ") == ["rc"]
    assert prefs.get_last_used(None, "sel_compare_runs") == ["abc"]


def test_legacy_outputs_dir_file_is_imported(tmp_path: Path, prefs_path: Path) -> None:
    legacy_root = tmp_path / "outputs"
    legacy_root.mkdir()
    (legacy_root / prefs.LEGACY_PREFS_FILENAME).write_text(
        json.dumps({"favorite_metrics": {"scalar": ["ssim"]}}), encoding="utf-8"
    )

    assert prefs.get_favorite_metrics(legacy_root, "scalar") == ["ssim"]


def test_missing_categories_from_older_files_resolve(
    tmp_path: Path, prefs_path: Path
) -> None:
    prefs_path.parent.mkdir(parents=True)
    prefs_path.write_text(
        json.dumps({"favorite_metrics": {"scalar": ["nmae"]}}), encoding="utf-8"
    )

    assert prefs.get_favorite_metrics(None, "scalar") == ["nmae"]
    assert prefs.get_favorite_metrics(None, "per_sample") == []


def test_corrupt_file_does_not_wipe_on_read(prefs_path: Path) -> None:
    prefs_path.parent.mkdir(parents=True)
    prefs_path.write_text("{not json", encoding="utf-8")

    assert prefs.get_favorite_metrics(None, "scalar") == []
    # Reading a corrupt file must not rewrite it with defaults.
    assert prefs_path.read_text(encoding="utf-8") == "{not json"


def test_unwritable_location_reports_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a dir", encoding="utf-8")
    monkeypatch.setenv(prefs.PREFS_ENV_VAR, str(blocker / "prefs.json"))

    error = prefs.set_favorite_metrics(None, "scalar", ["nmae"])

    assert error is not None
    assert "prefs.json" in error


def test_write_leaves_no_temp_file_behind(prefs_path: Path) -> None:
    prefs.set_favorite_metrics(None, "scalar", ["nmae"])

    leftovers = list(prefs_path.parent.glob("*.tmp"))
    assert leftovers == []


def test_per_sample_override_round_trip(prefs_path: Path) -> None:
    assert prefs.get_per_sample_override(None, "run-a") is None
    prefs.set_per_sample_override(None, "run-a", "/data/per_sample_metrics.json")
    assert (
        prefs.get_per_sample_override(None, "run-a") == "/data/per_sample_metrics.json"
    )
    prefs.clear_per_sample_override(None, "run-a")
    assert prefs.get_per_sample_override(None, "run-a") is None


def test_extra_sources_replace_by_label(prefs_path: Path) -> None:
    prefs.add_extra_source(None, "eval-a", "/a/metrics.json")
    prefs.add_extra_source(None, "eval-a", "/b/metrics.json")
    prefs.add_extra_source(None, "eval-b", "/c/metrics.json")

    saved = prefs.list_extra_sources(None)
    assert [s["label"] for s in saved] == ["eval-b", "eval-a"] or [
        s["label"] for s in saved
    ] == ["eval-a", "eval-b"]
    by_label = {s["label"]: s["metrics_path"] for s in saved}
    assert by_label == {"eval-a": "/b/metrics.json", "eval-b": "/c/metrics.json"}

    prefs.remove_extra_source(None, "eval-a")
    assert [s["label"] for s in prefs.list_extra_sources(None)] == ["eval-b"]
