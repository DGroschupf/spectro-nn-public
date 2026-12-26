"""Indexing dosimetry results: bookmarks, discovery and their metadata.

The old store was a label → path list, so two runs of the same patient (which
propose the same label) silently evicted one another and a deleted result
stayed listed forever. These pin the behaviour that replaced it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectro_ui.services import dose_store


@pytest.fixture(autouse=True)
def prefs_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "prefs.json"
    monkeypatch.setenv("SPECTRO_NN_PREFS", str(path))
    dose_store._meta_cache.clear()
    return path


def _write_result(
    root: Path,
    patient: str,
    run_id: str,
    *,
    models: list[str] | None = None,
    has_true: bool = True,
) -> Path:
    path = root / patient / "runs" / run_id / dose_store.RESULT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "rois": {"lesion_1": {}, "kidneys": {}},
        "timepoints_hours": [24.0, 48.0, 168.0],
        "has_prediction": True,
        "has_true": has_true,
        "dose_enabled": False,
        "true_source": "auto",
    }
    if models is not None:
        payload["run"] = {
            "run_id": run_id,
            "patient": patient,
            "models": models,
            "created": f"2026-08-2{run_id[-1]}T10:00:00",
        }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_describe_reads_provenance_and_content(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "pat01", "run_1", models=["unet_a", "unet_b"])

    record = dose_store.describe(path)

    assert record.patient == "pat01"
    assert record.run_id == "run_1"
    assert record.models == ("unet_a", "unet_b")
    assert record.n_rois == 2
    assert record.timepoints == (24.0, 48.0, 168.0)
    assert record.label == "pat01 · unet_a+unet_b"
    assert record.exists


def test_describe_falls_back_to_the_path_layout(tmp_path: Path) -> None:
    """A result computed before manifests existed still knows its patient."""
    path = _write_result(tmp_path, "pat02", "run_2")

    record = dose_store.describe(path)

    assert (record.patient, record.run_id) == ("pat02", "run_2")
    assert record.models == ()
    assert record.label == "pat02"


def test_missing_file_is_flagged_not_dropped(tmp_path: Path) -> None:
    record = dose_store.describe(tmp_path / "gone" / "dosimetry.json")

    assert not record.exists
    assert "No file at" in record.error


def test_saving_the_same_path_twice_renames_instead_of_duplicating(
    tmp_path: Path,
) -> None:
    path = _write_result(tmp_path, "pat03", "run_3", models=["m"])

    assert dose_store.save(None, path, "first") is None
    assert dose_store.save(None, path, "second") is None

    saved = dose_store.saved_records(None)
    assert [r.label for r in saved] == ["second"]


def test_two_runs_of_one_patient_both_survive(tmp_path: Path) -> None:
    """The failure case of the old label-keyed store: same label, two results."""
    first = _write_result(tmp_path, "pat04", "run_a", models=["m"])
    second = _write_result(tmp_path, "pat04", "run_b", models=["m"])
    proposed = "pat04 · m"

    dose_store.save(None, first, proposed)
    dose_store.save(None, second, proposed)

    assert {str(r.path) for r in dose_store.saved_records(None)} == {
        str(first),
        str(second),
    }


def test_prune_missing_drops_only_dead_bookmarks(tmp_path: Path) -> None:
    alive = _write_result(tmp_path, "pat05", "run_5", models=["m"])
    dead = tmp_path / "pat06" / "runs" / "run_6" / dose_store.RESULT_NAME
    dose_store.save(None, alive, "alive")
    dose_store.save(None, dead, "dead")

    removed, error = dose_store.prune_missing(None)

    assert (removed, error) == (1, None)
    assert [r.label for r in dose_store.saved_records(None)] == ["alive"]


def test_discover_finds_run_results_without_a_bookmark(tmp_path: Path) -> None:
    _write_result(tmp_path, "pat07", "run_7", models=["m"])
    _write_result(tmp_path, "pat08", "run_8", models=["m"])
    (tmp_path / "unrelated.json").write_text("{}", encoding="utf-8")

    found = dose_store.discover([tmp_path])

    assert {r.patient for r in found} == {"pat07", "pat08"}


def test_index_prefers_the_bookmark_label_over_the_discovered_one(
    tmp_path: Path,
) -> None:
    path = _write_result(tmp_path, "pat09", "run_9", models=["m"])
    dose_store.save(None, path, "my own name")

    records = dose_store.index(None, [tmp_path])

    assert [(r.label, r.saved) for r in records] == [("my own name", True)]


def test_index_sorts_newest_first_and_missing_last(tmp_path: Path) -> None:
    _write_result(tmp_path, "old", "run_1", models=["m"])
    _write_result(tmp_path, "new", "run_2", models=["m"])
    dose_store.save(None, tmp_path / "gone" / "dosimetry.json", "gone")

    records = dose_store.index(None, [tmp_path])

    assert [r.patient or r.label for r in records[:2]] == ["new", "old"]
    assert not records[-1].exists


def test_record_summary_mentions_the_available_series(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "pat10", "run_10", models=["m"], has_true=False)

    summary = dose_store.describe(path).summary()

    assert "3 timepoints" in summary
    assert "input + pred" in summary
    assert "true" not in summary
