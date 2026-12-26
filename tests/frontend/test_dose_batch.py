"""The patient-dosimetry batch worker: order, failures, cancellation, bookmarks.

The worker drives two subprocesses per patient and is the only thing that
writes results, so its contract (what it records, what it skips, what it saves)
is worth pinning without running any of that compute.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from spectro_ui.services import dose_batch, dose_store
from spectro_ui.services import patient_export_service as export


@pytest.fixture(autouse=True)
def prefs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "prefs.json"
    monkeypatch.setenv("SPECTRO_NN_PREFS", str(path))
    dose_store._meta_cache.clear()
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Staging root with two patients, three staged timepoints each."""
    root = tmp_path / "staging"
    for patient in ("pat01", "pat02"):
        folder = export.input_dir(root, patient)
        folder.mkdir(parents=True)
        for hours in (24, 48, 168):
            (folder / f"{patient}_{hours}h.npz").write_bytes(b"")
    return root


def _settings(root: Path, **overrides: object) -> dose_batch.BatchSettings:
    base: dict = {
        "workstation": "mac",
        "dose_root": root,
        "run_id": "run_test",
        "default_model": "unet_a",
        "prefs_root": None,
    }
    base.update(overrides)
    return dose_batch.BatchSettings(**base)  # type: ignore[arg-type]


def _stub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    infer_rc: int = 0,
    dose_rc: int = 0,
    write_result: bool = True,
) -> list[str]:
    """Replace both subprocess calls; return the ordered list of calls made."""
    calls: list[str] = []

    def fake_infer(*args: object, **kwargs: object) -> int:
        calls.append("infer")
        return infer_rc

    def fake_dose(
        workstation: str,
        folder: Path,
        output: Path,
        on_line: Callable[[str], None],
        **kwargs: object,
    ) -> int:
        del workstation, folder, kwargs
        calls.append("dosimetry")
        on_line("fitting rois")
        if write_result and dose_rc == 0:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text('{"rois": {}}', encoding="utf-8")
        return dose_rc

    monkeypatch.setattr(dose_batch.compute_service, "run_inference_batch", fake_infer)
    monkeypatch.setattr(dose_batch.compute_service, "run_dosimetry", fake_dose)
    return calls


def test_each_patient_runs_inference_then_dosimetry(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub(monkeypatch)
    state = dose_batch.new_state("run_test", ["pat01", "pat02"])

    dose_batch.run_batch(state, ["pat01", "pat02"], _settings(root))

    assert calls == ["infer", "dosimetry", "infer", "dosimetry"]
    assert [r["status"] for r in state["results"]] == ["done", "done"]
    assert state["done"] == 2
    assert not state["running"]
    assert state["current"] == "done"


def test_the_run_writes_a_model_manifest_per_patient(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch)
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], _settings(root))

    manifest = export.models_json(root, "pat01", "run_test")
    assert manifest.is_file()


def test_per_timepoint_overrides_reach_the_manifest(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch)
    settings = _settings(root, model_overrides={("pat01", "pat01_48h.npz"): "unet_b"})
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], settings)

    assert state["results"][0]["models"] == "unet_a, unet_b"


def test_a_failed_inference_skips_dosimetry_for_that_patient(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub(monkeypatch, infer_rc=3)
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], _settings(root))

    assert calls == ["infer"]
    assert state["results"][0]["status"] == "inference failed"
    assert state["results"][0]["result"] == ""


def test_a_failed_dosimetry_is_recorded_without_a_bookmark(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch, dose_rc=1)
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], _settings(root))

    assert state["results"][0]["status"] == "dosimetry failed"
    assert dose_store.saved_records(None) == []


def test_finished_patients_are_bookmarked_under_patient_and_models(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch)
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], _settings(root))

    saved = dose_store.saved_records(None)
    assert [r.label for r in saved] == ["pat01 · unet_a"]
    assert saved[0].path == export.dosimetry_json(root, "pat01", "run_test")


def test_cancelling_stops_before_the_next_patient(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    cancel = threading.Event()

    def fake_infer(*args: object, **kwargs: object) -> int:
        calls.append("infer")
        cancel.set()  # a Stop click landing mid-inference
        return 1

    monkeypatch.setattr(dose_batch.compute_service, "run_inference_batch", fake_infer)
    state = dose_batch.new_state("run_test", ["pat01", "pat02"])
    state["cancel"] = cancel

    dose_batch.run_batch(state, ["pat01", "pat02"], _settings(root))

    assert calls == ["infer"]
    assert [r["status"] for r in state["results"]] == ["cancelled"]
    assert state["current"] == "cancelled"


def test_log_lines_are_tagged_with_the_patient(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(monkeypatch)
    state = dose_batch.new_state("run_test", ["pat01"])

    dose_batch.run_batch(state, ["pat01"], _settings(root))

    assert "[pat01] fitting rois" in dose_batch.log_text(state)
