"""Per-sample loading and mixed-schema aggregation for the Compare page.

``per_sample_metrics.json`` exists in two shapes — the evaluator's nested
``output``/``input`` records and the flat evaluate-preds ones (optionally
wrapped in a ``per_sample`` object).  The loader used to accept only a plain
JSON array and returned ``[]`` for everything else, which the UI reported as
"file not found".  These pin the detection, the error reporting and the
dispatch to the right flattener.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectro_ui.services import metric_service as ms

EVALUATOR_RECORDS = [
    {
        "sample_idx": 0,
        "patient_id": "patient001",
        "output": {"kidney": {"rc": 0.9, "nmae": 0.1}},
        "input": {"kidney": {"rc": 0.7, "nmae": 0.3}},
    },
    {
        "sample_idx": 1,
        "patient_id": "patient002",
        "output": {"kidney": {"rc": 1.1, "nmae": 0.2}},
        "input": {"kidney": {"rc": 0.6, "nmae": 0.4}},
    },
]

EVALPREDS_RECORDS = [
    {"file": "/preds/patient001_pred.npz", "rc_kidney": 0.9, "input_rc_kidney": 0.7},
    {"file": "/preds/patient002_pred.npz", "rc_kidney": 1.1, "input_rc_kidney": 0.6},
]


def _write(run_dir: Path, payload: object) -> Path:
    eval_dir = run_dir / "checkpoints" / "evaluation" / "test"
    eval_dir.mkdir(parents=True, exist_ok=True)
    path = eval_dir / "per_sample_metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_evaluator_records_are_detected_and_flattened(tmp_path: Path) -> None:
    _write(tmp_path, EVALUATOR_RECORDS)

    load = ms.load_per_sample(tmp_path)

    assert load.schema == ms.SCHEMA_EVALUATOR
    assert load.ok
    frame = ms.per_sample_dataframe_for(load)
    assert set(frame["patient_id"]) == {"patient001", "patient002"}
    assert set(frame["source"]) == {"output", "input"}


def test_flat_evalpreds_records_are_detected_and_flattened(tmp_path: Path) -> None:
    _write(tmp_path, EVALPREDS_RECORDS)

    load = ms.load_per_sample(tmp_path)

    assert load.schema == ms.SCHEMA_EVALPREDS
    frame = ms.per_sample_dataframe_for(load)
    assert set(frame["patient_id"]) == {"patient001", "patient002"}
    assert set(frame["organ"]) == {"kidney"}


def test_evalpreds_object_wrapper_is_unwrapped(tmp_path: Path) -> None:
    _write(tmp_path, {"aggregated": {}, "per_sample": EVALPREDS_RECORDS})

    load = ms.load_per_sample(tmp_path)

    assert load.schema == ms.SCHEMA_EVALPREDS
    assert len(load.records) == 2


def test_missing_file_reports_the_directory_searched(tmp_path: Path) -> None:
    load = ms.load_per_sample(tmp_path)

    assert not load.ok
    assert load.schema == ms.SCHEMA_MISSING
    assert str(tmp_path) in (load.error or "")


def test_corrupt_file_reports_a_parse_error_not_absence(tmp_path: Path) -> None:
    path = _write(tmp_path, EVALUATOR_RECORDS)
    path.write_text("{broken", encoding="utf-8")

    load = ms.load_per_sample(tmp_path)

    assert not load.ok
    assert load.schema == ms.SCHEMA_UNKNOWN
    assert load.path == path
    assert load.error


def test_unrecognised_layout_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, {"something": "else"})

    load = ms.load_per_sample(tmp_path)

    assert load.schema == ms.SCHEMA_UNKNOWN
    assert "unrecognised layout" in (load.error or "")


def test_override_path_wins_over_discovery(tmp_path: Path) -> None:
    _write(tmp_path, EVALUATOR_RECORDS)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps(EVALPREDS_RECORDS), encoding="utf-8")

    load = ms.load_per_sample(tmp_path, override=elsewhere)

    assert load.path == elsewhere
    assert load.schema == ms.SCHEMA_EVALPREDS


def test_override_pointing_nowhere_is_reported(tmp_path: Path) -> None:
    load = ms.load_per_sample(tmp_path, override=tmp_path / "nope.json")

    assert not load.ok
    assert "file not found" in (load.error or "")


def test_metrics_result_keeps_path_and_error(tmp_path: Path) -> None:
    payload, path, error = ms.load_metrics_result(tmp_path)
    assert payload is None and path is None and "metrics.json" in (error or "")

    eval_dir = tmp_path / "checkpoints" / "evaluation" / "test"
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.json").write_text("{oops", encoding="utf-8")

    payload, path, error = ms.load_metrics_result(tmp_path)
    assert payload is None
    assert path == eval_dir / "metrics.json"
    assert error


def test_mixed_schema_payloads_share_one_frame() -> None:
    evaluator_payload = {
        "output_metrics_mean": {"ssim": 0.8},
        "output_metrics_std": {"ssim": 0.05},
        "organ_metrics": {"kidney": {"rc": {"output": 0.9, "output_std": 0.1}}},
    }
    evalpreds_payload = {
        "aggregated": {
            "ssim": {"mean": 0.7, "std": 0.02},
            "rc_kidney": {"mean": 1.05, "std": 0.03},
        }
    }
    payloads = {"trained": evaluator_payload, "preds": evalpreds_payload}

    agg = ms.aggregate_dataframe_multi(payloads)
    organ = ms.organ_dataframe_multi(payloads)

    assert set(agg["run"]) == {"trained", "preds"}
    assert 0.8 in set(agg["value"]) and 0.7 in set(agg["value"])
    assert set(organ["run"]) == {"trained", "preds"}
    assert set(organ["organ"]) == {"kidney"}


class TestLoadCaching:
    """Discovery and decoding are cached so a rerun does not re-scan the run
    dirs on the network mount.  Neither cache may hide a file that appears or
    changes mid-session — the Download-metrics button does exactly that."""

    def test_a_metrics_file_written_after_a_miss_is_still_found(
        self, tmp_path: Path
    ) -> None:
        assert ms.load_metrics_result(tmp_path)[0] is None

        (tmp_path / "metrics.json").write_text('{"ssim": 0.9}', encoding="utf-8")

        payload, path, error = ms.load_metrics_result(tmp_path)
        assert payload == {"ssim": 0.9}
        assert path == tmp_path / "metrics.json"
        assert error is None

    def test_rewriting_a_metrics_file_is_picked_up(self, tmp_path: Path) -> None:
        target = tmp_path / "metrics.json"
        target.write_text('{"ssim": 0.5}', encoding="utf-8")
        assert ms.load_metrics_result(tmp_path)[0] == {"ssim": 0.5}

        target.write_text('{"ssim": 0.95, "vaa": 70.0}', encoding="utf-8")

        assert ms.load_metrics_result(tmp_path)[0] == {"ssim": 0.95, "vaa": 70.0}

    def test_a_deleted_file_stops_being_reported(self, tmp_path: Path) -> None:
        target = tmp_path / "metrics.json"
        target.write_text("{}", encoding="utf-8")
        assert ms.load_metrics_result(tmp_path)[1] == target

        target.unlink()

        assert ms.load_metrics_result(tmp_path)[1] is None

    def test_the_run_dir_is_scanned_once_per_resolved_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rglob is the expensive half on an NFS mount."""
        nested = tmp_path / "checkpoints" / "evaluation" / "test"
        nested.mkdir(parents=True)
        (nested / "metrics.json").write_text("{}", encoding="utf-8")
        ms.load_metrics_result(tmp_path)

        calls: list[str] = []
        original = Path.rglob

        def counting_rglob(self: Path, pattern: str, **kwargs: object):  # noqa: ANN202
            calls.append(pattern)
            return original(self, pattern, **kwargs)

        monkeypatch.setattr(Path, "rglob", counting_rglob)
        ms.load_metrics_result(tmp_path)

        assert calls == []
