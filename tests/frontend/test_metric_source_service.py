"""Sources feeding the Compare page: run dirs, loose paths, catalog blobs."""

from __future__ import annotations

import json
from pathlib import Path

from spectro_ui.services import metric_source_service as msrc

METRICS = {"output_metrics_mean": {"ssim": 0.8}}
PER_SAMPLE = [
    {
        "sample_idx": 0,
        "patient_id": "patient001",
        "output": {"kidney": {"rc": 0.9}},
        "input": {"kidney": {"rc": 0.7}},
    }
]


def _run_dir(tmp_path: Path, *, with_per_sample: bool = True) -> Path:
    eval_dir = tmp_path / "checkpoints" / "evaluation" / "test"
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.json").write_text(json.dumps(METRICS), encoding="utf-8")
    if with_per_sample:
        (eval_dir / "per_sample_metrics.json").write_text(
            json.dumps(PER_SAMPLE), encoding="utf-8"
        )
    return tmp_path


def test_run_dir_source_picks_up_the_sibling_per_sample_file(tmp_path: Path) -> None:
    source = msrc.from_run_dir("run-a", _run_dir(tmp_path), run_id="abc123")

    assert source is not None
    assert source.payload == METRICS
    assert source.per_sample.ok
    assert source.has_run_history


def test_run_dir_without_metrics_reports_the_reason(tmp_path: Path) -> None:
    source = msrc.from_run_dir("run-a", tmp_path, run_id="abc123")

    assert source is not None
    assert source.payload == {}
    assert "metrics.json" in (source.error or "")


def test_run_dir_source_accepts_a_per_sample_override(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path, with_per_sample=False)
    external = tmp_path.parent / "external_per_sample.json"
    external.write_text(json.dumps(PER_SAMPLE), encoding="utf-8")

    source = msrc.from_run_dir(
        "run-a", run_dir, run_id="abc123", per_sample_override=str(external)
    )

    assert source is not None
    assert source.per_sample.ok
    assert source.per_sample.path == external


def test_path_source_finds_per_sample_beside_metrics(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    metrics_path = run_dir / "checkpoints" / "evaluation" / "test" / "metrics.json"

    source = msrc.from_metrics_path("adhoc", str(metrics_path))

    assert source.origin == msrc.ORIGIN_PATH
    assert source.payload == METRICS
    assert source.per_sample.ok
    assert not source.has_run_history


def test_path_source_missing_file_is_an_error_not_a_crash(tmp_path: Path) -> None:
    source = msrc.from_metrics_path("adhoc", str(tmp_path / "nope.json"))

    assert source.payload == {}
    assert "file not found" in (source.error or "")


def test_catalog_source_parses_a_json_string_blob() -> None:
    source = msrc.from_catalog_metrics("eval-1", json.dumps(METRICS))

    assert source.origin == msrc.ORIGIN_CATALOG_EVAL
    assert source.payload == METRICS
    assert not source.per_sample.ok  # nothing inline, nothing attached


def test_catalog_source_uses_inline_evalpreds_per_sample() -> None:
    payload = {
        "aggregated": {"ssim": {"mean": 0.7}},
        "per_sample": [{"file": "/p/patient001_pred.npz", "rc_kidney": 0.9}],
    }

    source = msrc.from_catalog_metrics("eval-1", payload)

    assert source.is_evalpreds
    assert source.per_sample.ok
    assert len(source.per_sample.records) == 1


def test_catalog_source_reports_unparsable_blob() -> None:
    source = msrc.from_catalog_metrics("eval-1", "{broken")

    assert source.payload == {}
    assert "could not parse" in (source.error or "")


def test_payloads_skips_sources_that_failed_to_load(tmp_path: Path) -> None:
    eval_dir = _run_dir(tmp_path) / "checkpoints" / "evaluation" / "test"
    good = msrc.from_metrics_path("good", str(eval_dir / "metrics.json"))
    bad = msrc.from_metrics_path("bad", str(tmp_path / "nope.json"))

    assert msrc.payloads([good, bad]) == {"good": METRICS}
