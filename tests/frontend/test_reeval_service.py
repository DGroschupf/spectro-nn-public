"""Existing evaluations in run dirs, and re-scoring them without inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectro_ui.services import reeval_service


def _evaluation(run: Path, split: str, *, preds: int, config: bool = True) -> Path:
    eval_dir = run / "checkpoints" / "evaluation" / split
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.json").write_text(
        json.dumps({"objective_terms": {"body_nmae": 0.3, "lesion_each_rc_mean": 0.7}}),
        encoding="utf-8",
    )
    (eval_dir / "per_sample_metrics.json").write_text("[]", encoding="utf-8")
    for i in range(preds):
        (eval_dir / split).mkdir(exist_ok=True)
        (eval_dir / split / f"case{i}_pred.npz").write_bytes(b"")
    if config:
        (run / "checkpoints" / "config.json").write_text("{}", encoding="utf-8")
    return eval_dir


def test_lists_every_evaluation_with_its_predictions(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _evaluation(run, "test", preds=3)
    _evaluation(run, "val", preds=0)

    found = reeval_service.find_evaluations({"m": run, "elsewhere": None})

    by_split = {ev.split: ev for ev in found}
    assert set(by_split) == {"test", "val"}
    assert by_split["test"].n_predictions == 3
    assert by_split["test"].preds_dir == run / "checkpoints/evaluation/test/test"
    assert by_split["test"].headline == {"lesion_each_rc_mean": 0.7, "body_nmae": 0.3}
    assert not by_split["val"].rescorable


def test_rescore_spec_scores_the_saved_predictions_with_the_run_config(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    eval_dir = _evaluation(run, "test", preds=1)
    (ev,) = reeval_service.find_evaluations({"m": run})

    spec = ev.spec(workers=4)

    assert spec.source == str(eval_dir / "test")
    assert spec.metrics_path == eval_dir / "metrics.json"
    assert spec.model_ref == "m"
    assert not spec.infer
    assert spec.config == run / "checkpoints" / "config.json"
    assert spec.workers == 4


def test_without_a_run_config_the_spec_leaves_the_keys_to_eval_preds(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    _evaluation(run, "test", preds=1, config=False)
    (ev,) = reeval_service.find_evaluations({"m": run})

    assert ev.spec().config is None


def test_no_predictions_no_spec(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _evaluation(run, "val", preds=0)
    (ev,) = reeval_service.find_evaluations({"m": run})

    with pytest.raises(ValueError, match="no prediction NPZs"):
        ev.spec()


def test_archive_keeps_both_metric_files(tmp_path: Path) -> None:
    run = tmp_path / "run"
    eval_dir = _evaluation(run, "test", preds=1)
    (ev,) = reeval_service.find_evaluations({"m": run})

    kept = reeval_service.archive_metrics(ev)

    assert kept is not None and kept.parent == eval_dir
    assert kept.name.startswith("previous_")
    assert {p.name for p in kept.iterdir()} == {
        "metrics.json",
        "per_sample_metrics.json",
    }
    # The archive is a folder without NPZs: listing again still finds one evaluation.
    assert len(reeval_service.find_evaluations({"m": run})) == 1
