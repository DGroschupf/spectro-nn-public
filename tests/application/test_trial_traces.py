"""A search trial's term-by-term curves must outlive the trial directory.

Search trials opt out of catalog registration, so the sqlite tracking adapter
discards their per-epoch metrics, and the optimizer deletes each trial's output
directory when the trial ends. search_loss_v8b lost every per-term validation
series that way, so a change of objective weights could only be answered by
retraining. The trainer now writes one line per fresh validation pass, and the
optimizer copies the traces out before it deletes the trial.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spectro_nn.application.optimizer import (
    TRIAL_TRACE_DIR,
    Optimizer,
    _preserve_trial_traces,
)
from spectro_nn.application.trainer import Trainer
from spectro_nn.application.trainer_reporting import VALIDATION_TRACE_NAME
from spectro_nn.io.grokking_trace import TRACE_NAME as GROKKING_TRACE_NAME


def _config(output_dir: object) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(output_dir=output_dir))


def _read_lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestValidationTrace:
    @staticmethod
    def _trainer(fresh: bool) -> Trainer:
        trainer = Trainer(data_port=MagicMock(), tracking_port=MagicMock())
        trainer._val_fresh = fresh
        return trainer

    def _append(self, trainer: Trainer, output_dir: object, step: int = 180) -> None:
        trainer._append_validation_trace(
            _config(output_dir),  # type: ignore[arg-type]
            phase_name="train",
            epoch_step=step,
            val_metrics={
                "val/objective": 1.31,
                "val/objective/kidney_rc_voxel": 0.95,
                "val/objective/lesion_each_rc": math.nan,
                "val/loss_total": 0.2,
                "val/patch/loss_total": 0.1,
            },
            selection=("val/objective", 1.31, 1.42),
        )

    def test_a_fresh_pass_records_every_term_and_both_selection_values(
        self, tmp_path: Path
    ) -> None:
        self._append(self._trainer(fresh=True), tmp_path)

        (record,) = _read_lines(tmp_path / "checkpoints" / VALIDATION_TRACE_NAME)
        assert record["step"] == 180
        assert record["selection_key"] == "val/objective"
        assert record["selection_raw"] == pytest.approx(1.31)
        assert record["selection_smoothed"] == pytest.approx(1.42)
        metrics = record["metrics"]
        assert isinstance(metrics, dict)
        assert metrics["val/objective/kidney_rc_voxel"] == pytest.approx(0.95)
        assert metrics["val/loss_total"] == pytest.approx(0.2)

    def test_non_finite_values_are_null_so_the_file_stays_valid_json(
        self, tmp_path: Path
    ) -> None:
        self._append(self._trainer(fresh=True), tmp_path)

        text = (tmp_path / "checkpoints" / VALIDATION_TRACE_NAME).read_text()
        assert "NaN" not in text
        (record,) = _read_lines(tmp_path / "checkpoints" / VALIDATION_TRACE_NAME)
        assert record["metrics"]["val/objective/lesion_each_rc"] is None  # type: ignore[index]

    def test_tier_one_patch_metrics_are_left_out(self, tmp_path: Path) -> None:
        self._append(self._trainer(fresh=True), tmp_path)

        (record,) = _read_lines(tmp_path / "checkpoints" / VALIDATION_TRACE_NAME)
        assert "val/patch/loss_total" not in record["metrics"]  # type: ignore[operator]

    def test_a_re_reported_epoch_writes_nothing(self, tmp_path: Path) -> None:
        self._append(self._trainer(fresh=False), tmp_path)

        assert not (tmp_path / "checkpoints" / VALIDATION_TRACE_NAME).exists()

    def test_passes_append_one_line_each(self, tmp_path: Path) -> None:
        trainer = self._trainer(fresh=True)
        self._append(trainer, tmp_path, step=175)
        self._append(trainer, tmp_path, step=180)

        records = _read_lines(tmp_path / "checkpoints" / VALIDATION_TRACE_NAME)
        assert [r["step"] for r in records] == [175, 180]

    def test_an_unwritable_trace_never_fails_training(self, tmp_path: Path) -> None:
        blocked = tmp_path / "file"
        blocked.write_text("not a directory")
        trainer = self._trainer(fresh=True)

        self._append(trainer, blocked)
        self._append(trainer, blocked)

        assert trainer._validation_trace_failed is True


class TestTracesSurviveTrialCleanup:
    @staticmethod
    def _trial_dir(tmp_path: Path, *names: str) -> Path:
        trial_dir = tmp_path / "search" / "trial_00012"
        checkpoints = trial_dir / "checkpoints"
        checkpoints.mkdir(parents=True)
        (checkpoints / "best_model.pt").write_bytes(b"weights")
        for name in names:
            (checkpoints / name).write_text(f'{{"trace": "{name}"}}\n')
        return trial_dir

    def test_cleanup_keeps_both_traces_and_deletes_the_trial(
        self, tmp_path: Path
    ) -> None:
        trial_dir = self._trial_dir(
            tmp_path, VALIDATION_TRACE_NAME, GROKKING_TRACE_NAME
        )

        Optimizer._cleanup_trial_artifacts(_config(trial_dir))  # type: ignore[arg-type]

        assert not trial_dir.exists()
        kept = tmp_path / "search" / TRIAL_TRACE_DIR / "trial_00012" / "checkpoints"
        assert sorted(p.name for p in kept.iterdir()) == sorted(
            [VALIDATION_TRACE_NAME, GROKKING_TRACE_NAME]
        )
        assert "validation_trace" in (kept / VALIDATION_TRACE_NAME).read_text()

    def test_the_kept_folder_reads_like_a_run_dir(self, tmp_path: Path) -> None:
        """``spectro grok <search>/trial_traces/trial_NNNNN`` finds the trace."""
        from spectro_nn.io.grokking_trace import trace_path

        trial_dir = self._trial_dir(tmp_path, GROKKING_TRACE_NAME)
        _preserve_trial_traces(trial_dir)

        kept_run = tmp_path / "search" / TRIAL_TRACE_DIR / "trial_00012"
        assert trace_path(kept_run).is_file()

    def test_a_trial_without_traces_leaves_no_folder(self, tmp_path: Path) -> None:
        trial_dir = self._trial_dir(tmp_path)

        Optimizer._cleanup_trial_artifacts(_config(trial_dir))  # type: ignore[arg-type]

        assert not trial_dir.exists()
        assert not (tmp_path / "search" / TRIAL_TRACE_DIR).exists()

    def test_a_failed_copy_is_logged_and_the_trial_still_cleaned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trial_dir = self._trial_dir(tmp_path, VALIDATION_TRACE_NAME)

        def refuse(*_args: object, **_kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("spectro_nn.application.optimizer.shutil.copy2", refuse)

        Optimizer._cleanup_trial_artifacts(_config(trial_dir))  # type: ignore[arg-type]

        assert not trial_dir.exists()
