"""``io.grokking_trace`` must survive reading a file that is still being written.

A diagnostic that raises on a torn last line is unavailable exactly when
someone is trying to find out why a run died.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _write(path: Path, rows: list[dict[str, object]], *, tail: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail)
    return path


def _row(step: int) -> dict[str, object]:
    return {
        "step": step,
        "phase": "train",
        "train_loss": 1.0 / (step + 1),
        "weight_norm": 100.0,
        "val_selection": None,
        "train_val_gap": 0.01,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "optimizer": "adamw",
    }


class TestTracePath:
    def test_a_run_dir_gets_the_checkpoints_subdir(self) -> None:
        from spectro_nn.io.grokking_trace import TRACE_NAME, trace_path

        assert trace_path(Path("/runs/x")) == Path("/runs/x/checkpoints") / TRACE_NAME

    def test_a_checkpoints_dir_is_taken_as_is(self) -> None:
        """A path pasted from a log or a file browser must work either way."""
        from spectro_nn.io.grokking_trace import TRACE_NAME, trace_path

        given = Path("/runs/x/checkpoints")

        assert trace_path(given) == given / TRACE_NAME


class TestReadRecords:
    def test_it_reads_every_complete_line(self, tmp_path: Path) -> None:
        from spectro_nn.io.grokking_trace import read_records

        path = _write(tmp_path / "t.jsonl", [_row(i) for i in range(5)])

        assert len(read_records(path)) == 5

    def test_a_torn_final_line_is_dropped_not_raised(self, tmp_path: Path) -> None:
        """This is the NORMAL state of a file a running trainer is appending to."""
        from spectro_nn.io.grokking_trace import read_records

        path = _write(tmp_path / "t.jsonl", [_row(i) for i in range(3)], tail='{"ste')

        assert len(read_records(path)) == 3

    def test_blank_lines_are_ignored(self, tmp_path: Path) -> None:
        from spectro_nn.io.grokking_trace import read_records

        path = _write(tmp_path / "t.jsonl", [_row(0)], tail="\n\n")

        assert len(read_records(path)) == 1

    def test_a_non_object_line_is_dropped(self, tmp_path: Path) -> None:
        from spectro_nn.io.grokking_trace import read_records

        path = _write(tmp_path / "t.jsonl", [_row(0)], tail="[1, 2, 3]\n")

        assert len(read_records(path)) == 1

    def test_a_missing_file_raises_rather_than_returning_empty(
        self, tmp_path: Path
    ) -> None:
        """Absent and corrupt are different situations the caller reports apart."""
        from spectro_nn.io.grokking_trace import read_records

        with pytest.raises(FileNotFoundError):
            read_records(tmp_path / "nope.jsonl")


class TestLoadTrace:
    def test_it_builds_the_dataclass_analyse_takes(self, tmp_path: Path) -> None:
        from spectro_nn.core.grokking import analyse
        from spectro_nn.io.grokking_trace import load_trace, trace_path

        _write(trace_path(tmp_path), [_row(i) for i in range(40)])
        trace = load_trace(tmp_path)

        assert len(trace.steps) == 40
        assert trace.weight_decay == 0.01
        assert trace.optimizer == "adamw"
        # Round-trips into a report without raising — the point of the module.
        assert analyse(trace).regime is not None
