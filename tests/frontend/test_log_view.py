"""Log tailing and filtering — the parts of the log panel that are not widgets.

A training log grows without bound and the UI re-reads it on every rerun, so
the tail must be read from the end of the file, not by loading all of it.
"""

from __future__ import annotations

from pathlib import Path

from spectro_ui.components import log_view
from spectro_ui.services import compute_service


def _log(tmp_path: Path, n_lines: int) -> Path:
    path = tmp_path / "train_stdout.log"
    path.write_text(
        "\n".join(f"line {i:05d}" for i in range(n_lines)) + "\n", encoding="utf-8"
    )
    return path


def test_read_tail_returns_the_last_lines(tmp_path: Path) -> None:
    path = _log(tmp_path, 500)

    tail = log_view.read_tail(path, 10).splitlines()

    assert len(tail) == 10
    assert tail[-1] == "line 00499"


def test_read_tail_never_splits_a_line_in_half(tmp_path: Path) -> None:
    """Reading from a byte offset lands mid-line; that fragment must be dropped."""
    path = _log(tmp_path, 20_000)

    for line in log_view.read_tail(path, 50).splitlines():
        assert line.startswith("line ")


def test_read_tail_reads_the_whole_file_for_n_lines_zero(tmp_path: Path) -> None:
    path = _log(tmp_path, 300)

    assert len(log_view.read_tail(path, 0).splitlines()) == 300


def test_read_tail_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert log_view.read_tail(tmp_path / "nope.log", 10) == ""


def test_compute_service_tail_file_agrees_with_the_panel(tmp_path: Path) -> None:
    path = _log(tmp_path, 5_000)

    assert compute_service.tail_file(path, 25) == log_view.read_tail(path, 25)


def test_filter_text_ands_terms_and_excludes_minus_terms() -> None:
    text = "\n".join(
        [
            "epoch 1 loss 0.5",
            "epoch 2 loss 0.4",
            "WARNING epoch 2 slow batch",
            "done",
        ]
    )

    assert log_view.filter_text(text, "epoch 2").splitlines() == [
        "epoch 2 loss 0.4",
        "WARNING epoch 2 slow batch",
    ]
    assert log_view.filter_text(text, "epoch -warning").splitlines() == [
        "epoch 1 loss 0.5",
        "epoch 2 loss 0.4",
    ]


def test_filter_text_is_case_insensitive_and_passes_through_empty_queries() -> None:
    text = "Epoch 3\nnothing"

    assert log_view.filter_text(text, "epoch") == "Epoch 3"
    assert log_view.filter_text(text, "   ") == text


_PANEL_SCRIPT = """
import sys
from pathlib import Path

sys.path.insert(0, {repo!r})

from spectro_ui.components import log_view

log_view.file_panel(Path({log!r}), key="t", live=True)
log_view.panel("in memory line", key="mem", live=False)
"""


def test_the_panel_widgets_render_for_a_live_log(tmp_path: Path) -> None:
    """The toolbar mixes segmented_control / toggles / download — run it once."""
    from streamlit.testing.v1 import AppTest

    log = _log(tmp_path, 40)
    script = tmp_path / "panel_app.py"
    script.write_text(
        _PANEL_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[2] / "src"), log=str(log)
        ),
        encoding="utf-8",
    )

    app = AppTest.from_file(str(script), default_timeout=30).run()

    assert not app.exception, [e.value for e in app.exception]
    # Filter box + tail size + order toggle, and Follow only on the live panel.
    assert [t.label for t in app.toggle] == ["Newest first", "Follow", "Newest first"]
    assert "line 00039" in app.code[0].value
