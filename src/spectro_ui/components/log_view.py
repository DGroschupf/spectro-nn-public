"""Shared log rendering for pages that drive the ``spectro`` CLI.

Subprocess output is streamed line-by-line into the UI. Painting every line
costs a websocket round trip each time, and an unbounded ``st.code`` block
grows the page until the controls are scrolled off screen — so the widget here
is a fixed-height, autoscrolling box that repaints on a timer, and the text is
kept in a bounded ring buffer.

Lines are shown newest-first: the interesting end of a job log is its tail, so
it belongs where the eye already is instead of behind a scroll. (Multi-line
tracebacks therefore read bottom-up — pass ``newest_first=False`` where that
matters.)

The finished log is also parked in ``st.session_state`` so it survives the
rerun that follows the next widget interaction (Streamlit would otherwise
discard it, taking the failure message with it).
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

LOG_HEIGHT = 320
"""Default pixel height of a log box — tall enough to read, short enough to
keep the buttons below it in view."""

_MAX_LINES = 3000
"""Ring-buffer size. Beyond this the head is dropped; the full log is on disk
(training) or in the CLI's own output anyway."""

_REPAINT_INTERVAL = 0.2
"""Seconds between repaints while streaming. Chatty jobs (per-batch progress)
would otherwise spend more time rendering than computing."""

_STATE_PREFIX = "_log:"


@dataclass(frozen=True)
class StreamResult:
    """Outcome of a streamed run: process exit code plus the captured text."""

    returncode: int
    text: str

    @property
    def ok(self) -> bool:
        """Whether the process exited 0."""
        return self.returncode == 0


def box(
    text: str,
    *,
    height: int | None = LOG_HEIGHT,
    empty: str = "(no output)",
    newest_first: bool = True,
) -> None:
    """Render *text* as a fixed-height, wrapped, scrollable log block.

    With *newest_first* (the default) the line order is flipped so the most
    recent output sits at the top of the box, no scrolling needed to see where
    a job currently is.
    """
    if not text:
        st.code(empty, language=None, height=height, wrap_lines=True)
        return
    body = "\n".join(reversed(text.splitlines())) if newest_first else text
    st.code(body, language=None, height=height, wrap_lines=True)


def _tail(lines: Iterable[str], n: int = 3) -> str:
    """Last *n* non-blank lines — the useful part of a failure message."""
    kept = [line for line in lines if line.strip()][-n:]
    return "\n".join(kept)


def stream(
    runner: Callable[[Callable[[str], None]], int],
    *,
    label: str,
    success: str | None = None,
    key: str | None = None,
    height: int = LOG_HEIGHT,
    expanded: bool = True,
    newest_first: bool = True,
) -> StreamResult:
    """Run *runner(on_line)* inside a status block, streaming its output.

    *label* names the work while it runs; the block collapses to a "done" state
    on exit code 0 and stays open, marked failed, otherwise. *success* is shown
    below the block when it succeeds — use it for the "and here is where the
    result went" follow-up. Passing *key* stores the log for :func:`replay`.
    Set *newest_first* false for output that only reads top-down, such as a
    composed config dump or a traceback.
    """
    lines: deque[str] = deque(maxlen=_MAX_LINES)
    last_paint = 0.0

    with st.status(label, expanded=expanded) as status:
        if newest_first:
            st.caption("Newest lines first")
        slot = st.empty()

        def on_line(line: str) -> None:
            nonlocal last_paint
            lines.append(line)
            now = time.monotonic()
            if now - last_paint >= _REPAINT_INTERVAL:
                last_paint = now
                with slot:
                    box("\n".join(lines), height=height, newest_first=newest_first)

        try:
            rc = runner(on_line)
        except Exception as exc:  # noqa: BLE001 - surfaced in the status block
            lines.append(f"{type(exc).__name__}: {exc}")
            rc = -1
        with slot:
            box("\n".join(lines), height=height, newest_first=newest_first)
        status.update(
            label=f"{label} — done" if rc == 0 else f"{label} — failed (exit {rc})",
            state="complete" if rc == 0 else "error",
            expanded=rc != 0,
        )

    text = "\n".join(lines)
    if key:
        st.session_state[_STATE_PREFIX + key] = text
    if rc == 0:
        if success:
            st.success(success, icon=":material/check_circle:")
    else:
        detail = _tail(lines)
        st.error(
            f"Exit code {rc}." + (f"\n\n```\n{detail}\n```" if detail else ""),
            icon=":material/error:",
        )
    return StreamResult(rc, text)


def replay(
    key: str,
    *,
    label: str = "Previous log",
    height: int = LOG_HEIGHT,
    newest_first: bool = True,
) -> bool:
    """Show the stored log for *key* in a collapsed expander. False if none."""
    text = st.session_state.get(_STATE_PREFIX + key)
    if not text:
        return False
    with st.expander(label, icon=":material/receipt_long:"):
        box(text, height=height, newest_first=newest_first)
        if st.button("Clear", key=f"clear_{key}", icon=":material/close:"):
            st.session_state.pop(_STATE_PREFIX + key, None)
            st.rerun()
    return True


def store(key: str, text: str) -> None:
    """Park *text* under *key* so :func:`replay` picks it up next rerun."""
    st.session_state[_STATE_PREFIX + key] = text


# ---------------------------------------------------------------------------
# Log panel — one widget for every "read a job's output" surface
# ---------------------------------------------------------------------------
#
# Pages used to hand-roll this: a Show/Hide button, a tail-size slider, a
# Refresh button and a bare box, spelled differently on every page and with no
# way to search a 20k-line training log. The panel below is the single
# implementation: filter, tail size, order, follow-while-running and download,
# with the file read bounded from the end so following a huge log stays cheap.

TAIL_CHOICES: tuple[int, ...] = (200, 1000, 5000)
"""Tail sizes offered in the panel toolbar; ``0`` means "whole file"."""

_MAX_TAIL_BYTES = 4_000_000
"""Never read more than this much of a log file's tail into memory."""

_POLL_SECONDS = 2.0
"""How often a followed log repaints. Fast enough to feel live, slow enough
that a chatty job does not spend the session rerunning the page."""


@dataclass(frozen=True)
class _PanelPrefs:
    """Toolbar state of one log panel."""

    lines: int
    query: str
    newest_first: bool
    follow: bool


def read_tail(path: Path, n_lines: int = 400) -> str:
    """Last *n_lines* of a file, reading only the tail bytes it needs.

    ``n_lines <= 0`` reads the whole file (still capped at
    ``_MAX_TAIL_BYTES`` so a runaway log cannot exhaust memory). Unreadable or
    missing files return an empty string — callers render their own hint.
    """
    try:
        size = path.stat().st_size
        # ~400 bytes/line is a generous estimate for CLI output; re-reading a
        # bit more than needed is far cheaper than reading a whole training log.
        want = _MAX_TAIL_BYTES if n_lines <= 0 else min(n_lines * 400, _MAX_TAIL_BYTES)
        start = max(0, size - want)
        with path.open("rb") as fh:
            fh.seek(start)
            raw = fh.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    if start:
        # Reading from a byte offset almost always lands mid-line.
        text = text.split("\n", 1)[-1]
    lines = text.splitlines()
    return "\n".join(lines if n_lines <= 0 else lines[-n_lines:])


def filter_text(text: str, query: str) -> str:
    """Keep the lines of *text* containing every whitespace-separated term.

    Terms are matched case-insensitively and ANDed, so ``error epoch`` finds
    the line mentioning both. A term prefixed with ``-`` excludes instead.
    """
    terms = [t.lower() for t in query.split() if t.strip()]
    if not terms:
        return text
    wanted = [t for t in terms if not t.startswith("-")]
    unwanted = [t[1:] for t in terms if t.startswith("-") and len(t) > 1]
    kept = [
        line
        for line in text.splitlines()
        if all(t in line.lower() for t in wanted)
        and not any(t in line.lower() for t in unwanted)
    ]
    return "\n".join(kept)


def _toolbar(
    key: str, *, live: bool, default_lines: int, show_tail: bool = True
) -> _PanelPrefs:
    """Filter / tail-size / order / follow controls, laid out in one row.

    *show_tail* is off for callers that already decide how much log to hand
    over (a remote tail fetched over ssh) — two "how many lines" controls one
    above the other only raises the question of which one wins.
    """
    left, right = st.columns([3, 4], vertical_alignment="bottom")
    query = left.text_input(
        "Filter",
        key=f"{key}_q",
        placeholder="filter lines — 'error', '-debug'…",
        icon=":material/filter_alt:",
        label_visibility="collapsed",
    )
    with right.container(horizontal=True, vertical_alignment="center"):
        lines = (
            st.segmented_control(
                "Tail",
                options=[*TAIL_CHOICES, 0],
                format_func=lambda n: "all" if n == 0 else f"{n:,}",
                default=default_lines,
                key=f"{key}_n",
                label_visibility="collapsed",
                help="How many lines from the end of the log to show.",
            )
            if show_tail
            else 0
        )
        newest_first = st.toggle(
            "Newest first",
            value=False,
            key=f"{key}_order",
            help="Off reads top-down (tracebacks stay readable); on puts the "
            "latest line at the top of the box.",
        )
        follow = (
            st.toggle(
                "Follow",
                value=True,
                key=f"{key}_follow",
                help="Repaint the box every few seconds while the job runs.",
            )
            if live
            else False
        )
    return _PanelPrefs(
        lines=int(lines if lines is not None else default_lines),
        query=query or "",
        newest_first=bool(newest_first),
        follow=bool(follow),
    )


def _render_body(
    text: str, prefs: _PanelPrefs, *, height: int, empty: str, source: str = ""
) -> None:
    """Filter, count and draw the log text plus its status caption."""
    total = len(text.splitlines()) if text else 0
    shown = filter_text(text, prefs.query)
    hits = len(shown.splitlines()) if shown else 0
    if prefs.query and not hits:
        st.caption(f"No line matches `{prefs.query}` in the last {total} lines.")
    box(shown, height=height, empty=empty, newest_first=prefs.newest_first)
    parts = [f"{hits} of {total} lines" if prefs.query else f"{total} lines"]
    if source:
        parts.append(f"`{source}`")
    st.caption(" · ".join(parts))


def panel(
    text: str,
    *,
    key: str,
    live: bool = False,
    height: int = LOG_HEIGHT,
    empty: str = "(no output yet)",
    show_tail: bool = True,
) -> None:
    """Toolbar + box for *text*, without a fragment of its own.

    Use this when the caller already repaints on a timer (a progress block
    polling a background batch, say): Streamlit reruns the enclosing fragment,
    and a second one nested inside it would only add a second timer.
    """
    _render_body(
        text,
        _toolbar(key, live=live, default_lines=1000, show_tail=show_tail),
        height=height,
        empty=empty,
    )


def file_panel(
    path: Path | None,
    *,
    key: str,
    live: bool = False,
    height: int = LOG_HEIGHT,
    default_lines: int = 1000,
    empty: str = "(log not written yet)",
) -> None:
    """Tail a log file with a filter, an order toggle and a download button.

    With *live* the panel offers a Follow toggle and repaints itself on a timer
    while it is on — no Refresh button to remember, and no page-wide rerun,
    since only this fragment re-executes.
    """
    if path is None:
        st.caption(empty)
        return

    def _draw() -> None:
        prefs = _toolbar(key, live=live, default_lines=default_lines)
        text = read_tail(path, prefs.lines)
        _render_body(text, prefs, height=height, empty=empty, source=str(path))
        if text:
            st.download_button(
                "Download log",
                data=read_tail(path, 0).encode("utf-8"),
                file_name=path.name or "log.txt",
                mime="text/plain",
                key=f"{key}_dl",
                icon=":material/download:",
            )

    if live and follows(key):
        st.fragment(run_every=_POLL_SECONDS)(_draw)()
    else:
        _draw()


def follows(key: str) -> bool:
    """Whether the panel under *key* currently has Follow switched on."""
    return bool(st.session_state.get(f"{key}_follow", True))
