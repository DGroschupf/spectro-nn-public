"""Shared helpers for the documentation guards.

The guards read Markdown as plain text. They never build the site, so they
run in the normal test environment without the ``docs`` dependency group.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"

_BACKTICKED = re.compile(r"`([^`\n]+)`")
_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")


def expand_braces(token: str) -> list[str]:
    """Expand shell-style ``{a,b}`` alternatives: ``run_{x,y}.sh`` → both names."""
    match = _BRACES.search(token)
    if match is None:
        return [token]
    head, tail = token[: match.start()], token[match.end() :]
    return [
        expanded
        for option in match.group(1).split(",")
        for expanded in expand_braces(f"{head}{option}{tail}")
    ]


def backticked_names(text: str) -> set[str]:
    """Every inline-code token in ``text``, brace-expanded, plus its basename."""
    names: set[str] = set()
    for token in _BACKTICKED.findall(text):
        for expanded in expand_braces(token.strip()):
            names.add(expanded)
            names.add(expanded.rsplit("/", 1)[-1])
    return names


@pytest.fixture
def read_doc() -> Callable[[str], str]:
    """Return a reader for a page under ``docs/`` by its relative path."""

    def _read(relative: str) -> str:
        return (DOCS_DIR / relative).read_text(encoding="utf-8")

    return _read
