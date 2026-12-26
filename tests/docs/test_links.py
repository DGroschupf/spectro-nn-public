"""Links and file paths in the docs point at things that exist.

* Every relative Markdown link, in every page, resolves to a file, and a
  ``page.md#heading`` link resolves to a heading of that page.
* Every backticked repository path (``src/…``, ``slurm/…``, ``core/…``) in a
  *Current* page exists. Historical and plan pages describe a past state of the
  code and are exempt from this check.
* Every page outside ``docs/cli/`` opens with a status line.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from .conftest import DOCS_DIR, REPO_ROOT, expand_braces

_GENERATED = {DOCS_DIR / "reference" / "configuration.md"}
_SKIPPED_DIRS = {DOCS_DIR / "_build", DOCS_DIR / "reference" / "api"}

_FENCE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)
_MD_LINK_TEXT = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BACKTICKED = re.compile(r"`([^`\n]+)`")
_STATUS = re.compile(r"\*\*Status:\*\*\s*(\w+)")

# First path component of a backticked token that names a repository file. A
# layer name (`core/…`) is read relative to src/spectro_nn, the way the docs
# write it.
_REPO_ROOTS = {"src", "docs", "configs", "scripts", "slurm", "tests"}
_PACKAGE_ROOTS = {"spectro_nn", "spectro_db", "spectro_ui"}
_LAYERS = {
    "core",
    "ports",
    "adapters",
    "application",
    "orchestration",
    "io",
    "config",
    "cli",
}
_PATH_TOKEN = re.compile(
    r"^[\w.-]+(/[\w.-]+)*(\.(py|md|ya?ml|sh|tmpl|toml|json|def|ipynb)|/)$"
)


def _pages() -> list[Path]:
    pages = [
        p
        for p in DOCS_DIR.rglob("*.md")
        if p not in _GENERATED and not any(p.is_relative_to(d) for d in _SKIPPED_DIRS)
    ]
    return sorted([*pages, REPO_ROOT / "README.md"])


def _page_id(page: Path) -> str:
    return str(page.relative_to(REPO_ROOT))


def _prose(text: str) -> str:
    """Page text without fenced code blocks (links there are examples, not links)."""
    return _FENCE.sub("", text)


def _slugs(heading: str) -> set[str]:
    """Anchor ids of a heading: MyST's GitHub-style slug and GitLab's variant."""
    text = _MD_LINK_TEXT.sub(r"\1", heading).replace("`", "").strip().lower()
    myst = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
    return {myst, re.sub(r"-{2,}", "-", myst)}


def _anchors(page: Path) -> set[str]:
    anchors: set[str] = set()
    for heading in _HEADING.findall(_prose(page.read_text(encoding="utf-8"))):
        anchors |= _slugs(heading)
    return anchors


def _status(text: str) -> str | None:
    head = "\n".join(text.splitlines()[:12])
    match = _STATUS.search(head)
    return match.group(1) if match else None


def _broken_links(page: Path) -> list[str]:
    broken: list[str] = []
    prose = _INLINE_CODE.sub("", _prose(page.read_text(encoding="utf-8")))
    for target in _LINK.findall(prose):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http:, mailto:, …
            continue
        path_part, _, anchor = target.partition("#")
        resolved = (page.parent / path_part).resolve() if path_part else page
        if not resolved.exists():
            broken.append(f"{target} (no such file)")
        elif anchor and resolved.suffix == ".md" and anchor not in _anchors(resolved):
            broken.append(f"{target} (no such heading)")
    return broken


def _path_candidates(token: str) -> list[Path] | None:
    """Where a backticked token would live, or None when it is not a repo path."""
    if not _PATH_TOKEN.match(token) or "/" not in token:
        return None
    first = token.split("/", 1)[0]
    if first in _REPO_ROOTS:
        return [REPO_ROOT / token]
    if first in _PACKAGE_ROOTS:
        return [REPO_ROOT / "src" / token]
    if first in _LAYERS:
        return [REPO_ROOT / "src" / "spectro_nn" / token]
    return None


def _missing_paths(page: Path) -> list[str]:
    missing: list[str] = []
    for token in _BACKTICKED.findall(_prose(page.read_text(encoding="utf-8"))):
        for expanded in expand_braces(token.strip()):
            candidates = _path_candidates(expanded)
            if candidates is not None and not any(c.exists() for c in candidates):
                missing.append(expanded)
    return sorted(set(missing))


@pytest.mark.parametrize("page", _pages(), ids=_page_id)
def test_relative_links_resolve(page: Path) -> None:
    broken = _broken_links(page)
    assert not broken, f"{_page_id(page)}: {broken}"


@pytest.mark.parametrize("page", _pages(), ids=_page_id)
def test_repo_paths_exist_in_current_pages(page: Path) -> None:
    if _status(page.read_text(encoding="utf-8")) in {"Historical", "Plan"}:
        pytest.skip("describes a past state of the code")
    missing = _missing_paths(page)
    assert not missing, f"{_page_id(page)} names paths that do not exist: {missing}"


_STATUS_PAGES = [
    p
    for p in _pages()
    if p.is_relative_to(DOCS_DIR) and not p.is_relative_to(DOCS_DIR / "cli")
]


@pytest.mark.parametrize("page", _STATUS_PAGES, ids=_page_id)
def test_page_has_status_line(page: Path) -> None:
    assert _status(page.read_text(encoding="utf-8")), (
        f"{_page_id(page)}: add `> **Status:** Current · **Audience:** …` "
        "under the title"
    )
