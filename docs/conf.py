"""Sphinx configuration for the spectro-nn documentation site.

Build locally (output in docs/_build/html, entry point index.html)::

    uv run --group docs sphinx-build -b html docs docs/_build/html

The Markdown under docs/ is the source of truth and renders on GitHub as-is;
this file only assembles it into a searchable site and adds two generated
sections that cannot drift from the code:

* ``reference/api/`` — the Python API of ``spectro_nn`` and ``spectro_db``,
  rendered by sphinx-autoapi from the source files (parsed, never imported, so
  the build needs no torch).
* ``reference/configuration.md`` — the output of ``spectro manual``, which is
  generated from the Pydantic ``ExperimentConfig`` schema and the Hydra groups.
  Regenerated on every build and gitignored.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
GITHUB_URL = "https://github.com/DGroschupf/spectro-nn-public"

project = "spectro-nn"
author = "Dennis Groschupf"
copyright = f"{datetime.now(tz=UTC).year}, {author}"

extensions = [
    "myst_parser",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = ["_build", "**/__pycache__", "README.md"]

# --- MyST (Markdown) ---------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist", "fieldlist", "tasklist"]
# GitHub-style slugs for `page.md#some-heading` links, down to ###.
myst_heading_anchors = 3
# A ```mermaid fence renders on GitHub natively; this makes Sphinx render the
# same fence as a diagram instead of a code block, so one source serves both.
myst_fence_as_directive = ["mermaid"]

# --- API reference (sphinx-autoapi) ------------------------------------------
autoapi_type = "python"
autoapi_dirs = [str(REPO_ROOT / "src" / pkg) for pkg in ("spectro_nn", "spectro_db")]
autoapi_root = "reference/api"
autoapi_ignore = ["*/__pycache__/*"]
autoapi_add_toctree_entry = False
autoapi_keep_files = False
autoapi_member_order = "groupwise"
autoapi_python_class_content = "both"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
# Docstrings follow the Google convention (ruff `D`, convention = "google").
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
napoleon_attr_annotations = True
# Render a class docstring's "Attributes:" section as fields, not as separate
# attribute entries: autoapi documents every attribute itself, and two entries
# per attribute are "duplicate object description" warnings.
napoleon_use_ivar = True

# --- HTML --------------------------------------------------------------------
html_theme = "furo"
html_title = "spectro-nn"
html_static_path: list[str] = []
html_theme_options = {
    "navigation_with_keys": True,
    # "View source" on every page, pointing at the GitHub repository.
    "source_view_link": (f"{GITHUB_URL}/blob/main/docs/{{filename}}"),
}

mermaid_version = "11.4.1"


def _write_configuration_reference() -> None:
    """Render ``spectro manual`` into ``reference/configuration.md``.

    Runs the CLI in a subprocess so a broken import in ``spectro_nn`` cannot
    take the whole docs build down; a placeholder page is written instead and
    the failure is printed.
    """
    target = DOCS_DIR / "reference" / "configuration.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-m", "spectro_nn.main", "manual", "--output", str(target)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and target.is_file():
        return
    print(f"conf.py: `spectro manual` failed:\n{result.stderr}", file=sys.stderr)
    target.write_text(
        "# Configuration reference\n\n"
        "This page is generated from `spectro manual` at build time, and the "
        "generator failed in this build. Run `uv run spectro manual` locally "
        "for the full field reference.\n"
    )


_write_configuration_reference()


def _repo_url(path: Path, anchor: str | None) -> str:
    """GitHub URL of a repository file or directory, on ``main``."""
    kind = "tree" if path.is_dir() else "blob"
    url = f"{GITHUB_URL}/{kind}/main/{path.relative_to(REPO_ROOT).as_posix()}"
    return f"{url}#{anchor}" if anchor else url


def _link_outside_docs(app: Sphinx, doctree: nodes.document) -> None:
    """Point Markdown links that leave ``docs/`` at the file on GitHub.

    The pages link to code as ``[pvc.py](../src/spectro_nn/core/losses/pvc.py)``
    so they work when browsed on GitHub. Sphinx only knows the files under
    ``docs/``: left alone it would warn on every such link and copy linked
    source files into ``_downloads``. Runs before Sphinx collects downloads.
    """
    docdir = Path(app.env.doc2path(app.env.docname)).parent
    candidates = [
        *doctree.findall(addnodes.pending_xref),
        *doctree.findall(addnodes.download_reference),
    ]
    for node in candidates:
        if node.get("reftype") != "myst":
            continue
        target, _, fragment = str(node["reftarget"]).partition("#")
        anchor = node.get("reftargetid") or fragment or None
        if node.get("refdomain") == "doc":
            # MyST resolved the link to a Markdown file outside the source
            # dir (e.g. ../README.md) and kept its absolute path as docname.
            if not target.startswith("/"):
                continue
            path = Path(f"{target}.md")
        else:
            path = docdir / target
        path = path.resolve()
        if not path.exists() or path.is_relative_to(DOCS_DIR):
            continue
        if not path.is_relative_to(REPO_ROOT):
            continue
        reference = nodes.reference(
            "", "", *node.children, refuri=_repo_url(path, anchor), internal=False
        )
        node.replace_self(reference)


def setup(app: Sphinx) -> None:
    """Register the build hooks defined in this file."""
    # Before Sphinx's download collector (priority 500) sees the nodes.
    app.connect("doctree-read", _link_outside_docs, priority=100)
