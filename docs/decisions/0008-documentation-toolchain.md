# 0008 — Keep docs as Markdown in the repo; build the site with Sphinx, MyST and autoapi

> **Status:** Accepted · **Date:** 2026-09-19

## Context

The documentation is about thirty Markdown pages, read mostly on GitHub and
in the editor. There was no index, no search, no rendered API reference, and
nothing stopped pages from going stale against the code. A site generator had
to keep Markdown as the source, render diagrams that also show on GitHub, and
produce an API reference from Google-style docstrings without importing torch.
When the choice was made, MkDocs 2.0 was reported to drop the plugin API that
Material for MkDocs and mkdocstrings rely on (a vendor comparison, not
independently verified). Sphinx's extension API is long-standing.

## Decision

- Pages stay plain Markdown under `docs/`, readable on GitHub without a build.
- The site is Sphinx with MyST (Markdown), the Furo theme,
  `sphinxcontrib-mermaid` (`myst_fence_as_directive`, so a ```` ```mermaid ````
  fence renders on GitHub and in Sphinx alike) and `sphinx-autoapi`, which
  parses sources statically, so the build needs no torch.
- Two sections are generated on every build: the API reference (autoapi) and
  the configuration reference (`spectro manual`).
- Hand-written reference pages that can drift are guarded by tests
  (`tests/docs/`): CLI flags, environment variables, presets, helper scripts,
  relative links and cited file paths.
- The `docs` dependency group is not a default group, so the container
  (`uv export --no-dev`) never ships Sphinx.

## Consequences

- Readers get search, navigation and rendered diagrams. Writers keep editing
  Markdown. The references that can be generated cannot go stale, and the ones
  that cannot be generated fail CI when they do.
- Links that leave `docs/` (to `src/`, `README.md`, …) are rewritten to GitHub
  URLs at build time (`docs/conf.py`), so they work on both surfaces.
- Cost: the site build must stay warning-free in CI, which also means
  docstrings must be valid reStructuredText (Google sections via napoleon).

## Evidence

- `docs/conf.py`, `docs/index.md`, `tests/docs/`, the `docs` group in
  `pyproject.toml`, the `docs` job in `.github/workflows/ci.yml`.
- [Contributing → Documentation](../contributing.md#documentation).
