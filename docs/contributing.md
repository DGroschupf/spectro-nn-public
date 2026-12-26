# Contributing

> **Status:** Current · **Audience:** anyone changing code, configs or docs in
> this repository.

## Set up

```bash
uv sync                      # runtime + dev tools (+ ui/viewer extras)
uv run pre-commit install    # ruff lint/format, YAML checks, large-file guard on every commit
uv sync --group docs         # only if you build the documentation site
```

Commit messages follow the Conventional Commits prefixes already used in the
history: `feat:`, `fix:`, `refactor:`, `chore:`, `docs:`, `test:`. The subject
says *what*, and the body says *why* when that is not obvious.

## What CI checks

`.github/workflows/ci.yml` runs these on every push. Run them before you push:

| Check | Command | Fails when |
|---|---|---|
| Lint | `uv run ruff check .` | Any selected rule fires, including docstrings (`D`, Google convention) and complexity (`C90`, max 15) |
| Format | `uv run ruff format --check .` | A file is not ruff-formatted |
| Cognitive complexity | `uv run complexipy .` | A function exceeds 15 |
| Tests + coverage | `uv run pytest --cov` | A test fails, or coverage of `spectro_nn` + `spectro_db` + `frontend` drops under 60 % |
| Docs site | `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` | Any Sphinx warning: a broken cross-reference, invalid docstring markup, a page missing from the navigation |

Local-only, not gating yet: `uv run pyright` (basic mode over `src/`; it has
pre-existing errors) and `uv run skylos .` (dead code).

## Where code goes

The package is layered hexagonally, and `tests/test_layering.py` fails on an
import that crosses a layer the wrong way. Before adding a module, read the
*Placement checklist* in [Architecture](architecture.md), and
[ADR 0001](decisions/0001-hexagonal-architecture.md) for why the rule exists.
In short: math in `core`, contracts in `ports`, I/O in `adapters`/`io`, use
cases in `application`, wiring only in `cli`/`orchestration`.

## Tests

`tests/` mirrors `src/spectro_nn/` layer by layer (`tests/core`,
`tests/application`, …, plus `tests/spectro_db` and `tests/frontend`). Put a
new test in the folder of the code it tests.

```bash
uv run pytest                          # full suite, including the slow end-to-end trainings (~25 s)
uv run pytest -m "not slow"            # fast inner loop
uv run pytest tests/docs               # documentation guards only
uv run pytest tests/core/metrics/test_objective.py::test_name
```

## Docstrings

Docstrings follow the **Google convention**. `ruff` enforces it (`D`, with
`[tool.ruff.lint.pydocstyle] convention = "google"`), and the site renders it
through napoleon into the [API reference](reference/api.md). The rules:

- **The summary line is one imperative sentence** saying what the object does:
  "Compute the recovery coefficient inside `mask`.", not "This function
  computes…".
- **State the contract, not the history.** Say what goes in, what comes out,
  shapes, units and what is raised. Derivations, measurements, study names,
  audit trails and dates belong in the docs (usually [Methods](methods.md),
  [Evaluation metrics](evaluation_metrics.md) or a
  [decision record](decisions/index.md)). Link there from the docstring.
- **Use `Args:` / `Returns:` / `Raises:` only when they add something** the
  signature does not already say, such as units, shapes, valid ranges or
  meaning. A fully typed three-argument helper needs a summary line, not a
  section per argument.
- **Tensor shapes are written out:** `(B, C, D, H, W)`.
- **Inline code uses double backticks** (``` ``x`` ```). Single `|pipes|`, `*` and
  trailing `_` are reStructuredText markup and break the site build.
- **Comments (`#`) explain why**, in at most a few lines. If it takes a
  paragraph, it belongs in the docs.

```python
def compute_recovery_coefficient(
    prediction: Tensor, target: Tensor, organ_mask: Tensor
) -> Tensor:
    """Return the recovery coefficient ``mean(prediction[organ]) / mean(target[organ])``.

    1.0 is perfect recovery; see docs/evaluation_metrics.md (RC).

    Args:
        prediction: Predicted volume, shape ``(B, C, D, H, W)``.
        organ_mask: Region where ``organ_mask > 0``, same shape as ``prediction``.

    Returns:
        Scalar tensor; NaN when the region is empty or the target sum there is < 1e-8.
    """
```

**Exemptions** (in `pyproject.toml`, each with its reason): tests (the test
name is the documentation); the `Protocol` stubs in `core/networks/model_spec.py`
and `core/losses/loss_spec.py`, which mirror config fields documented in
`config/experiment.py`; and exploratory notebooks. Everything else, `src/`,
`src/spectro_ui/` and `scripts/` included, follows the convention.

## Documentation

### Where a page goes

| You are writing… | Put it in | Status line |
|---|---|---|
| How to do a task | `docs/<topic>.md` (guide) | `Current` |
| A command's options | `docs/cli/<command>.md`. Every flag must appear (guarded). | `Current` |
| Why something is built the way it is | `docs/decisions/<NNNN>-<title>.md` ([template](decisions/index.md#template)) | `Accepted` / `Superseded by …` |
| The scientific method, for the thesis | [`docs/methods.md`](methods.md) | `Current` |
| A plan for a larger change | `docs/plans/<YYYY-MM>-<topic>.md` | `Plan`, then `Historical` once done |
| A post-mortem | `docs/<topic>.md` under *History* in `docs/index.md` | `Historical` |
| A config field's meaning | The field's attribute docstring in `config/experiment.py`. `spectro manual` and the site render it. | — |

Every page starts with a status line (`> **Status:** Current · **Audience:** …`).
When a code change alters what a page says, update the page in the same commit.
If the change is significant, add one line under the heading of the affected
section, for example
`> Updated (2026-09-19): validation now scores the smoothed objective.`

A new page must also be listed in a `toctree` (normally in `docs/index.md`), or
the site build fails.

### Guards

`tests/docs/` fails the suite when a hand-written reference falls behind the
code:

| Test | Fails when | Fix |
|---|---|---|
| `test_cli_reference.py` | A `spectro` command has no `docs/cli/<command>.md`, or a flag is missing from it | Document the flag or command |
| `test_environment_reference.py` | Code reads an environment variable that [Environment variables](reference/environment.md) does not list | Add a row |
| `test_presets_catalog.py` | An experiment or optimization preset is missing from the [preset catalog](reference/presets.md) | Add a row, or archive the preset |
| `test_scripts_reference.py` | A file in `scripts/` is missing from [Helper scripts](reference/scripts.md), or a `slurm/*.sh` script from [Cluster operations](slurm.md) | Add a row |
| `test_links.py` | A relative link in a current page points at a missing file or heading, or a backticked repo path does not exist | Fix the link, or mark the page `Historical` |

### Generated pages

The [API reference](reference/api.md) (sphinx-autoapi, from docstrings) and the
configuration reference (`spectro manual`, from `ExperimentConfig`) are
generated on every build and are not committed. Improve them by improving the
docstrings and field docstrings.

### Diagrams

Use ```` ```mermaid ```` fences. GitHub renders them natively, and the site
renders the same fence through `sphinxcontrib-mermaid`. Diagram the real
mechanism (the actual classes and files), not a generic box chart.

### Links to code

Link to code with relative paths (`[pvc.py](../src/spectro_nn/core/losses/pvc.py)`).
They work on GitHub, and the site rewrites links that leave `docs/` into GitHub
URLs. Prefer module and class names over line numbers, which rot.

### Build the site

```bash
uv run --group docs sphinx-build -b html docs docs/_build/html
open docs/_build/html/index.html
```

## Changing configs, SLURM scripts or the catalog

- **A config field:** edit `config/experiment.py`, the single source of truth,
  and give the field an attribute docstring. `spectro manual`, the Hydra
  schema and the site all pick it up. Rationale that needs more than a line
  goes into [Config schema decisions](decisions/config-schema.md).
- **A preset:** follow [Writing a new preset](reference/presets.md#writing-a-new-preset).
- **A hardware variant of a SLURM script:** edit `slurm/job_matrix.yaml` or a
  template and re-render ([Cluster operations](slurm.md#which-script)).
- **The catalog schema:** see [Changing the schema](spectro_db.md#changing-the-schema).
