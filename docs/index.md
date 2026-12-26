# spectro-nn documentation

> **Status:** Current · **Audience:** everyone. Start here.

spectro-nn trains 3D convolutional and transformer networks that turn a noisy,
partial-volume-blurred quantitative SPECT reconstruction into a corrected
activity map, and evaluates, searches, serves and catalogs those networks. One
CLI (`spectro`) drives everything, from a laptop or a SLURM array. Every run is
composed from Hydra config groups and validated against one Pydantic schema
before any compute starts.

```mermaid
flowchart LR
    NPZ[("Patient NPZ archives<br/>SPECT recon · CT density ·<br/>segmentation · target map")]
    CFG["Hydra config groups<br/>configs/hydra/"]
    CLI["spectro CLI<br/>train · optimize · infer-eval · infer ·<br/>salience · dosimetry · check-data"]
    SLURM["SLURM scripts<br/>slurm/run_*.sh"]
    UI["Streamlit hub<br/>spectro ui"]
    OUT[("Run directory<br/>checkpoints · metrics.json ·<br/>predictions · run.log")]
    DB[("spectro_db catalog<br/>SQLite, synced across<br/>mac · nuk · cluster")]

    CFG --> CLI
    NPZ --> CLI
    SLURM --> CLI
    UI -- shells out --> CLI
    CLI --> OUT
    CLI -- tracking adapter --> DB
    UI -- reads --> DB
```

## Where to start

| You want to… | Read |
|---|---|
| Install, point it at data, and run a first training | [Getting started](getting-started.md) |
| Understand the moving parts in ten minutes | [System tour](overview.md), then [Glossary](glossary.md) |
| Look up a command or a flag | [CLI reference](cli/index.md) |
| Look up a config field | `spectro manual` (on the site: *Configuration reference*), [Hydra guide](hydra.md) |
| Pick or write an experiment preset | [Preset catalog](reference/presets.md) |
| Run on the cluster (training, search, retrain, eval) | [Cluster operations](slurm.md), [Hyperparameter search](optimizer_readme.md), [Container](container.md) |
| Read what a metric means | [Evaluation metrics](evaluation_metrics.md) |
| Reproduce or cite the method (thesis) | [Methods](methods.md) |
| Browse runs, sync machines, use the UI | [Experiment catalog](spectro_db.md), [Streamlit hub](frontend.md) |
| Change the code | [Architecture](architecture.md), [Contributing](contributing.md), [Decision records](decisions/index.md) |
| Find what an env var or a helper script does | [Environment variables](reference/environment.md), [Helper scripts](reference/scripts.md) |

## Documentation map

| Kind | Pages | Promise |
|---|---|---|
| **Tutorial / how-to** | getting-started, slurm, optimizer_readme, synthetic_pretraining, grok, container, frontend, spectro_db | Task-oriented; commands copy-paste as written |
| **Explanation** | overview, architecture, methods, evaluation_metrics, glossary, decisions/ | Why the system is shaped the way it is |
| **Reference** | cli/, hydra, reference/ | Complete and exact; guarded by tests or generated from code |
| **History** | inference-preprocessing-bug, plans/ | Records of a point in time; not maintained against the code |

Each page opens with a status line. **Current** pages are maintained with the
code; **Generated** pages come from the code at build time; **Historical** and
**Plan** pages are kept for the record and may name files that have since moved.

Three sections are kept honest by the test suite (`tests/docs/`), so a code
change that makes them wrong fails CI: every CLI flag appears on its command's
page, every environment variable the code reads is in the environment
reference, and every active experiment preset and helper script is catalogued.
Relative links and file paths in current pages are checked too. The API
reference and the configuration reference are generated, so they cannot go
stale.

## Building this site

```bash
uv run --group docs sphinx-build -b html docs docs/_build/html
open docs/_build/html/index.html
```

Every page is plain Markdown and renders on GitHub as-is. The site adds
search, navigation, the rendered diagrams, the generated API reference (from
docstrings) and the configuration reference (from `spectro manual`).

## Site map

```{toctree}
:caption: Start here
:maxdepth: 1

getting-started
overview
glossary
```

```{toctree}
:caption: How-to guides
:maxdepth: 1

slurm
optimizer_readme
synthetic_pretraining
grok
container
frontend
spectro_db
contributing
```

```{toctree}
:caption: Explanation
:maxdepth: 1

architecture
methods
evaluation_metrics
decisions/index
```

```{toctree}
:caption: Reference
:maxdepth: 1

cli/index
hydra
reference/configuration
reference/presets
reference/environment
reference/scripts
reference/api
```

```{toctree}
:caption: History
:maxdepth: 1

inference-preprocessing-bug
plans/2026-08-volume-roles
plans/shared-vram
```

<!-- Every CLI page, so the sidebar can reach them; cli/index.md is the human-facing list. -->

```{toctree}
:hidden:

cli/check-data
cli/db
cli/dosimetry
cli/eval-preds
cli/grok
cli/infer
cli/infer-eval
cli/manual
cli/optimize
cli/presets
cli/salience
cli/synth
cli/train
cli/ui
cli/validate
cli/view
```
