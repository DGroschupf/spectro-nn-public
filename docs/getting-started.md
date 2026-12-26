# Getting started

> **Status:** Current · **Audience:** anyone running spectro-nn for the first
> time, on a workstation or the cluster.

This page takes you from a fresh checkout to a trained, evaluated model, and
tells you where every output lands. Each step links to the page with the
details.

## 1. Install

The project is managed with [uv](https://docs.astral.sh/uv/) and pinned to
Python 3.12 (`.python-version`; `pyproject.toml` allows `>=3.12,<3.15`).

```bash
uv sync                        # runtime deps + dev tools + the ui/viewer extras
uv run pre-commit install      # ruff lint/format, YAML checks, large-file guard
uv run spectro --help          # the CLI is installed as `spectro`
```

`uv sync` installs the `dev` group, which pulls in the Streamlit (`ui`) and
napari (`viewer`) extras, so the local environment is the full one. On the
cluster, jobs run inside a Singularity image built with `uv export --no-dev`
instead: see [Container](container.md).

## 2. Tell it which machine this is

Two things are detected per machine, and both can be overridden.

| What | How it is detected | Override |
|---|---|---|
| **Dataset paths** (`data=auto`, the default) | The `training_data_root` of `configs/hydra/data/{cluster,nuk,mac}.yaml` that resolves furthest on this filesystem wins (`spectro_nn.config.data_locations`) | Pass `data=cluster`, `data=nuk` or `data=mac`, or override a leaf such as `data.training_data_root=/path` |
| **Catalog workstation** (where the `spectro_db` catalog lives) | `SPECTRO_WORKSTATION`, else a hostname substring guess (`spectro_db.io.paths`) | `export SPECTRO_WORKSTATION=mac` (or `nuk`, `cluster`) |

Set `SPECTRO_WORKSTATION` on every machine you use. Without it, and without a
matching hostname, experiment tracking is skipped with a warning. Training still
runs, but the run never reaches the catalog. Base directories per workstation
come from `~/.spectro/workstations.yaml` (or `SPECTRO_WORKSTATIONS_CONFIG`).
The format and every other variable are in
[Environment variables](reference/environment.md).

## 3. Check the data before spending GPU time

A dataset is a directory of patient NPZ archives per split. The pipeline
addresses arrays by **role** (`input`, `target`, `seg`, `body_mask`,
`lesion_map`, `passthrough`), and `data.volumes` maps each role to an NPZ key.
[Methods §2](methods.md#2-data-on-disk) describes the layout and the role
table.

```bash
spectro check-data exp1        # validate every split against the schema
spectro validate exp1          # compose + validate the config, print it, run nothing
```

`spectro train` runs the same dataset check first and refuses to start on an
error. One trap to know about: the CT clamp window `input_normalization.ct` is
given in the unit the array is *stored* in. `rho_map` is density in g/mL, so its
window is `[0, 2.7]`, not a HU window. See [check-data](cli/check-data.md).

## 4. Train

```bash
spectro train exp1                                   # the canonical UNet preset
spectro train exp1 model=swinunetr losses=dice       # swap config groups
spectro train exp1 training.num_epochs=200           # override one field
spectro train exp1 --dry-run                         # print the resolved config only
```

A bare first argument is preset shorthand: `spectro train exp1` is the same as
`spectro train +experiment=exp1`. Presets live in `configs/hydra/experiment/`,
and the [preset catalog](reference/presets.md) says what each one is for.
Override syntax is in the [Hydra guide](hydra.md); every field, type and
default is in `spectro manual`.

An interrupted run continues with `spectro train --resume <output_dir>` (or
`--resume <preset>`), which reloads the model, optimizer, scheduler, scaler,
epoch and RNG state from `checkpoints/latest.pt` ([train](cli/train.md)).
Ctrl+C stops a run cleanly: it finishes the current epoch and writes
`latest.pt` first; press it twice to abort immediately.

## 5. Evaluate and predict

```bash
spectro infer-eval eval_exp1                                    # metrics on a labelled split
spectro infer --run outputs/exp1 --input data/test/ --output preds/   # prediction only
spectro salience --run outputs/exp1 --input data/test/case01.npz --output sal/
```

What each metric means, and the layout of `metrics.json`, is in
[Evaluation metrics](evaluation_metrics.md).

## 6. Where the outputs are

Everything a run writes goes under `data.output_dir`:

```text
<data.output_dir>/
├── run.log                     text log (also streamed to stdout)
├── normalization_stats.yaml    global percentile scales measured on the train split
└── checkpoints/
    ├── best_model.pt           weights at the best selection metric
    ├── final_model.pt          weights after the last epoch
    ├── latest.pt               full resume bundle, rewritten every epoch and on preemption
    ├── config.json             the resolved, validated ExperimentConfig
    ├── dataset_names.json      which samples went into which split
    ├── data_check.json         the start-of-run dataset check report
    ├── grokking_trace.jsonl    per-epoch diagnostics read by `spectro grok`
    ├── validation_trace.jsonl  per validation pass: raw + smoothed selection value, all val/ metrics
    └── evaluation/<split>/     metrics.json, per_sample_metrics.json, prediction NPZs
```

A hyperparameter search adds `optuna/study.journal` (the shared Optuna
JournalStorage), `search_results.json` and
`trial_traces/trial_NNNNN/checkpoints/` (the traces of each trial, kept after
its weights are deleted). See [Hyperparameter search](optimizer_readme.md).

The run's config, metrics, loss curves and checkpoint paths are also recorded in
the `spectro_db` catalog (`<base_dir>/.spectro/db.sqlite3` on the workstation).
Browse it with `spectro db list-models` or the **Catalog** page of the UI
([Experiment catalog](spectro_db.md)).

## 7. The UI

```bash
spectro ui
```

The Streamlit hub browses the catalog, launches training, inference and cluster
jobs, compares runs and runs the dosimetry workflow. It shells out to the same
CLI. Page map: [Streamlit hub](frontend.md).

## Next

- Run on the cluster: [Cluster operations](slurm.md)
- Understand the pieces: [System tour](overview.md), [Glossary](glossary.md)
- Change the code: [Contributing](contributing.md)
