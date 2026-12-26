# Hyperparameter Optimization Guide

> **Status:** Current · **Audience:** anyone planning or running a
> hyperparameter search. Cluster mechanics: [Cluster operations](slurm.md).

> Updated (2026-09-17): the `optimize-spectro` entrypoint and the
> `configs/exp1_hyperband_*.yaml` files no longer exist. Searches are Hydra
> presets run through `spectro optimize`. The command reference — every field,
> the objective, the SLURM workflow and the finalize step — is
> [cli/optimize.md](cli/optimize.md); this page is the short conceptual
> introduction.

## What a search does

`spectro optimize <preset>` runs an Optuna study over the axes the preset's
`optimization.search_space` declares — learning rate and schedule, weight decay,
loss weights, architecture size, patch and batch size — and trains every trial
with the same `Trainer` as `spectro train`, at reduced fidelity (fewer epochs).

```bash
spectro optimize search_loss_v8c --dry-run   # inspect the composed study
spectro optimize search_loss_v8c             # one worker
sbatch slurm/run_search.sh search_loss_v8c         # N workers as a SLURM array
./slurm/run_pipeline.sh search_loss_v8c exp1_l1_retrain   # search, then full-length retrain
```

Presets: `spectro presets` (the `search_*` entries), described in
[cli/optimize.md](cli/optimize.md#search-presets).

## How pruning works here

A pruner (`optimization.pruner`: `hyperband`, `asha` or `median`) starts many
trials, compares them at checkpoints ("rungs", measured in epochs between
`min_resource` and `max_resource`) and stops the weak ones, so GPU time goes to
the promising candidates.

Each validation pass reports one number to the pruner. With
`optimization.prune_metric: objective` (every current preset) it is the study
objective itself — the weighted recovery + denoise penalty from
`core/metrics/objective.py` — so pruning, `best_model.pt` selection and the
final trial score all rank on the same axis. `evaluation.selection_smoothing_window`
takes the median of the last N passes when single passes are noisier than the
differences between trials.

Trials that cannot run at all are not scored as bad: the memory guard
(`optimization.memory_guard`) and the step-time guard
(`optimization.max_step_seconds`) prune them and record the overshoot as an
Optuna constraint, so the TPE sampler learns to avoid that region without being
fed a fictitious objective value.

## Distributed studies

Workers share one study through a file-based `JournalStorage`
(`storage: journal://${data.output_dir}/optuna/study.journal`), which is safe on
NFS and needs no database server; `load_if_exists: true` lets you add workers or
resume after a wall-time kill. A search is data-parallel across trials — one GPU
per worker — not DDP per trial.

## Defining a search space

```yaml
# configs/hydra/optimization/my_search.yaml
enabled: true
study_name: my-study
storage: journal://${data.output_dir}/optuna/study.journal
n_trials: 200
sampler: tpe
pruner: asha
min_resource: 90
max_resource: 150
reduction_factor: 3
prune_metric: objective
search_space:
  learning_rate:
    min: 0.00003
    max: 0.001
    log: true
  weight_decay:
    min: 0.000001
    max: 0.1
    log: true
  pvc_l1_kidney_weight:
    min: 0.0
    max: 2.0
  model_num_filters:
    min: 32
    max: 128
    step: 32
  model_num_blocks:
    min: 3
    max: 5
```

A float range takes `min`, `max`, `log`, `step`; an int range `min`, `max`,
`step`, `log`; `*_choices` fields take a list. The full key table is in
[cli/optimize.md](cli/optimize.md#optimizationsearch_space).

## Tips

- Keep `max_resource` aligned with the epoch budget the preset trains trials for.
- Validate a new preset with `spectro validate <preset>` and a short
  `optimization.n_trials=2` run before submitting an array.
- Trials are never registered as catalog models; the study summary is
  (`spectro db list-hp-searches`, UI **Catalog → HP searches** and **Analyze →
  Search**). Per-trial curves survive under `<search output_dir>/trial_traces/`.
- `scripts/show_best_params.py`, `scripts/convert_optuna_journal.py --dashboard`
  and `scripts/write_retrain_config.py` inspect a study and turn its best trial
  into a retrain preset.
