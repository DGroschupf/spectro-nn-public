# `spectro optimize`

Run a distributed Optuna hyperparameter search.

Workers share a file-based `JournalStorage` (NFS-safe), so multiple SLURM array
tasks form one study without a database server. The search runs at reduced fidelity
(fewer epochs) under a Hyperband or ASHA pruner (median is also available). A
separate finalize step reads the best trial and retrains at full length.

Layers: `cli/app.py::optimize` (installs the SLURM signal handlers) →
`application/optimizer.py` (study orchestration, search-space sampling, trial
scoring) → `adapters/optuna_adapter.py` (study/storage/pruner construction);
trials train through the same `application/trainer.Trainer` as `spectro train`.

---

## Synopsis

```
spectro optimize [PRESET] [OVERRIDES]...
```

A bare first argument is preset sugar: `spectro optimize search_loss_v8c` ≡
`spectro optimize +experiment=search_loss_v8c`. `--dry-run` prints the resolved
config and exits.

`optimization.enabled` must be `true` in the composed config — the command exits
with code 2 otherwise.

At search end every worker writes `search_results.json` to the base output dir
**and upserts the summary into the spectro_db catalog** (hyperparameter_searches
table), so results show up in the UI's Catalog → HP searches tab and in
`spectro db list-hp-searches`. Old searches can be back-filled from their run
dir on the UI's Import page (or `spectro db migrate-from-runs`).

Individual **trials are never registered as catalog models** — the catalog lists
finished models, and a trial's checkpoint is deleted as soon as the trial ends.
Trials stay recorded in the Optuna journal, in `search_results.json`, and in the
search summary's `trials_metadata`. Their per-epoch curves are kept on disk,
because a trial's metrics never reach the catalog:

```
<search output_dir>/trial_traces/trial_NNNNN/checkpoints/
  validation_trace.jsonl   one line per validation pass: selection key, raw and
                           smoothed value, every val/objective/<term>
  grokking_trace.jsonl     one line per epoch: train loss, weight norm,
                           train/val gap, learning rate, weight decay
```

The validation trace is what re-scores a study under changed objective weights
without retraining; `spectro grok <search output_dir>/trial_traces/trial_NNNNN`
reads the grokking trace like any run dir. A few hundred KB per trial. Searches run before this behaviour left
`<search>-trial_00042` rows behind; clear them with:

```bash
spectro db purge-trial-models --dry-run   # list what would go
spectro db purge-trial-models             # soft-delete (tombstones sync)
```

---

## Typical Workflow

```bash
# 1. Check GPU QOS limits (sets the search array width)
sacctmgr -P show qos jobs-gpu-qos format=Name,MaxTRESPU

# 2. Edit slurm/run_search.sh: set #SBATCH --array=0-(N-1)%N

# 3. Launch search + finalize pipeline from the login node
./slurm/run_pipeline.sh search_loss_v8c exp1_l1_retrain

# Or launch stages individually:
sbatch slurm/run_search.sh search_loss_v8c
sbatch slurm/run_finalize.sh search_loss_v8c exp1_l1_retrain

# 4. Inspect results
python scripts/show_best_params.py search_loss_v8c
```

---

## Search Presets

| Search preset | Model | Searches | Retrain template |
|---|---|---|---|
| `search_arch_v7d` | U-Net | Stage 1 re-run: filters, blocks, activation, LR, patch and batch size; loss fixed to v8b trial #0 | `exp1_l1_retrain` |
| `search_loss_v8c` | U-Net | Stage 2: loss balance, LR, weight decay (architecture fixed) | `exp1_l1_retrain` |
| `search_wd_v9` | U-Net | AdamW weight decay 1e-6..1e-1 + LR, everything else pinned to v4 trial #96 | `exp1_l1_retrain` |
| `search_swinfir` | SwinFIR | LR, weight decay, metabolic-fidelity + focal-frequency weights, filters/RSTBs/layers/heads | `exp1_swinfir_retrain` |

The active searches train on
`pvc_recon_beta_0_05_20iterstd_nn_4e8_lesion_smi_maps_all_timepoints_intermitten`.

Finished studies stay composable under `archived/` (both the `experiment/` and
the `optimization/` group), e.g. `spectro optimize archived/search_swinunetr`:

| Archived search preset | Model | Searches | Retrain template |
|---|---|---|---|
| `archived/search_arch_v7` | U-Net | Stage 1: filters, blocks, activation, LR, patch and batch size (loss fixed; memory guard, 30 s step guard) | `exp1_l1_retrain` |
| `archived/search_loss_v8`, `archived/search_loss_v8b` | U-Net | Stage 2: loss balance, LR (architecture fixed) | `exp1_l1_retrain` |
| `archived/search_l1_v6` (and `_v4`, `_v5`) | U-Net | Earlier UNet/L1 studies | `exp1_l1_retrain` |
| `archived/search_swinunetr` | SwinUNETR | LR, schedule, batch, PVC/Dice/boundary weights, filters/blocks/heads/window | `archived/exp1_swinunetr_retrain` |
| `archived/search_swinir` | SwinIR | Same axes as SwinUNETR | `archived/exp1_swinir_retrain` |
| `archived/search_restormer` | Restormer | LR, schedule, batch, loss weights, filters/blocks/heads/expansion | `archived/exp1_restormer_retrain` |
| `archived/search_mamba` | Mamba | Restormer's axes plus `state_dim` | `archived/exp1_mamba_retrain` |

A restarted study (new name/journal, changed pruner, widened bounds) can be
seeded from an earlier journal with `scripts/warm_start_study.py`: it copies
COMPLETE trials and PRUNED trials past `--rung-step` (as ASHA rung-0 entries
unless `--no-rungs`) and rebases their distributions onto the new bounds.

---

## Running a Search Manually

```bash
# UNet loss search (preset-first shorthand)
spectro optimize search_loss_v8c

# SwinFIR search, override trial count
spectro optimize search_swinfir optimization.n_trials=50

# Override timeout (seconds)
spectro optimize search_loss_v8c optimization.timeout_seconds=86400

# Override objective weights
spectro optimize search_loss_v8c \
  optimization.objective_weights.kidney_rc=2.0 \
  optimization.objective_weights.body_nmae=0.5
```

---

## Objective Function

Minimizes:

```
recovery = Σ_R∈{kidney,lesion} [ R_rc × |1 − RC_R| + R_rc_hotcore × |1 − RC_R^hot| + R_rc_voxel × |1 − RC_R^vox| ]
         + body_rc × |1 − RC_body| + body_rc_voxel × |1 − RC_body^vox|
         + lesion_each_rc × size-weighted mean over EVERY lesion of |1 − RC_lesion|
denoise  = body_nmae × NMAE_body + background × leakage + false_positive × overshoot_outside_organs
objective = recovery + denoise
```

Every `|1 − RC|` is taken per validation case before averaging; the per-lesion
term pools every lesion label of every case, each weighted by
`max(V, lesion_min_volume_ml) ** -lesion_size_weight_exponent` (default 1/3,
i.e. proportional to the expected partial-volume deficit). Weights are set in
`optimization.objective_weights.*`; the full definition with all terms,
including the ones weighted 0 in the current presets, is `docs/methods.md` §11.2 and
`spectro_nn.core.metrics.objective`.

The goal is pushing every lesion's and both kidneys' RC toward 1.0 — small
lesions counting more — while keeping in-body error, out-of-body leakage and
invented uptake outside the organs low. The same function scores every
validation pass, so pruning and `best_model.pt` selection rank on exactly this
number (`optimization.prune_metric: objective`).

A finished trial's value is the **smoothed** selection value
(`evaluation.selection_smoothing_window`, the median of the last N passes) at
the epoch `best_model.pt` was written — the number the pruner ranked the trial
on — not a single raw post-training pass of that checkpoint. The raw pass is
kept on the trial as the user attribute `final_eval_objective`. (Before
`search_loss_v8c` the raw pass was the value, which let one lucky validation
decide the ranking; see `docs/methods.md` §9.4.)

The `*_rc_voxel` terms and `lesion_rc_hotcore` are computed and reported but
weighted 0 since `search_loss_v8c`: on this cohort the per-voxel ratio is
dominated by spill-in into the kidney's coldest voxels (cohort mean ~1.9 at a
region RC of ~1.0) and the lesion hot core equals the pooled lesion RC because
each case's lesions share one target activity; see `docs/methods.md` §11.2.

---

## Optimization Config Fields

### `optimization.*`

| Field | Default | Description |
|---|---|---|
| `enabled` | false | Must be `true`; `spectro optimize` checks this |
| `study_name` | spectro-default-study | Optuna study identifier |
| `n_trials` | 20 | Max trials per worker process |
| `timeout_seconds` | null | Per-worker wall-time limit in seconds |
| `sampler` | tpe | `tpe` (Bayesian TPE) or `random` |
| `pruner` | none | `none`, `asha`, `hyperband`, `median` |
| `storage` | null | `journal:///path/to/study.journal` for distributed runs |
| `load_if_exists` | true | Resume an existing study instead of starting fresh |
| `min_resource` | 1 | ASHA/Hyperband: minimum epochs before pruning |
| `max_resource` | null | ASHA/Hyperband: maximum epochs (full search fidelity ceiling) |
| `reduction_factor` | 3 | ASHA/Hyperband: promotion factor between rungs |
| `min_early_stopping_rate` | 0 | ASHA early-stopping rate |
| `prune_metric` | reference_loss | `objective` (current presets; `recovery` / `recovery_full_volume` are aliases) or `reference_loss` (`val/ref/loss_total`) |
| `prune_reference_loss` | null | Fixed `losses.*` block behind `val/ref/loss_total` |
| `multi_objective` | false | Recovery and denoise as two objectives (NSGA-II, no pruning) |
| `max_step_seconds` | 0.0 | Step wall-clock ceiling (0 = off). A trial over it is pruned and recorded as an Optuna **constraint** violation, not scored |
| `step_time_warmup_steps` | 1 | Steps per phase excused from that ceiling |
| `memory_guard.*` | disabled | Prune trials whose closed-form peak VRAM (`core/memory_model.py`) exceeds `budget_gb` before any GPU work; also a constraint |

### `optimization.objective_weights.*`

| Field | Default | Description |
|---|---|---|
| `kidney_rc`, `lesion_rc` | 1.0 | Region-mean RC deviation, kidneys / pooled lesions |
| `kidney_rc_hotcore`, `lesion_rc_hotcore` | 0.0 | Hot-core (top 1 %) RC deviation (presets: kidney 0.5, lesion 0 since v8c) |
| `kidney_rc_voxel`, `lesion_rc_voxel` | 0.0 | Voxelwise RC deviation (0 in the presets since v8c) |
| `body_rc`, `body_rc_voxel` | 0.0 | Body RC deviations (presets: 0.5 / 0 since v8c) |
| `lesion_each_rc` | 0.0 | Size-weighted per-lesion RC deviation, every lesion of every case |
| `lesion_size_weight_exponent` | 1/3 | Per-lesion weight `max(V, floor) ** -exponent` (not a weight) |
| `lesion_min_volume_ml` | 1.0 | Volume floor of that weight (not a weight) |
| `lesion_min_voxels` | 8 | Smallest lesion label scored (not a weight) |
| `kidney_crc`, `lesion_crc` | 0.0 | Contrast-recovery deviation (restates RC; 0 in the presets) |
| `kidney_cnr_match`, `lesion_cnr_match` | 0.0 | Distance from the target's CNR |
| `body_nmae` | 1.0 | Body NMAE |
| `global_nmae` | 0.0 | Whole-volume NMAE |
| `background` | 0.0 | Out-of-body leakage |
| `false_positive` | 0.0 | Overshoot in body voxels that are neither kidney nor lesion |
| `degenerate_case_penalty` | 1.0 | Charged per case whose prediction produced no number for a term |

### `optimization.search_space.*`

All fields are optional. When null, the parameter is fixed at the composed
config's value and not tuned. Every name the optimizer can suggest has a mapping
in `scripts/write_retrain_config.py` (a test enforces it).

| Field | Type | Applied to |
|---|---|---|
| `learning_rate` | float range | `training.learning_rate` |
| `weight_decay` | float range | `training.weight_decay` |
| `optimizer_type_choices` | list | `training.optimizer_type` |
| `gradient_clip_norm` | float range | `training.gradient_clip_norm` |
| `batch_size_choices` | list | `training.batch_size` |
| `lr_scheduler_type_choices` | list | `training.lr_scheduler.scheduler_type` |
| `warmup_fraction` | float range | `warmup_epochs = round(fraction × num_epochs)` (only for `warmup_cosine`) |
| `lr_scheduler_pct_start` | float range | `training.lr_scheduler.pct_start` (`one_cycle`) |
| `pvc_weight`, `dice_weight` | float range | `losses.pvc_weight`, `losses.dice_weight` |
| `rc_loss_weight` | float range | `losses.pvc.weight_rc` |
| `pvc_l1_body_weight`, `pvc_l1_other_weight`, `pvc_l1_kidney_weight`, `pvc_l1_lesion_weight` | float range | `losses.pvc.weight_l1_*` |
| `pvc_l2_body_weight`, `pvc_l2_other_weight`, `pvc_l2_kidney_weight`, `pvc_l2_lesion_weight` | float range | `losses.pvc.weight_l2_*` |
| `pvc_boundary_rmse_weight`, `pvc_gradient_weight`, `pvc_gaussblurred_gradient_weight`, `pvc_activity_conservation_weight`, `pvc_masked_gradient_weight`, `pvc_false_hotspot_weight` | float range | the matching `losses.pvc.weight_*` |
| `pvc_metabolic_fidelity_weight`, `pvc_focal_frequency_weight` | float range | `losses.pvc.weight_metabolic_fidelity`, `weight_focal_frequency` |
| `model_num_filters`, `model_num_blocks`, `model_num_layers`, `model_num_heads`, `model_window_size`, `model_state_dim`, `model_expansion_factor` | int range | the active model sub-config |
| `model_num_filters_wide` + `model_num_filters_wide_max_blocks` | int range + int | Wider filter range allowed only when the sampled `model_num_blocks` ≤ the cap (needs `model_num_blocks` searched) |
| `model_use_batchnorm_choices`, `model_activation_choices` | list | `use_batchnorm`, `activation` (UNet) |
| `patch_size_choices` | list | Explicit patch edges |
| `search_patch_size` + `min_patch_size` / `max_patch_size` | bool + int (64 / 384) | Auto patch search over every multiple of `2 ** depth` in range |
| `cropping_strategy_choices` | list | `cropping.strategy` |

Float range fields have sub-fields:

| Sub-field | Description |
|---|---|
| `min` | Lower bound |
| `max` | Upper bound |
| `log` | Sample log-uniformly (true/false) |
| `step` | Optional step size |

Integer range fields have: `min`, `max`, `step`, `log`.

---

## Distributed Search (SLURM)

Each SLURM array task runs one worker. All workers share the same Optuna study
via `JournalStorage` (a plain text file, NFS-safe, no SQLite locking issues).

```yaml
# configs/hydra/optimization/search_loss_v8c.yaml (excerpt)
study_name: spectro-exp1-loss-search-v8c
storage: journal://${data.output_dir}/optuna/study.journal
load_if_exists: true
n_trials: 1000
timeout_seconds: 597600
pruner: asha
min_resource: 180
max_resource: 300
reduction_factor: 3
prune_metric: objective
```

Workers find and share the file through the storage path. `load_if_exists: true`
means you can re-run the array to add more workers or resume after a wall-time kill.

---

## SLURM Signal Handling

`spectro optimize` installs `SIGUSR1` and `SIGTERM` handlers
(`slurm_signals.install_shutdown_handlers`). Jobs submitted with
`#SBATCH --signal=B:USR1@180` get `SIGUSR1` before the wall-time kill, giving the
worker time to finish the in-flight trial in a recorded state rather than
orphaning it.

---

## Finalize Step

`run_finalize.sh <search-exp> <retrain-template>` does:
1. Calls `scripts/write_retrain_config.py` to read the best trial from the journal
   and write `configs/hydra/experiment/<template>_generated.yaml`
2. Calls `spectro train +experiment=<template>_generated` for a full-length retrain

The generated file is built on the **search** experiment preset: every value
the search pinned (model, fixed loss weights, patch and batch size, LR schedule
shape and peak, validation cadence, selection smoothing, objective and
`prune_metric`) is copied, the best trial's parameters are injected, and the
template only adds what a full-length retrain changes — `training.num_epochs`,
`early_stopping_patience`, `num_workers`, `data.output_dir` (default:
`<search output_dir>-retrain`), `tracking.*` and evaluation extras. A template
that sets anything else is rejected, so a retrain cannot silently run a
different recipe than the one its trial was selected under.

The generated file is a self-contained preset — inspect and version-control it.

```bash
# Inspect before committing
cat configs/hydra/experiment/exp1_l1_retrain_generated.yaml

# Retrain manually with the generated preset
spectro train +experiment=exp1_l1_retrain_generated
```

---

## Optuna Dashboard

```bash
# Convert NFS-safe journal to SQLite and open the dashboard
python scripts/convert_optuna_journal.py \
  outputs/exp1-search-l1-v6/optuna/study.journal \
  --dashboard
```

---

## See Also

- [docs/cli/train.md](train.md) — full-length training
- [docs/hydra.md](../hydra.md) — override syntax reference
