# Experiment preset catalog

> **Status:** Current · guarded by `tests/docs/test_presets_catalog.py`, which
> fails when a preset in `configs/hydra/experiment/` (outside `archived/`) or
> `configs/hydra/optimization/` is missing here.

A preset is one YAML file under `configs/hydra/experiment/` that bundles a full
composition: config-group picks plus the values that differ from them. Select
one with `+experiment=<name>`, or with a bare first argument:

```bash
spectro train exp1                     # == spectro train +experiment=exp1
spectro optimize search_loss_v8c
spectro presets                        # list what exists
spectro validate <preset>              # show the resolved config, run nothing
```

Every preset's header comment is its full specification: why it exists, what
it pins and where the pinned values come from. This page is the map. Read the
file before changing or reusing a preset.

## Active presets

### Baselines and evaluation

| Preset | Command | What it is |
|---|---|---|
| `quickstart` | `train` | First run on a fresh install: an 8-filter UNet for 20 epochs on the corpus `spectro synth ~/spectro-nn/training_data --cases 16 --size 48` writes, one process, CPU/MPS-friendly. Proves the install end to end; its numbers mean nothing. |
| `exp1` | `train` | The canonical UNet + body-L1 run. Deliberately thin: `model=unet training=standard losses=l1 cropping=smart data=auto`, output `outputs/exp1`. The default override of every generated `run_job*.sh`. |
| `eval_exp1` | `infer-eval` | Standalone evaluation of the checkpoint `exp1` writes (`outputs/exp1`). |
| `hyper_l1_v4_t96_best_unet_wd` | `train` | The v4 trial-#96 reference UNet with one change: AdamW, `weight_decay=0.01`. The A/B partner that answers "does weight decay help this model at this loss balance?". The reference itself stays untouched in `archived/`. |
| `finetune_real` | `train` | Fine-tune on the real cohort from another run's weights (`training.init_from_checkpoint=…`). Fresh optimizer, schedule and output dir, so it is **not** `--resume`. Pins v4 trial #96 until a newer search result is re-pinned (see the header). |

### Hyperparameter searches (two-stage UNet line)

The UNet line is tuned in two stages ([Methods §11](../methods.md#11-hyperparameter-optimisation)).
Stage 1 searches the architecture with the loss fixed. Stage 2 searches the
loss balance with the architecture fixed. Each restart gets a new letter, a new
study name and a new output directory, so older journals stay intact.

| Preset | Stage | Optimization preset / study | What it searches |
|---|---|---|---|
| `search_arch_v7d` | 1 | `search_arch_v7d` / `spectro-exp1-arch-search-v7d` | UNet architecture on the intermittent all-timepoints cohort, loss fixed to v8b's best trial, no patch 64. 300 epochs per trial. |
| `search_loss_v8c` | 2 | `search_loss_v8c` / `spectro-exp1-loss-search-v8c` | Loss balance plus weight decay, architecture pinned to stage 1's winner (64 filters × 5 blocks, patch 192, batch 4). Trials are scored on the smoothed selection objective. Warm-started from v8/v8b, with commands at the bottom of the optimization preset. |
| `search_wd_v9` | — | `search_wd_v9` / `spectro-exp1-wd-search-v9` | Weight decay only (the first study to vary explicit regularisation), everything else pinned to v4 trial #96. |
| `search_swinfir` | — | `search_swinfir` / `spectro-exp1-swinfir-search` | SwinFIR architecture, the two 3D-PET loss terms (metabolic fidelity, focal frequency) and weight decay, on top of v4 trial #96's loss balance. Recipe from Grigas & Maskeliūnas (2026). The header lists what was taken and what was not. |

### Retrain templates

A retrain template is **not** a standalone recipe. `scripts/write_retrain_config.py`
builds the retrain from the *search* preset, injects the best trial's
parameters, and applies only the template's keys on top. Anything outside
`RETRAIN_TEMPLATE_KEYS` is rejected, so the winner is retrained under the
recipe it was selected with. `slurm/run_finalize.sh <search> <template>` runs
both steps.

| Preset | Pairs with | Changes on top of the search |
|---|---|---|
| `exp1_l1_retrain` | the UNet searches | Full length (1000 epochs), patience, output dir (`<search output_dir>-retrain`), tracking, evaluation extras |
| `exp1_swinfir_retrain` | `search_swinfir` | The same for SwinFIR |

### Single studies and probes

| Preset | Command | Question it answers |
|---|---|---|
| `exp1_swinfir_v8bloss` | `train` | Is SwinFIR competitive with the UNet under the UNet studies' loss, objective and cohort? Everything except the network matches `search_arch_v7d` / `search_loss_v8c`. 150 epochs. |
| `exp1_swinfir_v8c2loss` | `train` | The same SwinFIR recipe under `exp1_v7d2_v8c2_safe`'s loss (`search_loss_v8c` trial #2), 300 epochs on the v2 cohort, scored on the test split at the end. Against the safe UNet the difference is then the network with its own training recipe, not the loss. Replaced the 300-epoch continuation of `exp1_swinfir_v8bloss`. |
| `exp1_v7d2_v8c2_safe` | `train` | First stage-1 × stage-2 combination: `search_arch_v7d` trial #2's network (128 × 4, patch 160) with `search_loss_v8c` trial #2's loss and optimizer. It is the safe end: the lowest body-RC error and false positives, but lesions under-recovered. |
| `exp1_v7d2_v8c6_bold` | `train` | The same network with v8c trial #6's bundle, the best brightness-corrected lesion recovery but an inflated body. Paired with the safe run, it asks whether that inflation is a global scale error (removable by rescaling to the input's counts) or invented hot spots. |
| `exp1_v7d2_paperloss` | `train` | The same network with v7d #2's own optimizer and the 3D-PET paper's loss: body L1 + metabolic fidelity + focal frequency, weighted to the paper's balance in this repo's intensity scale (the header has the measurement). The metabolic term is scale-free per sample, so late timepoints weigh as much as early ones. |
| `exp1_v7d2_l1body` | `train` | The baseline of the v7d #2 comparison set: the same network and optimizer with plain body L1 and nothing else. It is `exp1_v7d2_paperloss` minus the paper's two terms. |
| `exp1_v7d2_l1body_adamw` | `train` | The loss-only counterpart of `exp1_v7d2_v8c2_safe`: safe's network, crop, AdamW optimizer, schedule, objective and selection, with the loss replaced by plain body L1. Against safe the pair differs in the loss alone, where `exp1_v7d2_l1body` also differs in the optimizer. |
| `exp1_v7d2_transport` | `train` | `exp1_v7d2_l1body_adamw` with the body L1 replaced by the multi-scale transport (earth mover's) distance (weight 1, no region weights, no Dice): moved activity is charged by the distance, created or deleted activity in full, every crop weighs the same whatever its activity. Asks whether conservation alone keeps small lesions that plain L1 deletes, without the activity safe creates around them. Scores the test split at the end; the header fixes the success criteria. |
| `exp1_v7d2_v8c2_safe_{24h,48h,72h,168h}` | `train` | Timepoint-specific models for the dosimetry comparison "one model for all timepoints against one per timepoint". Each inherits `exp1_v7d2_v8c2_safe` through its defaults list and changes only the dataset (`<cohort>_24h` …, written by `scripts/split_dataset_by_timepoint.py`), the output directory and the resume-bundle cadence. The `_24h` header covers data, budget and comparison for all four. Submitted by `slurm/submit_timepoint_jobs.sh`. |
| `exp1_v7d2_v8c2_safe_nobeta_noblur`, `exp1_v7d2_v8c2_safe_beta005_noblur` | `train` | Recon-arm variants for "how much of the correction depends on what the reconstruction already did". Both inherit `exp1_v7d2_v8c2_safe` and change only the dataset: plain OSEM without penalty or PSF model (`nobeta_noblur`), and penalised OSEM without a PSF model (`beta005_noblur`), against the main arm's penalised recon with the MELP PSF. Same target, same val/test patients as the v2 cohort. The `nobeta_noblur` header lists the three arms. |
| `exp1_v7d2_v8c2_safe_d2` | `train` | Depth-2 variant of the main UNet: inherits `exp1_v7d2_v8c2_safe` and sets `num_blocks` 2 (128 × 2, 21.7 M parameters against 362 M), nothing else. `search_arch_v7d` ranked its depth-2 networks above the comparison set's 128 × 4, so this asks whether that capacity is needed. Same epoch time, ~68 GB. The header fixes the reading rule: an equivalence test against safe, not a replacement unless it wins lesions and body level with clear confidence intervals. |
| `exp1_v7d2_v8c2_safe_f64d2` | `train` | Third rung of the capacity ladder: inherits `exp1_v7d2_v8c2_safe` and sets 64 filters × 2 blocks (5.4 M parameters), the widest network that keeps safe's batch and patch on an A100-40 (~34 GB by the memory model). Same recipe as `_d2`; the header gives the 48-filter fallback override if it OOMs. |
| `exp1_v7d2_v8c2_safe_f16d2` | `train` | Bottom rung of the capacity ladder: 16 filters × 2 blocks (0.34 M parameters, ~9 GB at safe's batch and patch — laptop-sized), otherwise `exp1_v7d2_v8c2_safe` verbatim. |
| `exp1_v7d2_v8c2_safe_mf` | `train` | Safe's loss plus the paper's metabolic-fidelity term (L_MF) at the paper preset's weight 0.1 — a per-sample, scale-free level anchor that the paper-loss UNet calibrates with. Asks whether it removes safe's 168 h body-level collapse without costing lesion recovery; inherits everything else from `exp1_v7d2_v8c2_safe` and scores the test split at the end. The header gives the weight's derivation and the success criteria. |
| `exp1_v7d2_v8c2_safe_ring` | `train` | Safe plus the peri-lesion ring: the ring-RC loss term (weight 0.02, per sample `|log RC|` of the body tissue within three 6-connected steps outside the lesions, the dosimetry's marrow ring) and the same ring in checkpoint selection (objective weight `ring_rc` 0.05). Asks whether the lesion spill-out that safe leaves around every lesion, worse than the input's at 168 h, can be removed without giving the lesion recovery back. Inherits everything else from `exp1_v7d2_v8c2_safe` and scores the test split at the end; the header fixes the success criteria. |
| `exp1_v7d2_v8c2_safe_ringovershoot` | `train` | Safe plus the ring-overshoot loss term (weight 2.87): the false-hotspot overshoot averaged over the peri-lesion ring alone, so a ring voxel weighs `1/|R|` instead of `1/|O|`. The weight sets a ring voxel equal to a lesion voxel of the lesion L1 term at the median val crop (0.43 × median `|R|/|L|` 6.65). Tests the thesis hypothesis that safe's spill-in into the ring comes from this weighting. One change against safe: objective and checkpoint selection are safe's; scores the test split at the end, the header fixes the success criteria. |
| `exp1_v7d2_v8c2_safe_transport` | `train` | Safe plus the multi-scale transport distance (weight 5.8, equal to all of safe's loss at safe's own val predictions). Safe creates activity around its lesions (lesion + ring 1.41 times the reference) and its absolute-unit loss barely trains 168 h; the transport term charges created activity in full, a short move from the ring into the lesion cheaply, and weighs every crop the same. One change against safe: objective and checkpoint selection are safe's; scores the test split at the end, the header fixes the success criteria. |
| `exp1_v7d2_v8c2_safe_ft` | `train` | The control of the lesion-balance runs: a 40-epoch fine-tune of `exp1_v7d2_v8c2_safe`'s `best_model` (`training.init_from_checkpoint`, learning rate 5e-7, so a one-cycle peak of 5e-6) with safe's loss unchanged. It restarts the rate cycle and anneals a checkpoint picked at epoch 155 of 300; whatever the balance runs do beyond it is the term. |
| `exp1_v7d2_v8c2_safe_ft_balance01`, `exp1_v7d2_v8c2_safe_ft_balance05`, `exp1_v7d2_v8c2_safe_ft_balance25` | `train` | `exp1_v7d2_v8c2_safe_ft` plus the per-lesion count-balance loss (`weight_lesion_balance` 0.1, 0.5, 2.5): per lesion the signed sum of the error over the lesion and its 3-voxel ring, relative to the lesion's reference counts. Activity moved inside that neighbourhood is free, activity created or deleted costs its size. Safe's ring excess is mostly created activity (net +0.45 to +0.52 lesions of counts per lesion); the ring terms charge single voxels and take the lesion edge down with the ring, the transport term does not see a lesion neighbourhood. The headers fix the success criteria; the three weights are a dose-response. |
| `exp1_v7d2_v8c2_safe_balance05` | `train` | `exp1_v7d2_v8c2_safe` plus the per-lesion count-balance loss at weight 0.5, trained from scratch for the full 300 epochs: against safe it differs in the loss alone, without the restarted learning-rate cycle of the fine-tune series. The header fixes the success criteria. |
| `exp1_v7d2_v8c2_safe_lesionshell` | `train` | Safe with the boundary RMSE on the whole kidney and lesion shell (`losses.pvc.boundary_shell: lesion_map`). Safe intersects that shell with the shell of the segmented kidneys and bones, so a lesion inside a bone is scored only where its edge meets the bone surface. Inherits everything else from `exp1_v7d2_v8c2_safe`. |
| `exp1_v7d18_v8c2` | `train` | The thesis-objective optimum of both searches: `search_arch_v7d` trial #18's network (128 × 2, SiLU, patch 192, batch 2) with `search_loss_v8c` trial #2's loss and optimizer. Inherits `exp1_v7d2_v8c2_safe` and changes the network and crop only. `results/search_rescore.py` re-scored every finished trial with recovery as the score and body calibration and overshoot as tolerances; #18 ranked first, v8c #2 second and safe's network third. ~59 GB, ~16–17 h on a B200. |
| `synth_grok_probe` | `train` | Does this architecture show a delayed transition to generalisation (grokking) at all, and does weight decay drive it? Trains on a small, noise-free synthetic corpus from `spectro synth`. Not a deployable model ([Synthetic pretraining](../synthetic_pretraining.md), [Grokking](../grok.md)). |

## Optimization presets

`configs/hydra/optimization/` holds the search definitions the search presets
select: sampler, pruner, search space, objective weights, memory guard, study
name and storage.

| Optimization preset | Used by |
|---|---|
| `disabled` | Every non-search preset (`optimization.enabled: false`) |
| `search_arch_v7d` | `search_arch_v7d` |
| `search_loss_v8c` | `search_loss_v8c`, and `exp1_swinfir_v8bloss` / `exp1_swinfir_v8c2loss` for its objective and selection |
| `search_wd_v9` | `search_wd_v9` |
| `search_swinfir` | `search_swinfir` |

Older definitions are in `configs/hydra/optimization/archived/`.

## Archived presets

`configs/hydra/experiment/archived/` keeps every preset that produced a result
someone may need to reproduce. Select one with its folder:
`+experiment=archived/<name>`. Archived presets are not maintained against
schema changes and may need edits to compose.

| Family | Presets | Notes |
|---|---|---|
| Earlier UNet searches | `search_l1_v4`, `search_l1_v5`, `search_l1_v6`, `search_arch_v7` (study `…-arch-search-v7b`), `search_arch_v7c`, `search_loss_v8`, `search_loss_v8b` | Predecessors of the active two-stage line |
| Other architectures | `search_mamba`, `search_restormer`, `search_swinir`, `search_swinunetr` and their `exp1_*_retrain` templates | v4-era searches, adapted to the GPU-feasible region |
| v4 reference runs | `hyper_l1_best_unet`, `hyper_l1_best_unet_smi_map`, `hyper_l1_v4_best_unet_smi_map`, `hyper_l1_v4_best_unet_smi_map_body_masked` (+ `_small`), `hyper_l1_v4_t96_best_{unet,mamba,restormer,swinir,swinunetr}_smi_map_body_masked` | `hyper_l1_v4_t96_best_unet_smi_map_body_masked` (trial #96 of `spectro-exp1-l1-search-v4`) is the reference most results are measured against |
| Per-timepoint models | `hyper_l1_v4_t96_best_unet_smi_map_body_masked_{t48h,t72h,t168h,all_timepoints}` | One model per timepoint vs. one for all. Submitted by `slurm/submit_timepoint_jobs.sh`. |
| Noise-variant denoisers | `exp1_unet_l1_leg`, `exp1_unet_l1_leg_4fwhm`, `exp1_unet_l1_leg_all_timepoints` | UNet / body-L1 on the β = 0.05 noise-variant dataset |
| Other | `exp1_l1_kidney_lesion` (pure-L1 retrain), `exp1_l1_retrain_from_journal` (generated from a raw journal), `retrain_l1` | |

```{warning}
**Runs trained before the `rho_map` normalisation fix are effectively
single-channel.** The HU clamp window was applied to a density map stored in
g/mL, so the CT input channel was constant. Every archived `hyper_l1_*` preset
carries this caveat in its header. Do not compare such runs with runs trained
after the fix. The window must be given in the stored unit
(`input_normalization.ct`, [check-data](../cli/check-data.md)).
```

## Writing a new preset

1. Start from the closest active preset and copy it under a **new** name. Never
   edit a preset whose runs already exist, because a changed preset silently
   changes what its results mean. The `*_wd` preset shows the pattern: one
   delta, stated in the header.
2. Write the header first: the question the preset answers, what it pins and
   where each pinned value comes from (study, trial number).
3. `spectro validate <name>` must compose. `spectro check-data <name>` must pass
   on the target machine.
4. Add a row to this page. `tests/docs/test_presets_catalog.py` fails until you
   do.
5. When a preset is superseded, move it to `archived/` (and its optimization
   preset to `optimization/archived/`) instead of deleting it.
