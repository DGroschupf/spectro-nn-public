# Hydra Config & CLI Reference

> **Status:** Current · **Audience:** anyone composing or overriding a config.

How the `spectro` CLI composes a config with Hydra, what each config group
selects, and how to override it. Every field is listed by `spectro manual`.

For the quick-start overview see [README.md](../README.md).
For an always-current, auto-generated field listing run `spectro manual`.

---

## How the Config System Works

Experiments are composed from **groups** — modular YAML files in `configs/hydra/` — and validated against a Pydantic schema before any compute begins.

```
configs/hydra/
├── base.yaml            # root defaults list + scalar top-level fields
├── model/               # unet.yaml, swinunetr.yaml, …
├── training/            # standard.yaml
├── losses/              # l1.yaml, dice.yaml, pvc_heavy.yaml, …
├── cropping/            # smart.yaml, aimed.yaml, aimed_lesion.yaml, z_slider.yaml
├── data/                # auto.yaml, cluster.yaml, nuk.yaml, mac.yaml
├── optimization/        # disabled.yaml, search_loss_v8c.yaml, search_wd_v9.yaml, …
└── experiment/          # exp1.yaml, eval_exp1.yaml, search_*.yaml, *_retrain.yaml, …
```

**Defaults** (from `base.yaml`):
```
model=unet  training=standard  losses=baseline  cropping=smart  data=auto  optimization=disabled
```

**Compose flow** (`cli/app.compose_config`, Hydra's `compose()` API rather than `@hydra.main`, so Typer owns the subcommands):
1. Hydra merges the selected group files.
2. `hydra-zen` instantiates the merged dict into Python objects.
3. Pydantic validates the full `ExperimentConfig` — any unknown key or wrong type is a hard error at this point.
4. The command receives the validated config and starts compute.

Because validation happens before compute, a typo in an override fails immediately instead of 30 minutes into a SLURM job.

---

## Override Syntax

All config-driven commands accept Hydra overrides as positional arguments after the subcommand name.

### Group picks — select a config file

```bash
spectro train model=swinunetr
spectro train losses=dice
spectro train cropping=aimed data=nuk
```

### Dotted-key overrides — set individual fields

```bash
spectro train training.num_epochs=200
spectro train training.learning_rate=0.0005
spectro train model.unet.num_filters=128
spectro train evaluation.renormalize_to_input_counts=true
```

Use dotted paths that mirror the Python config hierarchy (see [Config Hierarchy](#config-hierarchy)).

### Experiment presets — load a preset and optionally tweak

Presets live in `configs/hydra/experiment/`. Use `+experiment=` (note the `+` prefix — required because `experiment` is not in the defaults list). Shorthand: a **bare first argument** is rewritten to `+experiment=` automatically (`spectro train exp1` ≡ `spectro train +experiment=exp1`); run `spectro presets` to list what exists.

```bash
spectro train +experiment=exp1                           # load preset as-is
spectro train +experiment=exp1 losses=dice               # swap loss group
spectro train +experiment=exp1 training.num_epochs=100   # tweak a field
spectro train +experiment=exp1 model=swinunetr           # swap model
```

### List and boolean fields

```bash
# List: use comma-separated JSON array notation
spectro train data.volumes.input=[recon_noisy_act_conc,rho_map]

# Booleans: lowercase true/false
spectro train evaluation.compute_ssim=true
spectro train tracking.register_model=false
```

### Appending to lists (Hydra append syntax)

```bash
spectro train +data.volumes.passthrough=smi_map
```

### Null / none values

```bash
spectro train training.early_stopping_patience=null
spectro train evaluation.checkpoint_name=null
```

---

## Config Hierarchy

The full `ExperimentConfig` is a nested Pydantic model. Override any leaf with dotted notation.

```
ExperimentConfig
├── runtime.*
│   └── runtime.fsdp.*
├── data.*
│   ├── data.volumes.*
│   └── data.check.*
├── model.*
│   ├── model.unet.*
│   ├── model.swinunetr.*
│   ├── model.swinir.*
│   ├── model.swinfir.*
│   ├── model.restormer.*
│   └── model.mamba.*
├── input_normalization.*
│   └── input_normalization.ct.*
├── training.*
│   ├── training.lr_scheduler.*
│   └── training.augmentation.*
├── cropping.*
├── losses.*
│   └── losses.pvc.*
├── evaluation.*
│   └── evaluation.fast_validation.*
├── tracking.*
└── optimization.*
    ├── optimization.objective_weights.*
    ├── optimization.prune_reference_loss.*   (a full losses.* block)
    ├── optimization.memory_guard.*
    └── optimization.search_space.*
```

---

## Group Reference

`spectro manual` lists every field with its type, schema default, constraints
and description. This section covers what each group file selects; a group
file may override schema defaults, so check its YAML.

### `model=`

Selects the network architecture.

| Group file | `model.name` | Architecture |
|---|---|---|
| `unet` | `unet` | 3D U-Net with skip connections |
| `swinunetr` | `swinunetr` | Swin Transformer + U-Net decoder |
| `swinir` | `swinir` | Swin Image Restoration Transformer |
| `swinfir` | `swinfir` | SwinIR + spatial-frequency (FFT) blocks |
| `restormer` | `restormer` | Restormer: Efficient Transformer for high-res images |
| `mamba` | `mamba` | State Space Model (Mamba) |

Group files set each architecture's sub-config block (`model=unet` uses 96
filters, `model=restormer` and `model=mamba` 3 blocks, all use
`in_channels: 2`). A top-level shorthand (`model.num_filters`, …) is copied
into every sub-config that declares it and wins over the group file's value:

```bash
spectro train model=swinunetr model.num_filters=96
spectro train model=swinunetr model.swinunetr.num_filters=96   # same, explicit
```

SwinFIR replaces the conv closing each residual Swin group with a
spatial-frequency block (a 3×3×3 residual conv beside a fast-Fourier
convolution), so every stage sees the whole patch; its defaults follow Grigas &
Maskeliūnas (*Neuroinformatics* 24:39, 2026, Table 5). `swinir`, `swinfir`,
`mamba` and `swinunetr` are built with a cubic `img_size` and reject
`cropping.patch_geometry=z_slider` at compose time.

---

### `losses=`

Selects the training objective.

| Group file | Alias | Description |
|---|---|---|
| `baseline` / `l1` | body L1 | L1 loss on body voxels only (proven exp1 recipe) |
| `dice` | Dice | Dice overlap loss |
| `boundary_rmse` | boundary | RMSE on organ boundary voxels |
| `pvc_heavy` | PVC | Body L1 + boundary RMSE + RC term + masked gradient |
| `denoise_only` | denoise | Pure denoising objective, no PVC terms |

Every `losses=` group except `dice` sets `dice_weight: 0`.

On phantom 64³ patches the metabolic-fidelity term is ~15× the body L1 and the
focal-frequency term ~0.02×, so unit weights would swamp one and hide the other —
`search_swinfir` searches them on log ranges.

Example — enable boundary loss on top of l1:
```bash
spectro train +experiment=exp1 losses.pvc.weight_boundary_rmse=0.3
```

---

### `training=`

| Group file | Description |
|---|---|
| `standard` | 1000 epochs, lr 1e-4, `warmup_cosine` (10 warmup epochs), early stopping 300, AMP bfloat16, grad clip 1.0, batch 4, patch 64 |

---

### `cropping=`

Controls how patches are sampled from volumes during training.

| Group file | Strategy | Description |
|---|---|---|
| `smart` | foreground-biased random | 70% of patches inside the body mask, 30% fully random; 64³ |
| `aimed` | organ-targeted (segmentation) | Biases patches toward TotalSegmentator kidney labels and `other_target_labels`; 200³ |
| `aimed_lesion` | organ-targeted (lesion map) | Biases patches toward lesion-map kidneys (1, 2) and lesions (≥ 3); 128³ |
| `z_slider` | smart, `patch_geometry: z_slider` | Full in-plane field of view, crop slides only along z: `patch_size [160, 204, 204]`, `z_slider_inplane: 204`. Fully convolutional models only |

Example — use aimed cropping with a smaller patch:
```bash
spectro train +experiment=exp1 cropping=aimed cropping.patch_size=[128,128,128]
```

---

### `data=`

Selects dataset paths and key mappings.

| Group file | When to use |
|---|---|
| `auto` | Detects machine automatically (recommended) |
| `cluster` | Core cluster (SLURM) paths |
| `nuk` | NUK department workstation |
| `mac` | Local Mac development machine |

`data=auto` checks which machine's `training_data_root` exists on the current host (`config/data_locations.py`) and resolves to `cluster`, `nuk`, or `mac` accordingly. You never need to pass a machine-specific group by hand.

**Volume schema** (`data.volumes.*`, `DatasetSchema`): the pipeline addresses
volumes by *role* (`input`, `target`, `seg`, `body_mask`, `lesion_map` —
`spectro_nn.core.volume_roles.VolumeRole`); this block says which NPZ array /
file stem each role is read from. Override one leaf per experiment
(`data.volumes.target=true_act_conc`); the other roles are kept.

Under `data=auto` the roles map to `input: [recon_act_conc, rho_map]`,
`target: smi_map`, `seg: segmentation`, `body_mask: segmentation_body`,
`lesion_map: lesion_maps`. `data.check` runs the start-of-run dataset check
(first in `Trainer.run`, before any artifact exists); `spectro check-data` runs
it standalone.

The content rules also cross-check the config against the data: when
`input_normalization.ct` is enabled for an input key, a sampled volume whose
values do not fit the configured window raises `norm_window_collapsed` or
`norm_window_clipping` (WARNING — see *Input Normalization Pitfalls* below).

Overriding individual paths (without switching the whole group):
```bash
# Change only the eval folder
spectro infer-eval +experiment=eval_exp1 data.eval_path=/my/new/test/folder/

# Change output directory
spectro train +experiment=exp1 data.output_dir=outputs/my-run

# Single-channel input (SPECT only, no CT)
spectro train +experiment=exp1 \
  data.volumes.input=[recon_noisy_act_conc] \
  model.in_channels=1

# Skip or tighten the start-of-run dataset check
spectro train +experiment=exp1 data.check.mode=off
spectro train +experiment=exp1 data.check.mode=full
```

---

### `optimization=`

Controls Optuna hyperparameter search. Workflow and objective: [cli/optimize.md](cli/optimize.md).

| Group file | Description |
|---|---|
| `disabled` | No search (default) |
| `search_l1_v4`, `search_l1_v5`, `search_l1_v6` | UNet/L1 searches; kept for provenance of the `hyper_l1_v4_*` presets and the v6 seed |
| `search_arch_v7` | UNet stage 1: architecture (filters, blocks, patch) with the loss fixed |
| `search_loss_v8`, `search_loss_v8b`, `search_loss_v8c` | UNet stage 2: loss balance with the architecture fixed; v8c adds weight decay and scores the smoothed selection value |
| `search_wd_v9` | One axis: AdamW weight decay 1e-6..1e-1 (log), architecture and loss pinned to v4 trial #96 |
| `search_swinunetr`, `search_swinir`, `search_restormer`, `search_mamba` | Per-architecture searches |
| `search_swinfir` | SwinFIR: architecture, metabolic-fidelity + focal-frequency loss weights, AdamW weight decay |

The study objective (`optimization.objective_weights`) minimizes a recovery
penalty (per-case `|1 − RC|` for kidneys, pooled lesions,
body and — size-weighted — every individual lesion) plus a denoise penalty
(body NMAE, out-of-body leakage, overshoot outside the organs). One definition
(`spectro_nn.core.metrics.objective`) serves pruning, `best_model.pt` selection
and the final trial score; see `docs/cli/optimize.md` and `docs/methods.md` §11.2.

---

## Evaluation Overrides

`evaluation.*` drives `spectro infer-eval`, the post-training evaluation and
the per-epoch validation; metric definitions are in
[evaluation_metrics.md](evaluation_metrics.md).

```bash
# Count rescaling (body scope, default)
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true

# Count rescaling (whole volume)
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true \
  evaluation.renorm_count_scope=volume

# Evaluate on a specific checkpoint
spectro infer-eval +experiment=eval_exp1 \
  evaluation.checkpoint_dir=outputs/exp1/checkpoints \
  evaluation.checkpoint_name=final_model

# Enable SSIM and use tighter VAA tolerance
spectro infer-eval +experiment=eval_exp1 \
  evaluation.compute_ssim=true \
  evaluation.vaa_tolerance=0.03

# Also score against the SMI reference (rc_smi, rc_smi_body)
spectro infer-eval +experiment=eval_exp1 \
  data.volumes.passthrough=[smi_map]

# Force sliding-window inference with more overlap
spectro infer-eval +experiment=eval_exp1 \
  evaluation.full_volume_inference=false \
  evaluation.inference_overlap=0.5
```

---

## Input Normalization Pitfalls

**Keep `input_normalization.clip_to_unit_range` off.** With `global_percentile`
the target is normalized alongside the inputs; clipping to `[0, 1]` caps the
target at the percentile scale, and lesion/kidney peaks sit up to ~15× above
it. The network then matches the region mean (RC ≈ 1) but flattens the peaks,
which only `rc_map_*_hotcore` / `rc_map_*_voxel` reveal.

**The CT window (`input_normalization.ct.min_val`/`max_val`) is in the unit the
key is stored in.** `rho_map` holds mass density in g/mL (air 0, soft tissue
~1.0, cortical bone ~1.9, implants ~2.7), not Hounsfield units: the old HU
window `[-1000, 2000]` mapped every voxel into `[0.333, 0.334]` and the CT
channel was constant. A genuine HU map needs `min_val=-1000`, `max_val=2000`.
The dataset check reports `norm_window_collapsed` (data spans < 5 % of the
window) and `norm_window_clipping` (clamping moves the volume by > 2 % of the
window on average).

`zero_outside_body` masks after normalization, so the persisted stats match an
unmasked run; NIfTI-mode `infer` needs the body mask mapped explicitly
(`--map segmentation_body=…`).

---

## Creating a New Experiment Preset

Create a file `configs/hydra/experiment/<name>.yaml`, here `myexp.yaml`:

```yaml
# @package _global_
# My custom experiment.
defaults:
  - override /model: swinunetr
  - override /losses: pvc_heavy
  - override /cropping: aimed

data:
  output_dir: outputs/myexp-swinunetr-pvc

model:
  swinunetr:
    num_filters: 96

training:
  num_epochs: 500
  batch_size: 4
  learning_rate: 0.0001
  use_amp: true

evaluation:
  val_after_training: true
  final_test_after_training: false
  compute_ssim: false

tracking:
  run_name: myexp-swinunetr-pvc
```

Then use it:

```bash
spectro train +experiment=myexp
spectro train +experiment=myexp training.num_epochs=100   # one-off tweak
```

The `@package _global_` directive at the top is required — it tells Hydra to merge the preset at the root level rather than under a `experiment.` sub-key.

---

## Creating a New Data Config

Copy `configs/hydra/data/mac.yaml` and edit the paths:

```yaml
# configs/hydra/data/mydata.yaml
train_path: /my/data/train
val_path: /my/data/val
eval_path: /my/data/test
output_dir: outputs/mydata-run
volumes:
  input:
    - recon_noisy_act_conc
    - rho_map
  target: true_act_conc
  seg: segmentation
  body_mask: segmentation_body
  lesion_map: null
  passthrough:
    - smi_map
check:
  mode: schema
```

Verify the new dataset against the schema before the first run:

```bash
spectro check-data data=mydata --mode full
```

Use it:

```bash
spectro train data=mydata +experiment=exp1
spectro infer-eval data=mydata +experiment=eval_exp1
```

---

## Debugging Config Composition

**Print the composed config without running anything:**

```bash
spectro validate +experiment=exp1 training.num_epochs=1      # exit 0 = valid, 2 = invalid
spectro train +experiment=exp1 training.num_epochs=1 --dry-run
spectro manual | grep -A3 num_epochs                          # the schema itself
```

**Errors you may encounter:**

| Error | Cause | Fix |
|---|---|---|
| `Key 'xyz' is not in struct` | Unknown field | Check field name against `spectro manual` |
| `ValidationError` | Type mismatch or constraint violation | Read the Pydantic message — it names the field and expected type |
| `HydraException: No config` | Wrong group name | Check `ls configs/hydra/<group>/` for valid options |
| `typer.Exit(code=2)` | Compose or validation failed | See the logged error above the exit line |

**Config validation happens before compute.** If the command starts (you see log output from the trainer), the config was valid.

---

## Sweeps

> Updated (2026-09-17): Hydra's `--multirun` is not available — the CLI composes
> with Hydra's `compose()` API under Typer, which has no launcher and rejects
> unknown options.

Loop in the shell for a handful of runs, or use a distributed Optuna search
(`spectro optimize`, `run_search.sh` / `run_pipeline.sh`) for anything larger:

```bash
for lr in 0.0001 0.0005 0.001; do
  spectro train +experiment=exp1 training.learning_rate=$lr data.output_dir=outputs/exp1-lr$lr
done
```

---

## Multi-GPU Training (DDP and FSDP)

`runtime.distributed` picks the multi-GPU strategy. All values launch the same
way — no `torchrun`/`srun` needed: one `python` process sees every visible GPU
and spawns one worker per GPU (`orchestration/launcher.run_training_distributed`;
the DDP/FSDP primitives live in `application/distributed.py`). Under
`torchrun`/`srun` with more than one task, each rank initialises from the
environment instead.

| Value | What it does | Use when |
|---|---|---|
| `auto` | DDP across every visible GPU when >1, else single process | Default. Model fits on one GPU |
| `ddp` | Force DistributedDataParallel — full model replica per GPU, data sharded | ~N× throughput; model fits on one GPU |
| `fsdp` | FullyShardedDataParallel — shard params/grads/optimizer state across GPUs | Model too big for one GPU (OOM) |
| `off` | Always single process | Debugging / single GPU |

**DDP vs FSDP.** DDP replicates the full model on each GPU (no VRAM saving, ~N×
throughput). FSDP shards the model so per-GPU weight memory drops ~`1/N` — reach
for it only when the model OOMs on a single GPU. FSDP has more communication, so
for a model that already fits, DDP is faster.

FSDP requires CUDA/NCCL. On CPU/Gloo it falls back to DDP with a warning.

### Where to set these parameters

Three places, lowest-precedence first — a later one overrides an earlier one:

**1. Experiment preset YAML** (`configs/hydra/experiment/*.yaml`) — persistent,
part of the reproducible config:

```yaml
# @package _global_
runtime:
  distributed: fsdp
  fsdp:
    sharding_strategy: full_shard
    mixed_precision: true
    cpu_offload: false
```

**2. CLI / sbatch override** — per-run, wins over the preset. Append after the
`train` subcommand (or pass through a job script's `OVERRIDES`):

```bash
spectro train +experiment=exp1 \
    runtime.distributed=fsdp \
    runtime.fsdp.sharding_strategy=full_shard \
    runtime.fsdp.mixed_precision=true
```

**3. Ready-made SLURM script** — `run_job_a100_2gpu_fsdp.sh` already sets
`runtime.distributed=fsdp`; any override you pass as its first argument still
wins:

```bash
sbatch slurm/run_job_a100_2gpu_fsdp.sh "+experiment=exp1 runtime.fsdp.cpu_offload=true"
```

### Tuning FSDP memory

If it still OOMs, in order of effect (each frees more VRAM, costs more speed):

1. `runtime.fsdp.mixed_precision=true` — bf16 shards + comm.
2. Lower `runtime.fsdp.auto_wrap_min_params` (e.g. `50000`) — smaller gather
   units, lower peak.
3. `runtime.fsdp.cpu_offload=true` — last resort; adds host↔device copies.

---

## Step-by-Step CLI Workflow (Train → Catalog → Sync → Infer)

A full lifecycle across the **mac / cluster / nuk** workstations using the
`spectro_db` catalog. The catalog is the tracking backend and works offline on
every machine (pure SQLite, no torch).

### 0. One-time setup per machine

Tell the catalog which machine it runs on and where each workstation's data
root lives. Set the workstation name (used for provenance + path resolution):

```bash
export SPECTRO_WORKSTATION=cluster   # or: mac | nuk
```

Optionally override the built-in base directories by writing
`~/.spectro/workstations.yaml` (or point `SPECTRO_WORKSTATIONS_CONFIG` at a
file):

```yaml
workstations:
  mac:     /Users/me/data/spectro-nn
  cluster: /scratch/user/spectro-nn
  nuk:     /data/.../patients_F18_PSMA_pet_ct_dataset/spectro-nn
```

Paths in the catalog are stored as `(workstation, relative_path)`, so a row
written on the cluster resolves correctly after syncing to mac or nuk.

### 1. Train (auto-registers the model)

Every run is registered in the catalog automatically, so no flag is needed:

```bash
spectro train +experiment=exp1 tracking.allow_overwrite=false
```

- If the catalog can't initialise (e.g. `SPECTRO_WORKSTATION` unset), tracking
  is skipped with a warning — training is never blocked, and the on-disk
  `output_dir` can be imported into the catalog later.
- The model id defaults to `tracking.run_name`, else the `data.output_dir`
  basename.
- `allow_overwrite=false` (default) means a second run with the same id is
  **refused** — no silent clobbering. Re-run with `tracking.allow_overwrite=true`
  to intentionally replace it.
- Config snapshot, final metrics, the per-epoch loss timeline, the checkpoint
  path, and the training date are all recorded.

Check it landed:

```bash
spectro db status
spectro db list-models
spectro db show-model <id>      # full record + resolved checkpoint path
```

### 2. Give it a friendly alias

```bash
spectro db alias <id> exp1-l1
spectro db tag-model exp1-l1 --add best
```

### 3. Sync the catalog to another machine

The catalog is one SQLite file under `<base>/.spectro/db.sqlite3`. After the
usual `rsync` of the data tree (which carries that file along), merge it:

```bash
# On mac, after: rsync cluster:.../spectro-nn/  ~/.../spectro-nn/
spectro db sync --from cluster --dry-run    # preview
spectro db sync --from cluster              # apply (atomic, last-write-wins)
```

`--from cluster` resolves to that workstation's `.spectro/db.sqlite3`; use
`--remote-db PATH` for an explicit file. Deletes propagate too (they are soft
tombstones), and re-running a sync is idempotent. Because mac and nuk only sync
**through** the cluster, run `spectro db sync` on the cluster after each
direction to converge all three. The UI's **Sync** page does both halves in one
step (*Sync both ways*), running the cluster side through the registry's
`spectro_cmd`.

### 4. Register an input NPZ under an alias

```bash
spectro db register-npz --alias patient1_recon1e8 --path /abs/path/patient1.npz
```

### 5. Infer by alias (and auto-log the inference)

```bash
spectro infer --model exp1-l1 --input patient1_recon1e8 --output preds/
```

- `--model exp1-l1` resolves to the catalog checkpoint (and its run dir, for
  config + normalization stats).
- `--input patient1_recon1e8` resolves the NPZ alias to a path.
- Plain paths still work: `--model /path/best.pt --input /path/file.npz`.
- Each written prediction is logged back to the catalog, linked to the model.

```bash
spectro db list-inferences --model exp1-l1
```

### 6. Import legacy models (one-off)

**From legacy run directories** — scans a tree for old `data.output_dir` folders
(any dir with `checkpoints/best_model.pt`); imports `checkpoints/config.json`
and a sibling `metrics.json` when present:

```bash
spectro db migrate-from-runs --root ./outputs --dry-run
spectro db migrate-from-runs --root ./outputs
```

**A single legacy / hand-built model** — `register-model` prompts for `--id` and
`--checkpoint` if omitted, and explains exactly what to fix when something is
missing (file not found, checkpoint outside the workstation base, bad JSON):

```bash
spectro db register-model \
  --id exp-legacy-1 --alias legacy-l1 \
  --checkpoint /abs/under/base/outputs/exp/checkpoints/best_model.pt \
  --config-file /abs/.../config.json \
  --metrics '{"val_loss": 0.12}'
# missing file? add --skip-verify   |   already exists? add --force
```

Both are idempotent — existing models are never overwritten unless you
pass `--force`.

### Quick reference

| Step | Command |
|---|---|
| Train + register | `spectro train +experiment=…` (auto-registers in the catalog) |
| Inspect | `spectro db status` / `list-models` / `show-model <id>` |
| Add manually | `spectro db register-model --id <id> --checkpoint <path>` |
| Alias / tag | `spectro db alias <id> <alias>` / `tag-model <id> --add best` |
| Sync | `spectro db sync --from <workstation> [--dry-run]` |
| Register input | `spectro db register-npz --alias <a> --path <p>` |
| Infer by alias | `spectro infer --model <alias> --input <alias>` |
| Migrate | `migrate-from-runs --root <dir>` |
