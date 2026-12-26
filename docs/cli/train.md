# `spectro train`

Train a model end-to-end from a Hydra-composed config.

The config is assembled from group files and validated against the Pydantic
`ExperimentConfig` schema **before any compute starts** — a typo fails at compose
time, not 30 minutes into a SLURM job.

---

## Synopsis

```
spectro train [PRESET] [OVERRIDES]... [--dry-run] [--resume OUTPUT_DIR|PRESET]
```

| Option | Description |
|---|---|
| `--dry-run` | Compose + validate, print the resolved config, run nothing |
| `--resume PATH` | Resume an interrupted run from its `output_dir`, the `checkpoints/latest.pt` inside it, or the preset it was started from — see [Resuming](#resuming-an-interrupted-run) |

A **bare first argument is preset sugar**: `spectro train exp1` is the same as
`spectro train +experiment=exp1`. Everything after follows Hydra override
syntax: group picks (`model=swinunetr`), dotted keys
(`training.num_epochs=200`), or explicit presets (`+experiment=exp1`).

Discover what exists with `spectro presets`; check a composition without
running anything via `spectro train ... --dry-run` (prints the resolved
config) or `spectro validate ...`.

---

## Examples

```bash
# Canonical UNet experiment — preset-first shorthand
spectro train exp1

# Same thing, explicit Hydra syntax
spectro train +experiment=exp1

# Pre-flight: show the resolved config, run nothing
spectro train exp1 --dry-run

# Swap model on top of preset
spectro train exp1 model=swinunetr

# Build from scratch (no preset)
spectro train model=unet training=standard losses=l1 data=auto

# Tweak individual fields on a preset
spectro train +experiment=exp1 \
  training.num_epochs=100 \
  training.batch_size=2 \
  training.learning_rate=0.0005

# Use cluster dataset paths explicitly
spectro train +experiment=exp1 data=cluster

# Override output directory
spectro train +experiment=exp1 data.output_dir=outputs/my-run

# Enable augmentation
spectro train +experiment=exp1 \
  training.augmentation.enabled=true \
  training.augmentation.random_flip=true

# Enable torch.compile and AMP
spectro train +experiment=exp1 \
  training.compile_model=true \
  training.use_amp=true \
  training.amp_dtype=bfloat16

# Single-channel input (SPECT only, no CT density map)
spectro train +experiment=exp1 \
  data.volumes.input=[recon_noisy_act_conc] \
  model.in_channels=1

# Allow overwriting an existing run
spectro train +experiment=exp1 tracking.allow_overwrite=true

# Decoupled weight decay (AdamW)
spectro train +experiment=exp1 training.optimizer_type=adamw training.weight_decay=0.01

# Fine-tune from another run's weights (weights only, fresh optimizer/schedule)
spectro train +experiment=finetune_real \
  training.init_from_checkpoint=outputs/synth-grok-probe/checkpoints/best_model.pt

# Continue an interrupted run, extending its epoch budget
spectro train --resume outputs/exp1-unet-l1 training.num_epochs=1500

# Same, naming the preset instead of its output dir
spectro train --resume exp1_v7d2_v8c2_safe_d2
```

---

## Resuming an Interrupted Run

`--resume <output_dir>` reloads **that run's own** `checkpoints/config.json`
(extra overrides still apply on top), then restores model, optimizer, scheduler,
AMP scaler, epoch counter, best selection value, early-stopping patience and RNG
state from `checkpoints/latest.pt`, and continues at the next epoch in the same
output dir. A bare preset name (`--resume exp1_l1`) that is not an existing
path resolves to the `data.output_dir` that preset composes to on this
machine; a run started with its own `data.output_dir=` override needs that
path instead. The bundle is written every `training.resume_checkpoint_every`
epochs (default 1; 0 = never) and always on a shutdown signal — SLURM's
SIGUSR1, SIGTERM (`scancel`, `kill`) or Ctrl+C. The run finishes the epoch in
flight, writes `latest.pt` and logs `resume with: spectro train --resume
<output_dir>`; a second Ctrl+C aborts at once and loses that epoch. The
bundle records which optimizer and weight decay wrote it, so a config edit
between crash and resume cannot silently swap Adam for AdamW.

`training.init_from_checkpoint` is the opposite: a **new** run (own output dir,
new dataset, fresh optimizer and schedule) that only takes the weights, loaded
before DDP/FSDP wrapping; a missing file is an error and `init_from_strict`
(default true) requires an exact architecture match. See
[../synthetic_pretraining.md](../synthetic_pretraining.md) and
[../grok.md](../grok.md#why-init_from_checkpoint-and-not---resume).

---

## Multi-GPU / Multi-Node (DDP)

The launch mode is chosen by `orchestration/launcher.run_training_distributed`
from `runtime.distributed` and the process environment — the single-GPU path is
unchanged and needs no flags.

| `runtime.distributed` | Behaviour |
|---|---|
| `auto` *(default)* | Under a launcher (`torchrun`/`srun` with >1 task) → init from env. No launcher but >1 local GPU → spawn one worker per GPU. Otherwise single process. |
| `off` | Always single process. |
| `ddp` | Force DDP: spawn one worker per local GPU, or init from the launcher env when already launched. |
| `fsdp` | FullyShardedDataParallel: shard params/grads/optimizer state across GPUs, for models that OOM on one GPU. Needs CUDA/NCCL (falls back to DDP otherwise). Tuning: `runtime.fsdp.*` in [../hydra.md](../hydra.md#multi-gpu-training-ddp-and-fsdp). |

```bash
# Single node, use every visible GPU (no torchrun needed) — spawns one
# worker per GPU:
spectro train +experiment=exp1        # runtime.distributed=auto is the default

# Explicit, e.g. to force it in a script:
spectro train +experiment=exp1 runtime.distributed=ddp

# Under torchrun (single node, 4 GPUs):
torchrun --nproc_per_node=4 -m spectro_nn.main train +experiment=exp1

# On the cluster (single- or multi-node), one rank per GPU via srun:
sbatch slurm/run_job_ddp.sh "+experiment=exp1"
```

Backend is picked automatically: **NCCL** on CUDA, **Gloo** on CPU
(multi-process CPU training). Override with `runtime.ddp_backend=nccl|gloo`. If a
model has parameters that receive no gradient every step, set
`runtime.ddp_find_unused_parameters=true`.

**Batch size is per rank.** With `training.batch_size=4` on 4 GPUs the effective
global batch is 16; scale `learning_rate` accordingly. Rank 0 alone owns tracking,
checkpoints, deep validation, image logging, and post-training evaluation, so
metrics and files are written once, not once per GPU.

**Step-time guard.** Under a search, `optimization.max_step_seconds` bounds the
wall-clock time of one training step; a trial that exceeds it is stopped and
recorded as an Optuna constraint violation (see [optimize.md](optimize.md)).

### SLURM job variants

The train / finalize / retrain submit scripts are **generated**: one row per
script in [`slurm/job_matrix.yaml`](../../slurm/job_matrix.yaml) (GPU type and
count, partition, memory, wall time, DDP vs. FSDP) rendered through the
templates in `slurm/templates/` by `scripts/gen_slurm_scripts.py`. To add a
hardware variant, add a row and re-run the generator; `tests/test_slurm_scripts.py`
fails while a rendered script is stale.

```bash
python scripts/gen_slurm_scripts.py          # re-render
python scripts/gen_slurm_scripts.py --check  # CI: exit 1 when stale
```

All submit scripts live in `slurm/` and are submitted from the repo root
(`sbatch slurm/<name>`). Names follow `run_<job>[_long]_<gpu>_<N>gpu[_fsdp].sh` (single node, spawn — no
`srun` needed): the training code sees the allocated GPUs and spawns one worker
per GPU via `runtime.distributed=auto`; the `_fsdp` variants shard the model
instead (`runtime.distributed=fsdp`).

| Job | GPU | 1 GPU | 2 GPU | 4 GPU |
|---|---|---|---|---|
| Train (jobs-gpu, 8 h) | b200 | `run_job_b200_1gpu.sh` (= `run_job.sh`) | `run_job_b200_2gpu.sh` | — |
| Train (jobs-gpu, 8 h) | a100 | `run_job_a100_1gpu.sh` | `run_job_a100_2gpu.sh`, `run_job_a100_2gpu_fsdp.sh` | `run_job_a100_4gpu_fsdp.sh` |
| Train (jobs-gpu-long, 3 d) | b200 | `run_job_long_b200_1gpu.sh` | `run_job_long_b200_2gpu.sh` | — |
| Train (jobs-gpu-long, 3 d) | a100 | `run_job_long_a100_1gpu.sh` | `run_job_long_a100_2gpu.sh` | `run_job_long_a100_4gpu.sh`, `run_job_long_a100_4gpu_fsdp.sh` |
| Retrain (jobs-gpu-long) | b200 | `run_retrain_b200_1gpu.sh` (`run_retrain.sh`: 64 G, 1 d) | `run_retrain_b200_2gpu.sh` (FSDP) | — |
| Finalize (jobs-gpu-long) | a100 | `run_finalize_a100_1gpu.sh` (`run_finalize.sh`: 64 G, 2 d) | `run_finalize_a100_2gpu.sh` (FSDP) | `run_finalize_a100_4gpu.sh` (FSDP) |
| Finalize (jobs-gpu-long) | b200 | `run_finalize_b200_1gpu.sh` | `run_finalize_b200_2gpu.sh` (FSDP) | — |

`run_job.sh`, `run_finalize.sh` and `run_retrain.sh` are the documented default
entry points (`run_pipeline.sh` submits `run_finalize.sh` after the search array)
and are rows of the same matrix. For **multi-node** DDP use
[`run_job_ddp.sh`](../../slurm/run_job_ddp.sh) (`srun`, one rank per GPU) — see its NCCL
interface notes; it, `run_job_b200_probe_memory.sh`, `run_resume_*.sh`,
`run_search*.sh`, `run_eval.sh` and `run_infer.sh` are hand-written.

### Hyperparameter search on many GPUs

`spectro optimize` is **not** DDP — a single trial stays on one GPU. Search scales
by running **more independent Optuna workers** (data-parallel across trials,
sharing the JournalStorage), which is faster than DDP-per-trial for a search.
This is the SLURM array in `run_search.sh`: each array task is one 1-GPU worker.
The worker-count variants widen the array (`--array`), one b200 GPU per worker:

| Workers/GPUs | Script |
|---|---|
| 1 | `run_search_b200_1gpu.sh` (`--array=0-0%1`) |
| 2 | `run_search_b200_2gpu.sh` (`--array=0-1%2`) |
| 4 | `run_search_b200_4gpu.sh` (`--array=0-3%4`) |

---

## Output Layout

After training, `data.output_dir` contains:

```text
outputs/<run>/
├── run.log                         # text log (also streamed to stdout)
├── normalization_stats.yaml        # dataset percentile scales used for (de)normalization
└── checkpoints/
    ├── config.json                 # full serialized ExperimentConfig
    ├── best_model.pt               # weights at the best selection value (see below)
    ├── final_model.pt              # weights at the last epoch
    ├── latest.pt                   # resume bundle (model + optimizer + scheduler + scaler + RNG)
    ├── data_check.json             # start-of-run dataset check report
    ├── dataset_names.json          # patients per split (split-overlap check)
    ├── grokking_trace.jsonl        # one line per epoch: loss, weight norm, gap, lr, weight decay
    ├── validation_trace.jsonl      # one line per fresh validation pass: selection value + every val/ metric
    └── evaluation/
        ├── val/                    # metrics.json, per_sample_metrics.json
        └── test/                   # + prediction NPZs, when final_test_after_training
```

`best_model.pt` + `config.json` + `normalization_stats.yaml` are what
`spectro infer` and `spectro infer-eval` need.

**Model selection.** `best_model.pt`, early stopping and (in a search) the pruner
read the first available of: `val/objective` (when `optimization.prune_metric`
asks for the objective), `val/ref/loss_total` (`optimization.prune_reference_loss`),
`val/loss_total` — all from the full-volume validation pass, never the tier-1
patch loss and never the training loss. With
`evaluation.selection_smoothing_window > 1` the median of the last N fresh
validations is used.

---

## Config Groups

| Group | Flag | Options |
|---|---|---|
| model | `model=` | `unet`, `swinir`, `swinfir`, `restormer`, `mamba`, `swinunetr` |
| training | `training=` | `standard` |
| losses | `losses=` | `baseline`/`l1`, `dice`, `boundary_rmse`, `pvc_heavy`, `denoise_only` |
| cropping | `cropping=` | `smart` *(default)*, `aimed`, `aimed_lesion`, `z_slider` |
| data | `data=` | `auto` *(default)*, `cluster`, `nuk`, `mac` |
| optimization | `optimization=` | `disabled` *(default)*; the `search_*` groups are for `spectro optimize` |
| experiment | `+experiment=` | `exp1`, `hyper_l1_v4_t96_best_unet_wd`, `finetune_real`, `synth_grok_probe`, `exp1_*_retrain`, … (`spectro presets`) |

---

## Key Config Fields

`spectro manual` lists every field with its type, schema default, constraints
and description; [../hydra.md](../hydra.md) covers what each group file
selects. `training=standard` composes to 1000 epochs, lr 1e-4, `warmup_cosine`
with 10 warm-up epochs, early stopping after 300 validations, AMP bfloat16,
gradient clip 1.0, batch 4.

---

## Early Stopping

Set `training.early_stopping_patience` to stop training when the selection
metric (see [Model selection](#output-layout)) has not improved for that many
**validation passes** — with `validate_every_n_epochs=5`, a patience of 50 is 250
epochs:

```bash
spectro train +experiment=exp1 training.early_stopping_patience=50
```

The best weights are always saved to `best_model.pt` regardless of early stopping. `training=standard` sets a patience of 300.

---

## Preventing Accidental Overwrites

By default, training refuses to start if `data.output_dir` already contains
checkpoints from a previous run. This prevents accidentally overwriting results.
To opt in:

```bash
spectro train +experiment=exp1 tracking.allow_overwrite=true
```

---

## Tracking

Training registers the run in the `spectro_db` SQLite catalog
(`adapters/sqlite_tracking_adapter.py`) at the end of the run:

- Config snapshot, final metrics, checkpoint paths, training date
- Per-epoch train/val loss curves (global and per phase), `train/weight_norm`,
  `train_val_gap/loss_total`, `val/selection_metric`
- Full-volume validation metrics (`val/...`, including `val/objective/<term>`)
  and tier-1 patch losses (`val/patch/...`)

Per-epoch metrics are held in memory and flushed at `end_run`, so a run that is
still training has no catalog rows yet — read `checkpoints/grokking_trace.jsonl`
and `validation_trace.jsonl` instead (`spectro grok`, UI **Grokking** page).
`evaluation.log_image_every_n_epochs` triggers `log_image`, which is a no-op on
the SQLite adapter (the catalog stores metadata only), so no slice images are
currently kept. If the catalog cannot initialise (`SPECTRO_WORKSTATION`
unresolvable) tracking is skipped with a warning and training continues.

---

## See Also

- [docs/cli/infer-eval.md](infer-eval.md) — evaluate a trained checkpoint
- [docs/cli/infer.md](infer.md) — predict without ground truth
- [docs/cli/optimize.md](optimize.md) — hyperparameter search
- [docs/cli/grok.md](grok.md) — read a run's regime from its trace
- [docs/cli/check-data.md](check-data.md) — the start-of-run dataset check
- [docs/hydra.md](../hydra.md) — full Hydra override reference
