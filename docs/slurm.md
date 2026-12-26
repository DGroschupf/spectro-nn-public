# Cluster operations (SLURM)

> **Status:** Current · **Audience:** anyone submitting jobs on the core cluster
> (account `my-account`). Partition limits marked *observed* were read off
> the scheduler and can change. Check them with the commands given.

Every cluster job is a `slurm/run_*.sh` script submitted with `sbatch` from the
repository checkout on the cluster. Each script is only a `#SBATCH` header plus
one call into the shared body in `slurm/lib.sh`, which runs
`python -m spectro_nn.main <command>` inside the Singularity image.

```mermaid
flowchart LR
    subgraph login["login node"]
        A["sbatch slurm/run_job.sh '+experiment=exp1'"]
    end
    subgraph node["GPU node"]
        B["spooled copy of run_job.sh<br/>#SBATCH header"] --> C["source slurm/lib.sh<br/>spectro_banner · spectro_exec · spectro_finish"]
        C --> D["singularity exec --nv<br/>spectro-nn-container.sif<br/>repo bind-mounted, PYTHONPATH=src"]
        D --> E["python -m spectro_nn.main train …"]
    end
    A --> B
    E --> F[("outputs/&lt;run&gt;/<br/>logs/spectro_&lt;jobid&gt;.log")]
    E --> G[("cluster catalog<br/>SPECTRO_WORKSTATION=cluster")]
```

## Before you submit

- **The cluster runs its own checkout.** Commit and pull there before submitting
  a config change. The UI's Jobs page shows the cluster's git revision.
- **Code changes need no image rebuild.** The repo is bind-mounted and `src/` is
  first on `PYTHONPATH`. Rebuild the image only when dependencies change
  ([Container](container.md)).
- **Validate locally first.** `spectro validate <preset>` composes and
  validates the config without compute. A typo fails there, not after the
  queue wait.
- **Paths are repo-relative.** Submit from the repo root (`sbatch
  slurm/run_job.sh …`). Logs go to `logs/`.

## Partitions and limits

| Partition | Wall time | GPUs (observed 2026-09) | Use for |
|---|---|---|---|
| `jobs-gpu` | 8 h | B200 (180 GB) and A100 (40 GB) | Normal training, eval, inference, short searches, memory probes |
| `jobs-gpu-long` | 7 days | B200, capped by a **group** QOS (4 B200 shared by all users) | Full-length retrains, 7-day search arrays |

Observed QOS behaviour. Check the current values with
`sacctmgr show qos jobs-gpu-qos` and `sacctmgr show qos jobs-gpu-long-qos`:

- `jobs-gpu`: 6 concurrent B200 per user. A wider array just queues its extra
  tasks with reason `QOSMaxGRESPerUser` until others finish.
- `jobs-gpu-long`: jobs pend with `QOSGrpGRES` while other users hold the four
  B200s. The workaround is a chain of 8 h `jobs-gpu` jobs, see
  [Long training without the long partition](#long-training-without-the-long-partition).

## Which script

Two families live in `slurm/`.

**Generated** (train, finalize, retrain). They differ only in hardware, so they
are rendered from one table, `slurm/job_matrix.yaml`, through
`slurm/templates/<kind>.sh.tmpl` by `scripts/gen_slurm_scripts.py`. Never edit
them by hand. Change the matrix or a template, then:

```bash
python scripts/gen_slurm_scripts.py          # re-render stale scripts
python scripts/gen_slurm_scripts.py --check  # exit 1 when any is stale (run by tests/test_slurm_scripts.py)
```

| Kind | Scripts | Argument | Partition / time |
|---|---|---|---|
| train | `run_job.sh` (= `run_job_b200_1gpu.sh`, the default entry point), `run_job_{b200,a100}_{1,2}gpu.sh`, `run_job_a100_{2,4}gpu_fsdp.sh` | Hydra override string, default `+experiment=exp1` | `jobs-gpu`, 8 h |
| train (long) | `run_job_long_{b200,a100}_{1,2}gpu.sh`, `run_job_long_a100_4gpu.sh`, `run_job_long_a100_4gpu_fsdp.sh` | same | `jobs-gpu-long`, 3 days |
| finalize | `run_finalize.sh`, `run_finalize_a100_{1,2,4}gpu.sh`, `run_finalize_b200_{1,2}gpu.sh` | `<search preset> <retrain template>` | `jobs-gpu-long`, 2–7 days |
| retrain | `run_retrain.sh`, `run_retrain_b200_{1,2}gpu.sh` | a filled-in retrain preset | `jobs-gpu-long`, 1–7 days |

Multi-GPU train scripts start one Python process that spawns one worker per
visible GPU (`torch.multiprocessing.spawn`, `spectro_nn.orchestration.launcher`).
There is no torchrun or srun. `runtime.distributed=auto` keeps a full replica per
GPU (DDP). The `_fsdp` variants shard parameters, gradients and optimizer state
(`runtime.fsdp.sharding_strategy=full_shard`) for models too large for one GPU.

**Hand-written** (distinct purpose, not a hardware variant):

| Script | What it does | Usage |
|---|---|---|
| `run_search.sh`, `run_search_b200_{1,2,4}gpu.sh`, `run_search_b200_2gpu_short.sh` | Distributed Optuna search: every array task is one worker (1 GPU each), all sharing one JournalStorage study. `_Ngpu` = N array workers. `_short` runs on `jobs-gpu` for 8 h. | `sbatch slurm/run_search.sh <search preset>` (default `search_loss_v8c`) |
| `run_pipeline.sh` | Run **on the login node, not via sbatch**. Submits the search array, then `run_finalize.sh` with `--dependency=afterany` on it. | `./slurm/run_pipeline.sh <search preset> <retrain template>` |
| `run_resume_b200_1gpu.sh` | `spectro train --resume <output_dir>` from `checkpoints/latest.pt` | `sbatch slurm/run_resume_b200_1gpu.sh <output_dir> ["overrides"]` |
| `run_job_ddp.sh` | Multi-node DDP through `srun` (one task = one rank = one GPU). SLURM variables are translated into the torch rendezvous env. | `sbatch --gres=gpu:a100:3 --ntasks-per-node=3 slurm/run_job_ddp.sh "+experiment=exp1"` |
| `run_eval.sh` | Standalone `spectro infer-eval` (test metrics + prediction export) | `sbatch slurm/run_eval.sh eval_exp1 [<checkpoint_dir> <checkpoint_name>]` |
| `run_infer.sh` | `spectro infer` for a catalog model; used by the UI's remote-inference round-trip | `sbatch slurm/run_infer.sh <model_ref> <input_path> <output_dir> [extra args]` |
| `run_infer_runs.sh` | `spectro infer --run` for several run dirs on one input folder, each in its own config's mode (full volume, no count renormalisation): the volumes behind a run's metrics, case by case. Strips each prediction to `inference` by default (`STRIP`); `INFER_CONFIG_NAME` swaps in another config from `checkpoints/`. | `sbatch slurm/run_infer_runs.sh <input_dir> <output_base> <run_dir> [<run_dir> ...]` |
| `run_eval_preds.sh` | `spectro eval-preds` on a CPU node (`jobs-cpu`) over a run's saved predictions (`checkpoints/evaluation/<split>/<split>/*.npz`, where the UI's Evaluate page writes them), with the preset's target/input keys and objective parameters. Writes `metrics.json` + `per_sample_metrics.json` one level up, as the evaluator does. `WORKERS`, `EVAL_SRC`. | `sbatch slurm/run_eval_preds.sh <preset> <run_dir> [<split>]` |
| `probe_infer_vram.sh` | `scripts/probe_infer_vram.py` on a B200: peak VRAM (allocated and reserved) of `spectro infer` on one volume, in the run's own mode and in each alternative config given | `sbatch slurm/probe_infer_vram.sh <run_dir> <case.npz> [<alt config> ...]` |
| `run_synth.sh` | `spectro synth` on a CPU node (`jobs-cpu`): writes a synthetic corpus to the cluster's `training_data` root. `--mem` must grow with `--cases` (~14 MB per 96³ case, default 192G ≈ 12k cases) | `sbatch slurm/run_synth.sh "--name <name> --cases N [synth options]"` |
| `run_thesis_volumes.sh` | Reduces saved test predictions to one small pickle per case (ROI activities, COV, radial profiles). Needs the thesis analysis script `results/thesis_volumes.py`, which is not part of this repository. | `sbatch slurm/run_thesis_volumes.sh [<manifest>] [<cache_root>]` |
| `run_job_b200_probe_memory.sh` | `scripts/probe_local_memory.py` on a B200: measures the real VRAM frontier before a search space relies on it. No data needed. | `sbatch slurm/run_job_b200_probe_memory.sh ["probe args"] [csv path]` |
| `submit_timepoint_jobs.sh` | Submits the four timepoint-specific trainings of one recipe (`<prefix>_24h`, `_48h`, `_72h`, `_168h`) to `run_job_b200_1gpu.sh`; a 300-epoch timepoint run fits one 8 h job | `./slurm/submit_timepoint_jobs.sh [exp1_v7d2_v8c2_safe]` |

## Workflows

### Single training run

```bash
sbatch slurm/run_job.sh "+experiment=exp1"
sbatch slurm/run_job_b200_2gpu.sh "+experiment=exp1 model=swinunetr"   # 2-GPU DDP
squeue --me
tail -f logs/spectro_<jobid>.log
```

### Long training without the long partition

Chain 8 h jobs. Each resumes from the previous one's `latest.pt`:

```bash
FIRST=$(sbatch --parsable slurm/run_job_b200_1gpu.sh "+experiment=<preset>")
sbatch --dependency=afterany:${FIRST} slurm/run_resume_b200_1gpu.sh outputs/<run>
```

This works because `latest.pt` is rewritten after every epoch. The generated
train scripts do **not** request a warning signal, so the first job is killed
at its wall time and loses only the epoch in progress.
`run_resume_b200_1gpu.sh` does request one (`--signal=B:USR1@180`). The trainer
catches it 180 s before the limit, saves `latest.pt` at the next epoch boundary
and exits cleanly. Chain further resume jobs the same way until the run
finishes.

### Hyperparameter search → retrain

```bash
./slurm/run_pipeline.sh search_loss_v8c exp1_l1_retrain
```

1. `run_search.sh` starts the array. Workers pull trials from the shared
   `optuna/study.journal`, and the ASHA pruner compares them across workers.
2. When the whole array has ended (`afterany`, so one failed worker does not
   block it), `run_finalize.sh` runs `scripts/write_retrain_config.py`. That
   script writes `configs/hydra/experiment/<template>_generated.yaml` from the
   best trial, built *on the search preset* so every value the search pinned
   survives. Finalize then trains that preset to full length.

Set the array width to your GPU cap: `#SBATCH --array=0-(N-1)%N`. A worker killed
by a host-RAM OOM (exit 137, uncatchable) is relaunched up to
`SEARCH_MAX_RESTARTS` times (default 10). It simply resumes pulling trials from
the shared study. On `SIGUSR1` a worker finishes its current trial as PRUNED
rather than leaving it orphaned as RUNNING. Details, search spaces and the
objective: [Hyperparameter search](optimizer_readme.md),
[optimize](cli/optimize.md), [Methods §11](methods.md#11-hyperparameter-optimisation).

Inspect a running or finished study:

```bash
python scripts/show_best_params.py search_loss_v8c        # best trial, importances, retrain YAML
./scripts/pull_from_core.sh --optuna <exp>                 # journal → SQLite → optuna-dashboard
```

### Evaluation and inference

```bash
sbatch slurm/run_eval.sh eval_exp1
sbatch slurm/run_infer.sh exp1-l1 inference_in/patient1 outputs/inference_out/patient1
# re-score predictions that already exist (no GPU): the full metric set + objective terms
sbatch slurm/run_eval_preds.sh exp1_v7d2_v8c2_safe outputs/hydra-run/exp1-v7d2-v8c2-safe
```

Jobs register models, searches and inferences in the **cluster** catalog.
Afterwards, run `spectro db sync` or the UI's **Sync** page to pull the records to
your machine ([Experiment catalog](spectro_db.md)).

## Getting results back

`scripts/pull_from_core.sh` rsyncs over ssh, so it is incremental and safe to
run while a job is still training:

```bash
./scripts/pull_from_core.sh --checkpoints [exp]   # best_model.pt + final_model.pt
./scripts/pull_from_core.sh --eval [exp]          # evaluation NPZ folder
./scripts/pull_from_core.sh --metrics-json [exp]  # metrics.json files only
./scripts/pull_from_core.sh --optuna <exp>        # journal → SQLite → dashboard
./scripts/pull_from_core.sh --configs             # generated retrain YAMLs
./scripts/pull_from_core.sh --all [exp]
```

Host and paths come from `SPECTRO_CORE_HOST`, `SPECTRO_CORE_BASE` and
`SPECTRO_LOCAL_BASE` ([Environment variables](reference/environment.md)).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Pending with `QOSGrpGRES` on `jobs-gpu-long` | The shared B200 group cap is taken | Chain `jobs-gpu` jobs with resume (above) |
| Pending with `QOSMaxGRESPerUser` | Your per-user GPU cap is reached | Nothing to fix: the task starts when another finishes |
| `slurm/lib.sh: No such file or directory`, then `spectro_exec: command not found`, exit 127 | `sbatch` runs a spooled copy of the script, so the repo cannot be derived from `${BASH_SOURCE[0]}` | Keep the explicit `SPECTRO_REPO_DIR` line, and set the variable when the checkout lives elsewhere |
| `CUDA error 802: system not yet initialized`, while `nvidia-smi` lists the GPU | nvidia-fabricmanager (or IMEX) not converged on that node. `nvidia-smi -q` → *Fabric* → *State* is not `Completed`. A job already running on the node proves nothing. | Admin ticket for the node, not a config problem. Resubmit, excluding the node (`--exclude=<node>`). |
| Search worker exits 137 | Host-RAM cgroup OOM (SIGKILL) | Restarted automatically up to `SEARCH_MAX_RESTARTS`. Lower `training.cache_rate` or raise `--mem` (`scripts/estimate_cache_ram.py` measures the need). |
| Most search trials are pruned right after sampling | `optimization.memory_guard` predicts that the sampled architecture/patch/batch corner exceeds `budget_gb` | Probe the GPU's real frontier (`run_job_b200_probe_memory.sh`), then refit the guard coefficients or narrow the search space |
| Search trials hit CUDA OOM although the guard is on | The guard's coefficients come from another GPU type | Re-probe on the GPU the search runs on. The coefficients are GPU-specific. |
| The job ran old code | The cluster checkout is behind | `git pull` on the cluster, then resubmit |
