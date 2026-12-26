# Environment variables

> **Status:** Current · guarded by `tests/docs/test_environment_reference.py`,
> which fails when the code reads a variable this page does not list.

Nothing in spectro-nn *requires* an environment variable. Everything has a
default or a detection fallback. On any machine that is not one of the known
sites (cluster / nuk / mac), everything lives under `SPECTRO_HOME` (default
`~/spectro-nn`) with no configuration at all. On the sites, the ones worth
setting are `SPECTRO_WORKSTATION` and, if the built-in base directories do
not match the machine, `SPECTRO_WORKSTATIONS_CONFIG`.

## Set by you

| Variable | Read by | Default when unset | Effect |
|---|---|---|---|
| `SPECTRO_HOME` | `spectro_nn.config.install_paths`, `spectro_db.io.paths` | `~/spectro-nn` | Workspace of a machine that is none of the known sites: `data=local` reads `training_data/` and writes `outputs/` under it, and it is the base dir of the `local` catalog workstation (`.spectro/db.sqlite3`). Setting it also makes `data=auto` resolve to `local` on a site machine. |
| `SPECTRO_CONFIG_DIR` | `spectro_nn.config.install_paths` | `$SPECTRO_HOME/configs` | Your own Hydra groups, laid out like `configs/hydra` (`experiment/*.yaml`, `data/*.yaml`, ...). Appended to the Hydra search path when it exists, so an installed package composes your presets (`spectro train my_preset`) without editing the package; a shipped name cannot be shadowed. The Config builder saves there when not running from a checkout. |
| `SPECTRO_WORKSTATION` | `spectro_db.io.paths.current_workstation` | Hostname substring guess (`macbook`/`mac` → `mac`, `nuk` → `nuk`, `b200`/`core-`/`srvcore`/`gpu` → `cluster`), used only when that site's base dir exists on this machine; else `local` | Names the machine the process runs on: `mac`, `nuk`, `cluster` or `local`. Picks the catalog DB (`<base_dir>/.spectro/db.sqlite3`) and the base directory that catalog paths are stored relative to. An unknown name skips tracking with a warning. The UI shows which signal it used. |
| `SPECTRO_WORKSTATIONS_CONFIG` | `spectro_db.io.paths` (`WorkstationRegistry.load`) | `~/.spectro/workstations.yaml`, else built-in `DEFAULT_WORKSTATIONS` | Path to the workstation registry YAML (format below). |
| `SPECTRO_DB_JOURNAL_MODE` | `spectro_db.io.store` (`journal_mode_for`) | Detected: `delete` when the catalog file sits on a network filesystem (NFS, CIFS, Lustre, … per `/proc/self/mounts`), else `wal` | SQLite journal mode of catalog connections, `wal` or `delete`. Set it only if detection is wrong for a mount: WAL over a network filesystem fails concurrent writers from different hosts with `locking protocol` ([catalog guide](../spectro_db.md#catalog-on-a-shared-filesystem)). |
| `SPECTRO_SHARING_STRATEGY` | `spectro_nn.application.worker_runtime` | `file_system` | `torch.multiprocessing` tensor-sharing strategy installed before DataLoader workers start. An unavailable value is ignored with a warning and the current strategy kept. |
| `SPECTRO_NN_OUTPUTS` | `src/spectro_ui/config.py` (`default_local_outputs`) | The detected machine's `output_dir`, then a legacy `/data` path, then `$SPECTRO_HOME/outputs` | Default local outputs directory of the Streamlit hub. |
| `SPECTRO_NN_FRONTEND_CONFIG` | `src/spectro_ui/config.py` | the `config.yaml` inside the `spectro_ui` package, then `<repo>/config.yaml` in a checkout | Path to the Streamlit hub's settings file. |
| `DB_URL` | `src/spectro_ui/pages/import_.py` | empty | A `sqlite:///path` URL. Pre-fills the source DB path on the Import page's *From spectro DB* tab (importing from a legacy pipeline database). |

### Cluster and transfer scripts (shell)

| Variable | Read by | Default | Effect |
|---|---|---|---|
| `SPECTRO_REPO_DIR` | `slurm/lib.sh` and every `slurm/run_*.sh` | `/scratch/user/spectro-nn` | Repository checkout the job runs from. Must be spelled out, not derived from `${BASH_SOURCE[0]}`, because `sbatch` runs a spooled copy of the script (see [Cluster operations](../slurm.md)). Set it to `$PWD` to exercise a script outside the cluster. |
| `SPECTRO_CONTAINER` | `slurm/lib.sh` | `${SPECTRO_REPO_DIR}/spectro-nn-container.sif` | Singularity image the job body runs in. |
| `STRIP` | `slurm/run_infer_runs.sh` | `1` | Strip each prediction to the `inference` array plus its scalar provenance after `spectro infer` (the input arrays are in the input NPZ already). `0` keeps the full payload, which `spectro eval-preds` needs. |
| `INFER_CONFIG_NAME` | `slurm/run_infer_runs.sh` | empty | Predict with `<run_dir>/checkpoints/<file>` instead of the run's own `config.json`, e.g. a copy with `evaluation.full_volume_inference` off. |
| `WORKERS` | `slurm/run_eval_preds.sh` | `24` | `spectro eval-preds --workers`. Each process takes ~3 GB RAM and 2 threads, so keep `--mem` ≥ 3 GB × and `--cpus-per-task` ≥ 2 × this. |
| `EVAL_SRC` | `slurm/run_eval_preds.sh` | empty | A `src/` directory put first on `PYTHONPATH`, to score with a newer `spectro_nn` than the checkout's while running training jobs keep importing the checkout's own. |
| `SPECTRO_SRC` | the training scripts `slurm/run_job*.sh` | empty | A `src/` directory put first on `PYTHONPATH`, so one training runs newer code than the checkout while the running and queued jobs keep importing the checkout's own. The Hydra configs come from the `configs/` next to that `src/` (`config/install_paths.py`), so point it at a copy that holds both. |
| `SEARCH_MAX_RESTARTS` | `slurm/run_search*.sh` | `10` | How often a search worker's container is relaunched after an unexpected death (e.g. a host-RAM OOM kill, exit 137) before the array task gives up. Graceful shutdowns are never restarted. |
| `SPECTRO_CORE_HOST` | `scripts/pull_from_core.sh` | `core` | ssh host or alias of the cluster login node. |
| `SPECTRO_CORE_BASE` | `scripts/pull_from_core.sh` | `/scratch/user/spectro-nn` | Remote project base to pull from. |
| `SPECTRO_LOCAL_BASE` | `scripts/pull_from_core.sh` | `<repo>/outputs/from_core` | Local destination of the pull. |

## Set for you

These are read, never meant to be set by hand.

| Variable | Set by | Read by | Purpose |
|---|---|---|---|
| `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS` | `srun` | `spectro_nn.application.distributed` | Translated into `RANK` / `LOCAL_RANK` / `WORLD_SIZE` when no torchrun variables are present (`slurm/run_job_ddp.sh`). |
| `SLURM_NODELIST`, `SLURM_JOB_NODELIST` | SLURM | `spectro_nn.application.distributed` | First host becomes `MASTER_ADDR` (via `scontrol show hostnames`). |
| `SLURM_JOB_ID` | SLURM | `spectro_nn.application.distributed`, `slurm/lib.sh` | Derives a per-job rendezvous port; printed in the job banner. |
| `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` | torchrun, or `spectro_nn.orchestration.launcher` for its own spawned workers | `torch.distributed` | Standard rendezvous variables. A torchrun launch always wins over the SLURM translation. |
| `CUDA_VISIBLE_DEVICES` | SLURM (`--gres`) | torch; printed by `slurm/lib.sh` | Which GPUs the job sees. |
| `PYTHONPATH`, `OMP_NUM_THREADS`, `PYTORCH_CUDA_ALLOC_CONF`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` | `spectro_exec` in `slurm/lib.sh`, inside the container | Python, torch | `PYTHONPATH` puts the bind-mounted `src/` first, which is why a code change needs no image rebuild. `SPECTRO_WORKSTATION` is exported as `cluster` in the same place. |
| `SPECTRO_CHILD_PID` | `spectro_exec --background` in `slurm/lib.sh` | `slurm/run_search*.sh` | PID of the containerised worker, so the script can forward SLURM's `SIGUSR1` wall-time warning to it. |

## Workstation registry format

`~/.spectro/workstations.yaml` (or the file `SPECTRO_WORKSTATIONS_CONFIG` names)
maps each workstation to its base directory. An entry is either a plain path, or
a mapping with optional ssh transports. The two forms may be mixed:

```yaml
mac: /Users/me/data/spectro-nn
nuk:
  base_dir: /data/study/spectro-nn
  inference_host: nuk-workstation          # where the UI runs inference for this workstation
  ssh_host: nuk-workstation                # needed to push to nuk from another machine
  spectro_cmd: cd /path/to/repo && uv run spectro
cluster:
  base_dir: /scratch/user/spectro-nn
  ssh_host: cluster-login            # how Sync reaches this workstation's catalog
  spectro_cmd: >-                # how two-way Sync runs `spectro db sync` there
    singularity exec -B /scratch/user/spectro-nn:/scratch/user/spectro-nn
    /scratch/user/spectro-nn/spectro-nn-container.sif
    env PYTHONPATH=/scratch/user/spectro-nn/src python -m spectro_nn.main
```

`spectro_cmd` is a shell prefix that runs the spectro CLI on that workstation
over ssh. The push half of a two-way Sync uses it: this machine's catalog is
snapshotted, uploaded to a scratch dir on the peer, and merged there by
`SPECTRO_WORKSTATION=<peer> <spectro_cmd> db sync --remote-db <snapshot>`. The
peer's live DB file is never overwritten. A workstation without a
`spectro_cmd` can only be pulled from.

Without a file, the built-in defaults in `spectro_db/io/paths.py` apply
(`DEFAULT_WORKSTATIONS`, `DEFAULT_SSH_HOSTS`, `DEFAULT_INFERENCE_HOSTS`,
`DEFAULT_SPECTRO_CMDS`). The
catalog stores every file as a `(workstation, relative path)` pair and resolves
it against this registry at read time. That is why a row written on the
cluster still resolves after it is synced to a laptop
([Experiment catalog](../spectro_db.md)).
