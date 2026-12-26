# `spectro validate` / `spectro presets`

Pre-flight helpers around the Hydra + Pydantic config pipeline. Neither runs
any compute or writes anything to disk.

## `spectro validate`

```
spectro validate [PRESET] [OVERRIDES]...
```

Composes the config exactly like `train` / `optimize` / `infer-eval` would,
validates it against the `ExperimentConfig` schema and prints the fully
resolved YAML. Exit code 0 = would run; 2 = would fail (typo, bad value,
broken interpolation).

```bash
spectro validate exp1 training.num_epochs=1
spectro validate search_swinfir optimization.n_trials=50
```

The UI's **Jobs** page runs this before every cluster submission and stores
the printed YAML in the catalog's `jobs` table as the config snapshot for that
SLURM job id.

`validate` never creates `output_dir/run.log`. Every config-driven command
(`train`, `optimize`, `infer-eval`) also accepts `--dry-run`, which is
`validate` spelled inline:

```bash
spectro train exp1 --dry-run
spectro optimize search_loss_v8c --dry-run
```

## `spectro presets`

Lists every experiment preset in `configs/hydra/experiment/` (subfolders such as
`archived/` by their group-relative name) with its first-comment description, then every config group and its options:

```
Experiment presets (spectro train <name>):
  exp1                             The canonical UNet + body-L1 experiment (was configs/exp1-l1.yaml).
  search_loss_v8c                  UNet loss-balance search v8c — STAGE 2 restart: search loss + weight decay,
  ...

Config groups (group=option):
  cropping         aimed, aimed_lesion, smart, z_slider
  data             auto, cluster, mac, nuk
  losses           baseline, boundary_rmse, ...
  ...
```

## Preset-first sugar

All config-driven commands (`train`, `optimize`, `infer-eval`, `validate`,
`check-data`) rewrite a bare first argument into `+experiment=<arg>`
(`cli/app._normalize_overrides`):

```bash
spectro train exp1             # ≡ spectro train +experiment=exp1
spectro optimize search_loss_v8c  # ≡ spectro optimize +experiment=search_loss_v8c
```

Arguments containing `=` or starting with `+`/`~`/`@` pass through untouched,
so full Hydra syntax keeps working everywhere.
