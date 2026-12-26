# Helper scripts

> **Status:** Current · guarded by `tests/docs/test_scripts_reference.py`,
> which fails when a file in `scripts/` is not listed here. SLURM submit
> scripts are documented in [Cluster operations](../slurm.md).

`scripts/` holds tools that sit next to the pipeline: study inspection,
retrain-config generation, memory and timing probes, dataset statistics and
dosimetry housekeeping. None of them is imported by `src/`. Each script's module
docstring (or `--help`) is its full manual. This page says which one to reach
for.

Run the Python scripts with `uv run python scripts/<name>.py …` locally, or
`python scripts/<name>.py …` inside the container. Scripts that compose a
config take the same preset and override syntax as the CLI.

## Hyperparameter search

| Script | Use it to… | Example |
|---|---|---|
| `show_best_params.py` | Print a study's best trial, parameter importances, and a YAML snippet mapped onto retrain config keys | `python scripts/show_best_params.py search_loss_v8c` |
| `write_retrain_config.py` | Build a retrain preset from a finished search: the search preset plus the best trial plus only the template's allowed keys (`RETRAIN_TEMPLATE_KEYS`). Run by `slurm/run_finalize.sh`. | `python scripts/write_retrain_config.py --search-experiment search_loss_v8c --template exp1_l1_retrain --out configs/hydra/experiment/exp1_l1_retrain_generated.yaml` |
| `warm_start_study.py` | Seed a restarted study from an old journal: COMPLETE trials, PRUNED trials past `--rung-step` (as ASHA rung entries), with distributions rebased onto the new search space | `python scripts/warm_start_study.py <old journal> <old study> <new journal> <new study> --enqueue 4 --rank-by tail` |
| `seed_v6_from_v5.py` | Replay one study's COMPLETE trials into another's storage (idempotent). Superseded for restarts by `warm_start_study.py`. | `uv run python scripts/seed_v6_from_v5.py --dry-run` |
| `convert_optuna_journal.py` | Copy a JournalStorage file into SQLite for optuna-dashboard, optionally launching it | `python scripts/convert_optuna_journal.py study.journal --dashboard` |

## Memory and speed

| Script | Use it to… | Example |
|---|---|---|
| `probe_local_memory.py` | Map the UNet VRAM frontier (filters × blocks × patch × batch). `--mode model` fits the closed form in `core/memory_model.py` and bisects the device ceiling. Its coefficients feed `optimization.memory_guard`. Cluster wrapper: `slurm/run_job_b200_probe_memory.sh`. | `uv run python scripts/probe_local_memory.py --mode model` |
| `estimate_cache_ram.py` | Measure the host RAM that `training.cache_rate: 1.0` needs on a real split, from `.npy` headers (nothing decompressed) | `uv run python scripts/estimate_cache_ram.py +experiment=search_loss_v8c --split train` |
| `time_trial_step.py` | Time forward, backward and loss of one step of a saved trial config, to find the slow part | `python scripts/time_trial_step.py <trial_dir>` |
| `probe_backward_variants.py` | Find which cuDNN or activation knob makes a UNet backward pass slow, at a given architecture corner | `python scripts/probe_backward_variants.py --filters 160 --patch 192 --batch 2 --act silu` |
| `probe_infer_vram.py` | Peak GPU memory (allocated and reserved) of `spectro infer` on one volume: the run's own mode (full volume for the UNets) and each alternative config under `checkpoints/`. Allocated is what a smaller GPU must hold to avoid the sliding-window fallback. Cluster wrapper: `slurm/probe_infer_vram.sh`. | `python scripts/probe_infer_vram.py <run_dir> <case.npz> config_sliding.json` |
| `probe_bwd_one.py` | Time one forward+backward under one set of backend knobs, one variant per process so each can be wrapped in `timeout` | `python scripts/probe_bwd_one.py --filters 160 --patch 192 --batch 2 --benchmark 1` |

## Datasets

| Script | Use it to… | Example |
|---|---|---|
| `dataset_shape_stats.py` | Report the distribution of volume shapes per split (per axis and in voxels), from `.npy` headers only | `uv run python scripts/dataset_shape_stats.py data=nuk` |
| `analyze_clamp_window.py` | Measure what the `input_normalization.ct` clamp window does to a split: displacement onto the rails, inside vs outside the body, and the lossless window | `uv run python scripts/analyze_clamp_window.py +experiment=search_loss_v8c --split val` |
| `check_calibration_gap.py` | Compare total reconstructed activity with total truth activity per patient (the global calibration offset behind input RC > 1) | `python scripts/check_calibration_gap.py DATA_DIR` |
| `split_dataset_by_timepoint.py` | Split a multi-timepoint dataset into `<dataset>_24h`, `_48h`, … next to it, by the `-t<hours>` token of the file names. Same files, same splits, relative symlinks by default (`--mode copy` for stand-alone folders). Standard library only, so plain `python3` runs it on nuk. | `python3 scripts/split_dataset_by_timepoint.py <training_data_root>/<dataset> --dry-run` |

## Predictions and evaluation

| Script | Use it to… | Example |
|---|---|---|
| `rescale_inference.py` | Rescale a prediction NPZ's `inference` (or `prediction`) so its total activity matches a reference key (`--reference-key`, default `recon_act_conc`), over the whole volume or only the body (`--mode body`). Writes `<stem>_rescaled_to_input.npz`. `spectro infer --rescale-to-input` does the same at inference time. | `python scripts/rescale_inference.py preds/*.npz --mode body` |

## Dosimetry

| Script | Use it to… | Example |
|---|---|---|
| `dosimetry.py` | Standalone wrapper around `spectro dosimetry` (same implementation, `spectro_nn.cli._dosimetry`) | `python scripts/dosimetry.py --folder data/patient01_timepoints/ --output results/p01.json` |
| `dosimetry_nifti.py` | Kidney cumulated activity from one NIfTI folder per timepoint (`recon_act_conc.nii.gz`, `prediction.nii`, `segmentation.nii.gz`), using the project's curve fitting | `python scripts/dosimetry_nifti.py data/p01_24h/ data/p01_48h/ data/p01_72h/ --output results/p01.json` |
| `export_saved_dosimetries.py` | Copy the dosimetries saved from the UI into a target directory, one subfolder per label | `python scripts/export_saved_dosimetries.py --help` |
| `recalculate_dosimetries.py` | Recompute saved UI dosimetries at a given isotropic voxel size (default 4 mm) and overwrite their JSONs in place | `python scripts/recalculate_dosimetries.py --voxel-size-mm 4` |

## Infrastructure and reporting

| Script | Use it to… | Example |
|---|---|---|
| `gen_slurm_scripts.py` | Render the generated SLURM scripts from `slurm/job_matrix.yaml` + `slurm/templates/`. `--check` exits 1 when one is stale, and `tests/test_slurm_scripts.py` runs it. | `python scripts/gen_slurm_scripts.py --check` |
| `smoke_install.sh` | Build the wheel, install it (with `[ui]`) into a fresh virtualenv outside the checkout, and run a new user's first session from an empty directory: presets, a user preset from `SPECTRO_CONFIG_DIR`, `synth`, `check-data`, a short `quickstart` training with catalog registration, the Streamlit app headless. Also asserts the wheel carries no data files. CI job `smoke_install`. | `UV_TORCH_BACKEND=cpu scripts/smoke_install.sh` |
| `register_finished_run.py` | Put a finished run into the catalog after its end-of-training write failed (run log: `sqlite tracking: failed to register model … locking protocol`), so `spectro db list-models` and a catalog sync see it. Writes the run's `catalog_pending.json` when there is one (the next run in the same outputs folder also does this by itself), else rebuilds the row from `config.json`, the trace files and `run.log`; retries on SQLite lock errors | `python scripts/register_finished_run.py outputs/hydra-run/<run> --dry-run` |
| `pull_from_core.sh` | rsync checkpoints, evaluations, metrics, Optuna journals or generated configs back from the cluster (`SPECTRO_CORE_HOST`, `SPECTRO_CORE_BASE`, `SPECTRO_LOCAL_BASE`) | `./scripts/pull_from_core.sh --checkpoints exp1` |
