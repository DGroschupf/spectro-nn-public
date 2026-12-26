# spectro-nn

**3D deep learning for denoising and partial-volume correction of Lu-177 SPECT.**

SPECT images used for dosimetry in Lu-177 therapy are noisy and blurred, so
small lesions appear less active than they are. `spectro-nn` trains networks
that recover the activity concentration (kBq/ml) from a reconstruction and a
CT-derived density map. The training pairs come from Monte Carlo simulations,
which provide the ground truth that patient scans cannot. They are produced by
the companion repository [spectro](https://github.com/DGroschupf/spectro-public).

Built for a Master's thesis in medical physics at LMU Munich.

```mermaid
flowchart LR
    IN["SPECT reconstruction<br/>+ CT density map"] --> NET["3D network"] --> OUT["Activity map<br/>kBq/ml"]
    OUT --> EV["Evaluation<br/>recovery · noise · leakage"]
    OUT --> DOS["Multi-timepoint<br/>dosimetry"]
```

## Highlights

- **Six architectures behind one interface:** U-Net, SwinIR, SwinFIR,
  SwinUNETR, Restormer and Mamba.
- **Validated configuration.** Experiments are composed with Hydra and checked
  against a strict Pydantic schema before any compute starts.
- **One objective** drives pruning, checkpoint selection and the final score of
  the distributed Optuna search.
- **Quantitative evaluation** per body, kidney and lesion, including recovery
  coefficients, contrast and background leakage.
- **Cluster-ready.** Multi-GPU training (DDP/FSDP), resumable runs and generated
  SLURM scripts.
- **Hexagonal architecture**, enforced by tests, with more than 2,500 tests in total.

> [!IMPORTANT]
> This repository contains no patient data and no trained weights. Paths and
> hosts are placeholders. This is research code and not a medical device.

## Documentation

Start at [docs/index.md](docs/index.md). Useful entry points:

| Topic | Page |
|---|---|
| Install and run a first training | [Getting started](docs/getting-started.md) |
| How the system fits together | [System tour](docs/overview.md) · [Architecture](docs/architecture.md) · [Decision records](docs/decisions/index.md) |
| The method | [Methods](docs/methods.md) · [Evaluation metrics](docs/evaluation_metrics.md) |
| Commands and configuration | [CLI reference](docs/cli/index.md) · [Hydra guide](docs/hydra.md) · [Presets](docs/reference/presets.md) |
| Search and cluster | [Hyperparameter search](docs/optimizer_readme.md) · [SLURM](docs/slurm.md) · [Container](docs/container.md) |

## Installation

Python 3.12–3.14 on Linux or macOS. A GPU is optional: `runtime.device=auto`
(the default) picks CUDA, else Apple-silicon MPS, else the CPU.

```bash
# As a package, no clone needed (the [ui] extra adds the Streamlit hub)
uv tool install "spectro-nn[ui] @ git+https://github.com/DGroschupf/spectro-nn-public"
# or: pip install "spectro-nn[ui] @ git+https://github.com/DGroschupf/spectro-nn-public"
# or a wheel built from a clone with `uv build`: pip install "spectro_nn-*.whl[ui]"

# For development, from a clone (edits to configs/hydra apply immediately)
uv sync
```

The package carries its own config tree and UI; nothing needs the repository
at run time. On a machine that is not one of the preconfigured sites
(cluster / nuk / mac), everything lives in one workspace, `SPECTRO_HOME` (default
`~/spectro-nn`):

| Path | What |
|---|---|
| `training_data/<dataset>/{train,val,test}/*.npz` | Datasets; `data.training_data=<dataset>` picks one |
| `outputs/` | Run outputs |
| `.spectro/db.sqlite3` | The experiment catalog (`spectro db ...`, the hub) |
| `configs/` | Your own presets and groups, laid out like `configs/hydra` (`experiment/my_run.yaml` → `spectro train my_run`); move it with `SPECTRO_CONFIG_DIR` |

A first run, a few minutes on a laptop:

```bash
spectro synth ~/spectro-nn/training_data --cases 16 --size 48   # synthetic corpus, seconds
spectro train quickstart                                        # small UNet, 20 epochs
spectro ui                                                      # browse the run
```

Your own data: NPZ archives per patient with the keys `data.volumes` names
(see [Dataset Keys](#dataset-keys)); `spectro check-data data.training_data=<dataset>`
validates a dataset before any training. Every variable:
[docs/reference/environment.md](docs/reference/environment.md).

---

## Quick Start

```bash
# Point the data paths at your dataset (configs/hydra/data/), then check it
uv run spectro check-data exp1

# Train the canonical UNet experiment
uv run spectro train +experiment=exp1

# Evaluate a saved checkpoint
uv run spectro infer-eval +experiment=eval_exp1

# Predict on new data (no ground truth needed)
uv run spectro infer --run outputs/exp1-unet-l1 --input data/test/ --output preds/

# Launch the Streamlit hub
uv run spectro ui
```

No dataset at hand? `spectro synth` generates a synthetic training corpus, see
[Synthetic pretraining](docs/synthetic_pretraining.md).

## The `spectro` CLI

| Command | What it does |
|---|---|
| `spectro train` | Train a model from a composed Hydra config, or `--resume` an interrupted run |
| `spectro infer-eval` | Evaluate a checkpoint: predict + compute metrics + export NPZs |
| `spectro infer` | Predict only — no ground truth required (npz folder / single npz / NIfTIs) |
| `spectro salience` | Gradient saliency map for a checkpoint + overlay PNG (which input voxels drive a region's prediction) |
| `spectro optimize` | Distributed Optuna hyperparameter search |
| `spectro synth` | Generate a synthetic PVC training corpus — no simulator, no cluster |
| `spectro grok` | Diagnose a run's regime: memorising, compressing, or underfitting |
| `spectro check-data` | Validate a dataset against its `data.volumes` schema, no training |
| `spectro eval-preds` | Re-compute metrics on already-saved prediction NPZs (no model load) |
| `spectro dosimetry` | Red-bone-marrow cumulated activity from multi-timepoint NPZs (absorbed dose opt-in) |
| `spectro view` | Open exported NPZ files in napari |
| `spectro validate` | Compose + validate a config, print the resolved YAML, run nothing |
| `spectro presets` | List experiment presets and config groups |
| `spectro manual` | Print (or write) the full auto-generated config reference |
| `spectro db ...` | Catalog: models, inferences, evaluations, datasets, jobs, sync |
| `spectro ui` | Launch the Streamlit hub (`src/spectro_ui/app.py`) |

Every config-driven command (`train`, `infer-eval`, `optimize`, `validate`, `check-data`) accepts Hydra overrides as positional arguments, and a **bare first argument is preset shorthand** (`spectro train exp1` ≡ `spectro train +experiment=exp1`):

```bash
spectro train exp1 model=swinunetr losses=dice training.num_epochs=200
spectro train exp1 --dry-run     # show the resolved config, run nothing
```

## Config Groups

Experiments are built by selecting one option per group:

| Group | Flag | Options |
|---|---|---|
| model | `model=` | `unet`, `swinir`, `swinfir`, `restormer`, `mamba`, `swinunetr` |
| training | `training=` | `standard` |
| losses | `losses=` | `baseline` / `l1`, `dice`, `boundary_rmse`, `pvc_heavy`, `denoise_only` |
| cropping | `cropping=` | `smart` *(default)*, `aimed`, `aimed_lesion`, `z_slider` |
| data | `data=` | `auto` *(default)*, `cluster`, `nuk`, `mac` |
| optimization | `optimization=` | `disabled` *(default)*; UNet: `search_arch_v7d` (architecture), `search_loss_v8c` (loss balance + weight decay), `search_wd_v9` (weight decay); `search_swinfir`. Finished studies live under `archived/` (`archived/search_arch_v7`, `archived/search_loss_v8`/`_v8b`, `archived/search_l1_v4`/`_v5`/`_v6`, `archived/search_swinunetr`, `archived/search_swinir`, `archived/search_restormer`, `archived/search_mamba`) |
| experiment | `+experiment=` | `exp1`, `eval_exp1`, `hyper_l1_v4_t96_best_unet_wd`, `finetune_real`, `synth_grok_probe`, `search_*`, `exp1_*_retrain`; older runs and finished studies under `archived/` (e.g. `+experiment=archived/hyper_l1_v4_t96_best_unet_smi_map_body_masked`) — `spectro presets` lists all with descriptions |

`data=auto` detects the machine automatically (cluster / nuk / mac) by checking which dataset paths exist — no manual path configuration needed in most cases.

### Experiment Presets

Named presets in `configs/hydra/experiment/` bundle a full composition. Use `+experiment=` to load one, then add overrides on top:

```bash
# Load preset, swap loss function
spectro train +experiment=exp1 losses=dice

# Load preset, override specific field
spectro train +experiment=exp1 training.num_epochs=100

# Evaluate with custom data path
spectro infer-eval +experiment=eval_exp1 data.eval_path=/your/data/test/

# Evaluate with count rescaling
spectro infer-eval +experiment=eval_exp1 evaluation.renormalize_to_input_counts=true
```

## Dataset Keys

The pipeline addresses volumes by **role**; `data.volumes` says which NPZ array
fills each role. `data=auto` (and every machine group) resolves to:

| Role | `data.volumes` key | NPZ array | Description |
|---|---|---|---|
| input | `input` | `recon_act_conc`, `rho_map` | SPECT reconstruction + CT-derived density (g/mL) → `model.in_channels = 2` |
| target | `target` | `smi_map` | Training target |
| seg | `seg` | `segmentation` | TotalSegmentator organ labels |
| body_mask | `body_mask` | `segmentation_body` | Body mask |
| lesion_map | `lesion_map` | `lesion_maps` | 0 = background, 1/2 = left/right kidney, ≥ 3 = lesions |
| passthrough | `passthrough` | `[]` | Extra arrays loaded raw for evaluation |

Other arrays found in the archives: `true_act_conc` (ground-truth activity),
`recon_noisy_act_conc` / `recon_noiseless_act_conc` (reconstruction variants).
Override one role per experiment, e.g. `data.volumes.target=true_act_conc`.

`model.in_channels` must equal `len(data.volumes.input)`. Run `spectro check-data <preset>`
to validate a dataset against the configured `data.volumes` schema before training;
`spectro train` runs the same check first. The CT window
(`input_normalization.ct`) must be given in the unit the key is stored in —
`rho_map` is density in g/mL (window `[0, 2.7]`), not HU.

## Development

```bash
uv sync && uv run pre-commit install   # ruff lint+format, YAML checks, large-file guard
uv run pytest                          # full suite (slow e2e tests included)
uv run pytest -m "not slow"            # fast inner loop
uv run pytest --cov                    # with coverage
uv run ruff check . && uv run complexipy .   # what CI runs besides pytest
uv run pyright                         # static type checking (src/)
scripts/smoke_install.sh               # build + install the wheel outside the repo, run a first session
```

`tests/` mirrors `src/spectro_nn/` layer by layer; `tests/test_layering.py`
enforces the hexagonal dependency rule ([docs/architecture.md](docs/architecture.md)).

The config schema (`src/spectro_nn/config/experiment.py`) is the single source of truth.
The Hydra structured-config backbone and `spectro manual` are both generated from it and cannot drift.

## License

[MIT](LICENSE) for the original code. The SwinFIR network is an exception: it is
licensed under CC BY-NC-SA 4.0 and **may not be used commercially**. SwinIR and
NiiVue also keep their own licenses, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

Dennis Groschupf
