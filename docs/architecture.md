# Architecture Guide

> **Status:** Current · **Audience:** anyone adding or moving code. The
> dependency rule below is enforced by `tests/test_layering.py`. For the
> runtime view (what calls what during a run), see the [System tour](overview.md).
> For why the layering exists, see [ADR 0001](decisions/0001-hexagonal-architecture.md).

## Purpose
This document defines which type of code belongs to each folder in the project.
It is the source of truth for keeping the codebase clean, testable, and scalable.

## Architectural Style
The project follows a hexagonal architecture with strict layering:
- Core contains domain logic and tensor math.
- Ports define contracts.
- Adapters implement infrastructure details.
- Application orchestrates use-cases.
- CLI and SLURM are external entrypoints.

Dependency rule:
- Dependencies flow inward only.
- `core` depends on nothing else in the package — not even `config`. Where a
  core function needs the shape of a config object, it declares a `Protocol`
  (`core/networks/model_spec.py`, `core/losses/loss_spec.py`) that the
  Pydantic model satisfies structurally.
- `application` depends on ports, never on concrete adapters.
- `ports` may name `config` types in its signatures — a port has to speak the
  vocabulary its callers use, and `config` is a torch-free schema with no
  behaviour. It may not import `application`.
- `config` and `io` may import only `core`; `adapters` and `application` may
  import `core`, `ports`, `config` and `io`.
- `cli` and `orchestration` are the composition roots: the only layers allowed
  to wire concrete adapters to ports.
- `spectro_nn` and `spectro_db` must never import `spectro_ui`. The Streamlit
  app shells out to the CLI, not the reverse.

**This is enforced, not just documented.** `tests/test_layering.py` walks the
AST of every module under `src/` and fails on a violation, including lazy
imports inside function bodies. Change the table in that file, deliberately,
if a rule needs to change. The permitted imports per layer (`ALLOWED`):

| Layer | May import |
|---|---|
| core | — |
| config, io | core |
| ports | core, config |
| adapters, application | core, ports, config, io |
| orchestration | core, ports, config, io, adapters, application |
| cli | everything above plus orchestration |

The same table as a graph. An arrow means "may import", and anything without
an arrow is a test failure:

```mermaid
flowchart BT
    core["core<br/>tensor math, no I/O"]
    config["config<br/>Pydantic schema"]
    io["io<br/>file formats"]
    ports["ports<br/>Protocols"]
    adapters["adapters<br/>NPZ · catalog · Optuna"]
    application["application<br/>use cases"]
    orchestration["orchestration<br/>composition root"]
    cli["cli<br/>composition root"]
    config --> core
    io --> core
    ports --> core & config
    adapters --> core & ports & config & io
    application --> core & ports & config & io
    orchestration --> application & adapters
    cli --> orchestration
    adapters -. "only bridge" .-> db[("spectro_db<br/>separate package")]
```

`orchestration` and `cli` may also import every layer below them (the table
above is exhaustive). The graph shows only the edges that matter for reading
it.

## Repository-Level Responsibilities

| Path | What it is for | Typical content |
|---|---|---|
| pyproject.toml | Build, packaging, dependencies, CLI entrypoints | hatchling config, uv-compatible dependency declarations, tooling settings |
| uv.lock | Reproducible environment contract | exact dependency resolution used locally and on HPC |
| slurm/run_*.sh | HPC execution recipes, one per kind + hardware preset | `#SBATCH` header only; the shared body lives in `slurm/lib.sh` |
| slurm/lib.sh | The job body every submit script sources | repo/container paths, job environment, `spectro_exec`, banners |
| slurm/job_matrix.yaml, slurm/templates/ | Generated train/finalize/retrain scripts | one row per script, rendered by `scripts/gen_slurm_scripts.py` |
| spectro-nn-container.def | Singularity image definition | NGC PyTorch base + `uv export --no-dev` (see `docs/container.md`) |
| scripts/ | One-off analysis and maintenance tools | study inspection, retrain-config generation, memory/timing probes, dataset stats |
| configs/ | Experiment definitions | YAML files validated by Pydantic before execution |
| logs/ | Runtime job outputs | SLURM stdout/stderr artifacts |
| docs/plans/ | Delivery plans for larger refactors | ordered build plan, risks, done criteria |
| docs/architecture.md | Architectural contracts | folder responsibilities and dependency direction |
| docs/ | User and methods documentation | CLI reference (`docs/cli/`), Hydra fields, metrics, the scientific methods write-up |
| tests/ | Automated verification | unit and orchestration tests grouped by layer |
| src/spectro_nn/ | The training/evaluation package | all production Python code |
| src/spectro_db/ | The SQLite experiment catalog | separate, torch-free package mounted as `spectro db` |
| src/spectro_ui/ | Streamlit app (the `ui` extra) | shells out to the `spectro` CLI; never imported by `spectro_nn` / `spectro_db` |

## Package Namespace
Training and evaluation code lives under `src/spectro_nn`. The experiment
catalog is a separate, torch-free package under `src/spectro_db`, reached from
`spectro_nn` only through `adapters/sqlite_catalog_adapter.py` and
`adapters/sqlite_tracking_adapter.py`.

## Folder-by-Folder Responsibilities

### src/spectro_nn/core/

Purpose:
- Mathematical and algorithmic heart of the project.
- Pure or mostly pure PyTorch tensor operations.

Put this here:
- Network definitions and architecture selection logic.
- Loss definitions, including PVCLoss and DiceLoss.
- Metric implementations or metric wrappers used by evaluator.
- Domain-level data transform logic that does not require orchestration concerns.

Do not put this here:
- CLI parsing.
- Tracking / catalog logging calls.
- Optuna study orchestration.
- File-path and job-environment policy.

Current contents:
- core/networks: `u_net`, `swin_ir`, `swin_fir` (SwinIR + spatial-frequency
  blocks), `swin_unetr`, `restormer`, `mamba`; `factory.build_model`;
  `inference.predict_volume` (full-volume pass with sliding-window/shifted
  fallback); `model_spec.py` (the config-shaped `Protocol`).
- core/losses: `pvc.PVCLoss` (all region, gradient, metabolic-fidelity and
  focal-frequency terms), `dice.SoftDiceLoss`, `composite.CompositeLoss`,
  `loss_spec.py`.
- core/metrics: `metrics.py` (every `compute_*` formula),
  `objective.py` (the search objective shared by pruning, selection and the
  final score), `prediction_metrics.py` (flat metrics over saved predictions).
- core/data: `transforms.py` (`build_model_input_transforms`, shared by
  training, evaluation and inference; `build_train_transforms` takes frozen
  `CropSpec` / `AugmentSpec` value objects, the core-side spelling of
  `CroppingConfig` / `AugmentationConfig`, which the data adapter builds from
  the config), `augmentation.py`.
- core/dosimetry: torch-free ROI geometry (`rois`), time-activity fits
  (`curves`), grid constants (`grid`), radial profiles (`radial`).
- core/optimizers.py, core/schedulers.py: optimizer (Adam/AdamW, decay groups)
  and LR-scheduler builders from spec dataclasses — no config import.
- core/grokking.py: regime diagnosis from the per-epoch weight-norm trace.
- core/phantoms.py, core/pvc_forward.py: synthetic digital phantoms and the
  analytic activity → reconstruction forward model behind `spectro synth`.
- core/renorm.py: count renormalization multiplier (shared by inference and the
  evaluator); core/filters.py: separable Gaussian blur / max-pool.
- core/labels.py: TotalSegmentator and lesion-map label constants.
- core/results.py, core/result_metrics.py: torch-free result DTOs and their
  flattening into tracking metrics.
- core/preprocessing_version.py: the version stamped into prediction NPZs.
- core/volume_roles.py: the canonical volume vocabulary (`VolumeRole`:
  input / target / seg / body_mask / lesion_map), the alias registry and
  `derived_key`. Stdlib-only; imported by the config layer, so
  `core/__init__.py` re-exports the heavy names lazily (PEP 562).
- core/dataset_checks.py: pure numpy dataset rules (required keys, shape
  agreement, NaN/Inf/all-zero, kidney labels, body mask, value-range) keyed
  by role. No I/O — the inspector adapter feeds it.
- core/memory_model.py: closed-form peak-VRAM model for a UNet training step
  (fitted from probe measurements). Torch-free and side-effect-free, so both
  scripts/probe_local_memory.py and the optimizer's memory frontier can share
  one definition of "does this architecture fit".

### src/spectro_nn/ports/

Purpose:
- Interface contracts between use-cases and infrastructure.

Put this here:
- Protocols for data access, tracking, optimization, and model persistence.

Do not put this here:
- Concrete implementation code.
- Third-party service initialization.

Current ports:
- `data_port.DataPort`,
- `tracking_port.TrackingPort`,
- `catalog_port.CatalogPort` (record and resolve catalog entities),
- `optimization_port.OptimizationPort`,
- `model_registry_port.ModelRegistryPort`,
- `dataset_check_port.DatasetCheckPort` (`inspect_split` → `SplitInspection`),
- `training.TrainingPort` (what `ApplicationRunner` drives).

### src/spectro_nn/adapters/

Purpose:
- Concrete implementations of ports.

Put this here:
- `npz_nifti_adapter.py`: NIfTI and NPZ loading (`DataPort`), including
  normalization-stats caching and the non-finite screen.
- dataset_inspector.py: the `DatasetCheckPort` implementation — reuses the
  NPZ adapter's layout discovery so the check sees the exact patient set
  training sees; zip-directory / `.npy`-header tiers before any array load.
- `sqlite_tracking_adapter.py` (`TrackingPort`) and `sqlite_catalog_adapter.py`
  (`CatalogPort`): the only bridges into `spectro_db`.
- `optuna_adapter.py`: study, storage and pruner construction.
- `model_registry_adapter.py`: local `torch.save`/`torch.load` model registry.

Do not put this here:
- Core domain formulas or model definitions.
- Top-level workflow orchestration decisions.
- A module that implements no port. A plain file reader is `io/`; something
  that wires adapters together is `orchestration/`.

### src/spectro_nn/application/

Purpose:
- Use-case orchestration layer connecting core logic with port-based infrastructure.

Put this here:
- trainer.py: `Trainer`, with setup, the epoch loop and `run()`. Its
  responsibilities are split into mixins, one module each:
  `trainer_state.py` (`TrainerState`: the per-run state, declared once),
  `trainer_validation.py` (`ValidationMixin`: the patch-loss and full-volume
  validation passes), `trainer_reporting.py` (`EpochReportingMixin`:
  per-epoch metrics, traces and checkpoint selection),
  `trainer_checkpoints.py` (`CheckpointMixin`: checkpoints and the
  `latest.pt` resume bundle) and `trainer_artifacts.py` (`RunArtifactsMixin`:
  run start and finish, meaning guards, JSON side-artifacts, tracking and the
  post-training evaluation). The grokking-trace file name is defined once, as
  `io/grokking_trace.py`'s `TRACE_NAME`.
- data_precheck.py: the start-of-run dataset check (`run_dataset_precheck`,
  `DatasetCheckReport`, `DatasetCheckError`) — first statement of
  `Trainer.run`, memoized across HPO trials, injected as a port.
- evaluator.py: `Evaluator`, the evaluation batch loop and prediction. Its
  concerns live in mixins it inherits: `evaluator_metrics.py`
  (`MetricsMixin`: per-case voxel, region, lesion-map and Dice metrics),
  `evaluator_aggregation.py` (`AggregationMixin`: cohort aggregation and the
  metrics JSON files) and `evaluator_scaling.py` (`ScalingMixin`:
  denormalization and count renormalization).
- optimizer.py: `Optimizer`, the Optuna study loop, trial scoring and the
  study summary. It inherits `optimizer_search_space.py`
  (`SearchSpaceMixin`: sampling a trial into a config), which builds on
  `optimizer_feasibility.py` (`FeasibilityMixin`: memory guard, pre-flight
  probe, slow-step and CUDA-loss handling, and `trial_constraints`).
- runner.py: `ApplicationRunner`, the use-case entry driven through `TrainingPort`.
- inference.py, salience.py: `spectro infer` / `spectro salience` workflows.
- eval_preds.py (+ eval_preds_format.py), dosimetry.py, synth.py: the
  `eval-preds`, `dosimetry` and `synth` workflows.
- distributed.py (DDP/FSDP primitives), gpu_health.py (CUDA failure
  classification), worker_runtime.py (DataLoader worker limits).

Do not put this here:
- Raw CLI argument parsing.
- Direct SLURM scripting.
- Hardcoded environment-specific paths.

### src/spectro_nn/orchestration/

Purpose:
- Cross-use-case pipeline assembly and multi-step run coordination.

Put this here:
- Pipeline runners that chain training, evaluation, and optional optimization phases.
- Job-level control flow and stage sequencing.
- `pipeline.py`: chains train → eval → optional optimize.
- **Composition roots.** `training_service.py` builds the data port
  (`NiftiAdapter.from_config`), tracking adapter, trainer, evaluator and
  optimizer from a config; `launcher.py`
  decides how many processes to start and composes that stack inside each one
  (`torch.multiprocessing.spawn` gives a worker a fresh interpreter, so it has
  to build its own). Both name concrete adapters, which is why they are here
  and not in `application/`.

Do not put this here:
- Low-level file format readers.
- Model internals.

### src/spectro_nn/io/

Purpose:
- Encapsulated low-level I/O operations.

Put this here:
- Filesystem readers and writers, including format readers that implement no
  port (`dosimetry_npz.py`, `eval_preds_npz.py`, `grokking_trace.py`).
- Serialization helpers: `model_io.py` (checkpoints, training state),
  `run_artifacts.py` (`config.json`, `dataset_names.json`, `data_check.json`).
- Dataset writers: `synthetic_dataset.py` (the `spectro synth` corpus layout and
  manifest), `phantom_nifti.py` (phantom hand-off to the sibling repo).
- Atomic output write helpers where needed.

Do not put this here:
- Business rules about loss balancing or architecture choices.
- Experiment tracking policy.
- Decisions about *what* to record — that is the caller's. This layer owns
  only how it lands on disk.

### src/spectro_nn/config/

Purpose:
- Strict runtime configuration and validation.

Put this here:
- Pydantic settings and experiment schemas.
- YAML loading and fail-fast validation logic.

Do not put this here:
- Training loop code.
- Metric logging side effects.

Modules:
- `experiment.py`: `ExperimentConfig`, the single source of truth — runtime,
  data (`volumes`, `check`), model, input_normalization, training, cropping,
  losses, evaluation, tracking, optimization.
- `hydra_schema.py`: the hydra-zen structured config generated from it.
- `manual.py`: `spectro manual`, generated from the same schema.
- `data_locations.py`: `data=auto` machine detection.
- `settings.py`: `pydantic-settings` app settings read from the environment / `.env`.

### src/spectro_nn/cli/

Purpose:
- Human-facing command interface.

Put this here:
- Typer command definitions.
- Argument and option handling.
- Dispatch to application use-cases after config validation.

Do not put this here:
- Domain tensor math.
- Direct data-layer file manipulation beyond minimal command-level checks.

Modules: `app.py` (every Typer command, `compose_config`, preset sugar) and
thin `_*.py` helpers per tool (`_checkdata`, `_dosimetry`, `_evalpreds`,
`_grok`, `_view`) that only format output. `spectro db` is mounted from
`spectro_db.cli.app`. Commands: see [cli/index.md](cli/index.md).

### src/spectro_nn/main.py

Purpose:
- Compatibility entrypoint forwarding to CLI app.

Put this here:
- Minimal bootstrap only.

Do not put this here:
- Training business logic.

## Training and Evaluation Responsibilities

### Trainer
Belongs in application layer.
Responsibilities:
- Run the dataset precheck, then select and initialize the architecture.
- Build data loaders via ports/adapters.
- Compute the weighted `CompositeLoss` (PVCLoss + DiceLoss).
- Run the optimization loop, tier-1/tier-2 validation, model selection, early
  stopping and the checkpoint / resume flow.
- Emit structured metrics for tracking and append the per-epoch traces.

### Evaluator
Belongs in application layer.
Responsibilities:
- Run inference for validation/test sets.
- Compute the output, input and paired-delta metrics
  (`docs/evaluation_metrics.md`) and the objective terms.
- Return a typed `EvaluationResult` used by tracker, optimizer and CLI.

## Tracking and Hyperparameter Optimization

### Catalog tracking (spectro_db)
- Adapter layer implementation.
- Application invokes tracking through a tracking port.
- Must log parameters, metrics, and checkpoint paths consistently.

### Optuna
- Adapter-backed optimization engine.
- Application orchestrates studies and objective execution.
- Search space and objective bindings must be config-driven.

## Data and Augmentation Boundaries

- File formats such as NIfTI and NPZ are infrastructure concerns and should be handled through io/adapters.
- Augmentation policy logic belongs in core/data when it is domain behavior.
- The alternating-noise coin-flip policy (`core/data/augmentation.py`) is treated as domain data policy, then executed via data pipeline integration.
- Volumes are addressed by role (`core/volume_roles.VolumeRole`); only
  `data.volumes` maps a role to an on-disk key.

## Testing Strategy by Folder

`tests/` mirrors `src/spectro_nn/` layer by layer. Match a new test to the
layer of the code under test.

| Test folder | Focus |
|---|---|
| tests/core | pure model/loss/metric/dosimetry logic |
| tests/ports | adapters satisfy the ports they claim to implement |
| tests/io | file and serialization behaviour with temporary paths |
| tests/adapters | NIfTI/NPZ I/O, catalog and Optuna adapters |
| tests/application | trainer/evaluator/optimizer use-cases |
| tests/orchestration | workflow sequencing and branching behaviour |
| tests/scripts | the maintenance scripts under `scripts/` |
| tests/cli | command-level behaviour |
| tests/config | schema validation and back-compat |
| tests/frontend | Streamlit services, without a browser |
| tests/spectro_db | the catalog package |

Repo-wide invariants live at the top level of `tests/`:

| File | Invariant |
|---|---|
| test_layering.py | the dependency rule above, checked over every module's AST |
| test_import_weight.py | the config layer and `core.volume_roles` stay torch-free |
| test_slurm_scripts.py | every `run_*.sh` parses, sources `slurm/lib.sh`, and its job name matches the GPUs it requests; generated scripts are not stale |
| conftest.py | no test writes into the repo root instead of `tmp_path` |

## HPC Execution Model

- `slurm/run_*.sh` are the batch entrypoints, one per job kind and hardware preset.
  The frontend Jobs page discovers them by glob and reads their `#SBATCH`
  directives to build its hardware picker, so the header is data, not
  decoration — keep the job name consistent with `--gres`.
- Each script is a `#SBATCH` header plus a payload; everything else
  (repo/container paths, the job environment, the singularity invocation, the
  banners) lives once in `slurm/lib.sh`, sourced by all of them.
- The container is built from `uv export --frozen --no-dev`, which excludes the
  `ui`/`viewer` extras and the dev group. Do not add a package to
  `[project.dependencies]` unless a training job imports it.
- All execution goes through package CLI commands, to preserve the boundaries
  above.

## Placement Checklist for New Code

1. If it parses terminal arguments, place it in cli.
2. If it coordinates a use-case, place it in application or orchestration.
3. If it is model/loss/metric tensor logic, place it in core.
4. If it integrates external tooling, place it in adapters behind a port.
5. If it performs raw file access, place it in io.
6. If it validates runtime settings, place it in config.

If a component appears to belong to multiple folders, split it by responsibility and keep dependency flow inward.
