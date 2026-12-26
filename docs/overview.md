# System tour

> **Status:** Current · **Audience:** a new contributor or reader who wants the
> whole picture before opening any file. Class and module names are the
> stable entry points. Follow them in the [API reference](reference/api.md).

spectro-nn is one Python package (`spectro_nn`) plus a torch-free catalog
package (`spectro_db`), driven by one CLI. This page follows the four things
the system does: **train**, **search**, **predict** and **record**. It names
the code that does each step.

## The pieces

```mermaid
flowchart TB
    subgraph entry["Entry points"]
        CLI["spectro CLI<br/>cli/app.py"]
        SL["SLURM scripts<br/>slurm/"]
        UI["Streamlit hub<br/>src/spectro_ui/"]
    end
    subgraph roots["Composition roots"]
        LAUNCH["orchestration/launcher.py<br/>single · torchrun/srun env · spawn"]
        SVC["orchestration/training_service.py<br/>wires adapters to ports"]
    end
    subgraph app["Use cases (application/)"]
        TR["Trainer"]
        EV["Evaluator"]
        OPT["Optimizer"]
        INF["inference · salience · dosimetry · synth"]
    end
    subgraph ports["Ports (Protocols)"]
        P["DataPort · TrackingPort · CatalogPort · TrainingPort ·<br/>OptimizationPort · ModelRegistryPort · DatasetCheckPort"]
    end
    subgraph adapters["Adapters"]
        NPZ["npz_nifti_adapter"]
        TRK["sqlite_tracking_adapter<br/>sqlite_catalog_adapter"]
        OPA["optuna_adapter"]
    end
    subgraph core["core/ (pure math, no I/O)"]
        NET["networks: UNet · SwinIR · SwinFIR ·<br/>SwinUNETR · Restormer · Mamba"]
        LOSS["losses · metrics · objective"]
        DATA["transforms · augmentation · dosimetry"]
    end
    DB[("spectro_db")]
    SL --> CLI
    UI -- subprocess --> CLI
    UI -- reads --> DB
    CLI --> LAUNCH --> SVC
    SVC --> TR & EV & OPT
    CLI --> INF
    TR & EV & OPT & INF --> P
    P -. implemented by .- NPZ & TRK & OPA
    TR & EV & OPT & INF --> core
    TRK --> DB
```

Arrows point in the direction of imports. `core` imports nothing else from the
package, use cases see only ports, and only the composition roots know which
adapter fills which port. `tests/test_layering.py` enforces this
([Architecture](architecture.md), [ADR 0001](decisions/0001-hexagonal-architecture.md)).

## 1. Train

```mermaid
sequenceDiagram
    autonumber
    actor U as user / sbatch
    participant C as cli/app.py
    participant L as launcher
    participant S as TrainingService
    participant T as Trainer
    participant E as Evaluator
    participant K as tracking adapter
    U->>C: spectro train exp1 model=swinunetr
    C->>C: Hydra compose() + ExperimentConfig validation<br/>(fails here on any typo), attach run.log
    C->>L: run_training_distributed(config)
    L->>L: plan: single process · env (torchrun/srun) · spawn one worker per GPU
    L->>S: ApplicationRunner(TrainingService(config)).run_training()
    S->>T: Trainer.run(config)
    T->>T: dataset check against data.volumes (raises before any artifact)
    T->>K: start_run
    loop every epoch
        T->>T: patches → forward (bf16 AMP) → CompositeLoss → step
        T->>T: validation pass on full volumes → objective terms
        T->>T: selection metric → best_model.pt · latest.pt · traces
    end
    T->>E: post-training evaluation (val / test)
    E-->>T: metrics.json, per_sample_metrics.json, prediction NPZs
    T->>K: end_run → model registered in the catalog
```

What each step does precisely, with the formulas: [Methods](methods.md). The
data path inside one training step:

```mermaid
flowchart LR
    A[("NPZ archives<br/>train / val / test")] --> B["patient discovery +<br/>dataset check"]
    B --> C["global percentile stats<br/>(train split only) →<br/>normalization_stats.yaml"]
    C --> D["MONAI transforms<br/>load · channel-first · RAS ·<br/>normalise · body-mask · float32"]
    D --> E["patch crop<br/>(cropping=smart …)<br/>+ augmentation"]
    E --> F["DataLoader"]
    F --> G["network<br/>core/networks/…"]
    G --> H["CompositeLoss<br/>PVC terms + Dice"]
```

Code: `adapters/npz_nifti_adapter.py` → `core/data/transforms.py` →
`application/trainer.py` → `core/networks/` → `core/losses/`.

## 2. Search

```mermaid
flowchart TB
    A["spectro optimize search_loss_v8c<br/>(one per SLURM array task)"] --> B["Optimizer + OptunaAdapter"]
    B <--> J[("optuna/study.journal<br/>shared by all workers")]
    B --> C{"sample trial<br/>(TPE)"}
    C --> D{"memory guard:<br/>fits budget_gb?"}
    D -- no --> X["pruned before build"]
    D -- yes --> E["Trainer.run on the trial config<br/>output_dir/trial_NNNNN"]
    E -- "objective at each validation" --> F{"ASHA rung:<br/>top fraction?"}
    F -- no --> P["PRUNED"]
    F -- yes --> E
    E --> G["trial value = smoothed<br/>selection objective"]
    G --> H["keep trial_traces/,<br/>delete trial weights"]
    H --> C
```

When the array ends, `slurm/run_finalize.sh` writes a retrain preset from the
best trial and trains it to full length. Pruning, checkpoint selection and the
trial value use the same objective
([ADR 0004](decisions/0004-one-objective.md)). Workflow and scripts:
[Hyperparameter search](optimizer_readme.md), [Cluster operations](slurm.md).

## 3. Predict and analyse

| Command | Use case | Reads | Writes |
|---|---|---|---|
| `spectro infer-eval` | `Evaluator` | a checkpoint + a labelled split | `checkpoints/evaluation/<split>/`: metrics and predictions |
| `spectro infer` | `application/inference.py` | a run dir (config + `normalization_stats.yaml` + `best_model.pt`) or a catalog alias | NPZ with the original arrays plus `inference` in physical units, or NIfTI. One full-volume pass, with a sliding-window fallback on OOM. |
| `spectro eval-preds` | `application/eval_preds.py` | saved prediction NPZs | metrics, without loading a model |
| `spectro salience` | `application/salience.py` | a checkpoint + one input | `*_salience.npz` + overlay PNG |
| `spectro dosimetry` | `application/dosimetry.py` | a patient's timepoint NPZs | cumulated activity (and optionally absorbed dose) around bone lesions |
| `spectro grok` | `core/grokking.py` | `grokking_trace.jsonl` | a regime diagnosis |

Metric definitions: [Evaluation metrics](evaluation_metrics.md).

## 4. Record

Every producing command registers what it made in the workstation's
`spectro_db` catalog through the tracking and catalog adapters. That covers
models (with config, metrics and loss curves), inferences, evaluations,
salience maps, searches and SLURM jobs. Catalogs on different machines are
merged by `spectro db sync`. The Streamlit hub reads the local catalog and
launches work by calling the CLI. See [Experiment catalog](spectro_db.md) and
[Streamlit hub](frontend.md).

## Where to go next

| To… | Read |
|---|---|
| Put new code in the right place | [Architecture](architecture.md) (folder contract and placement checklist) |
| Know why it is built this way | [Decision records](decisions/index.md) |
| Look up a term | [Glossary](glossary.md) |
| Run it | [Getting started](getting-started.md) |
