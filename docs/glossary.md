# Glossary

> **Status:** Current · **Audience:** anyone meeting a term in the code, a
> config or a metric name for the first time. Where a term has a precise
> definition elsewhere, the entry links to it instead of repeating it.

## Imaging and physics

**SPECT**
: Single-photon emission computed tomography. The input is a quantitative SPECT
  reconstruction of a ¹⁷⁷Lu therapy acquisition. The dosimetry code uses the
  ¹⁷⁷Lu half-life of 159.5 h.

**Partial-volume effect (PVE) / partial-volume correction (PVC)**
: Limited scanner resolution spreads activity out of small or thin structures,
  so their measured concentration is too low (and the surroundings too high).
  The networks learn to undo this and the noise at the same time. `PVCLoss`,
  `pvc_weight` and the `pvc_*` dataset names refer to this task.

**SIMIND**
: The Monte Carlo SPECT simulator that produced the training data. The
  reconstruction is calibrated from counts to Bq with SIMIND's
  `calibration_factor`.

**Activity concentration**
: Activity per volume (Bq/ml or kBq/ml). Every intensity volume in the NPZ
  archives is one, except the density map.

**Timepoint**
: A scan's time after injection, in hours (for example 24 h, 48 h, 72 h, 168 h).
  Dosimetry needs several per patient. Datasets and catalog entries carry
  `timepoint_label` / `hours_post_injection`.

**Cohort**
: The set of patients a dataset contains. The active searches use the
  *intermittent all-timepoints* cohort
  (`pvc_recon_beta_0_05_20iterstd_nn_4e8_lesion_smi_maps_all_timepoints_intermitten`).

## Data

**NPZ archive**
: One file per patient (and timepoint) holding every volume as a named array.
  The layout is described in [Methods §2](methods.md#2-data-on-disk).

**Role**
: The name the pipeline uses for a volume, independent of its name on disk:
  `input`, `target`, `seg`, `body_mask`, `lesion_map`, `passthrough`
  (`core/volume_roles.py`). `data.volumes` maps roles to NPZ keys
  ([ADR 0007](decisions/0007-volume-roles.md)).

**`recon_act_conc`**
: The reconstructed SPECT activity concentration: the network's first input
  channel.

**`rho_map`**
: CT-derived mass density in **g/mL**: the second input channel. Its clamp
  window is `[0, 2.7]`, not a HU window (see the warning in the
  [preset catalog](reference/presets.md#archived-presets)).

**`smi_map` (SMI)**
: The SIMIND source map in kBq/ml: the activity the simulation started from,
  and the current ground-truth training target.

**`true_act_conc`**
: The earlier training target. Runs before the switch to `smi_map` trained on
  it, and the SMI-anchored metrics (`rc_smi*`) keep the two kinds of run
  comparable.

**`segmentation`, `segmentation_body`, `lesion_maps`**
: TotalSegmentator organ labels (role `seg`), the binary body mask (role
  `body_mask`), and the lesion map (role `lesion_map`): 0 = background,
  1 / 2 = left / right kidney, ≥ 3 = one label per lesion.

**Global percentile normalisation**
: Input and target are scaled by percentiles measured once over the **train**
  split and saved to `normalization_stats.yaml` in the run directory.
  Inference and evaluation reuse them ([Methods §3](methods.md#3-intensity-normalisation)).

**Patch / cropping**
: Training sees random 3D patches, not whole volumes. The `cropping` group picks
  the sampler (`smart`: foreground-biased random crop, the default; `aimed`,
  `aimed_lesion`, `z_slider`). See [Methods §5](methods.md#5-patch-sampling-cropping).

## Training and evaluation

**Preset**
: A YAML file in `configs/hydra/experiment/` that bundles a full config
  composition (`+experiment=<name>`, or a bare first CLI argument). See
  [Preset catalog](reference/presets.md).

**Config group / override**
: A Hydra directory of interchangeable options (`model=unet`, `losses=l1`, …)
  and a dotted `key=value` on the command line. See the [Hydra guide](hydra.md).

**Run directory**
: `data.output_dir`: everything one run writes (see
  [Getting started §6](getting-started.md#6-where-the-outputs-are)).

**Selection metric / smoothing**
: The value `best_model.pt` is chosen on. With smoothing, the median of the
  last few validation passes is used, so one lucky pass does not win
  ([Methods §9](methods.md#9-validation-model-selection-and-early-stopping)).

**Objective**
: The weighted sum of recovery, error and artefact terms that ranks models.
  One definition (`core/metrics/objective.py`) serves the pruner, checkpoint
  selection and the final trial score ([ADR 0004](decisions/0004-one-objective.md)).

**RC (recovery coefficient)**
: `mean(prediction[region]) / mean(target[region])`. 1 is perfect, and PVE pushes
  the input's RC below 1 in small hot regions. Variants: voxel-wise, hot-core,
  per-lesion. See [Evaluation metrics](evaluation_metrics.md#formulas).

**NMAE, CNR, contrast recovery, false hotspot, background leakage, VAA, Dice**
: The remaining evaluation metrics. Each is defined, with its formula and
  config switch, in [Evaluation metrics](evaluation_metrics.md).

**Degenerate case**
: A region that exists in a case but for which the prediction yields no finite
  metric value. It scores `degenerate_case_penalty` rather than being skipped.

**Shifted-window inference**
: Full-volume inference by overlapping patches blended together
  (`evaluation.use_shifted_window_inference`, `inference_overlap`).

**Salience map**
: A map of input voxels ranked by how much they drive the prediction in a
  target region: the gradient of the region's predicted activity with respect
  to the input, optionally noise-averaged (SmoothGrad). Made by
  [`spectro salience`](cli/salience.md).

**Grokking**
: Generalisation that arrives long after the training set has been memorised.
  `spectro grok` reads a run's per-epoch trace and classifies the regime as
  memorising, compressing or underfitting ([Grokking](grok.md)).

**DDP / FSDP**
: Distributed data parallel (one full model replica per GPU) and fully sharded
  data parallel (parameters, gradients and optimizer state split across GPUs).
  Selected by `runtime.distributed`.

## Hyperparameter search

**Study / trial**
: An Optuna study is one search (`optimization.study_name`), and a trial is one
  sampled configuration trained inside it.

**TPE**
: Tree-structured Parzen Estimator, the Bayesian sampler that proposes trials
  from the history of finished ones.

**ASHA / rung**
: Asynchronous Successive Halving, the pruner. At fixed epochs (*rungs*) a trial
  continues only if it ranks in the top fraction of trials that reached the
  same rung.

**JournalStorage**
: Optuna's append-only file storage, which lets all array workers share one
  study over NFS ([ADR 0005](decisions/0005-journal-storage.md)).

**Stage 1 / stage 2**
: The two-stage UNet search: architecture with the loss fixed, then loss
  balance with the architecture fixed.

**Memory guard**
: `optimization.memory_guard`. A closed-form VRAM model
  (`core/memory_model.py`) that prunes sampled trials that cannot fit, before
  any model is built.

**Warm start**
: Seeding a new study with the finished trials of an older one
  (`scripts/warm_start_study.py`), so the sampler does not start cold.

**Retrain / finalize**
: Training the best trial to full length under the recipe it was selected with
  (`scripts/write_retrain_config.py`, `slurm/run_finalize.sh`).

## Dosimetry

**Cumulated activity**
: The time integral of activity in a region (Bq·s), from the timepoint series.
  There are two integrals (`core/dosimetry/curves.py`). The *fitted* one is a
  mono-exponential integrated analytically, and it is withheld when the fit is
  unreliable. The *hybrid* one is a trapezoid over the measured points, a
  plateau back to injection, and a tail whose half-life is capped at the
  physical one. The hybrid never diverges.

**Red bone marrow (RBM)**
: The region `spectro dosimetry` reports cumulated activity for, around bone
  lesions. Absorbed dose is an opt-in (`--dose`). See
  [dosimetry](cli/dosimetry.md).

## Infrastructure

**Workstation**
: One of the machines a catalog lives on: `mac`, `nuk` or `cluster`. See
  [Environment variables](reference/environment.md).

**Catalog**
: The `spectro_db` SQLite database of models, inferences, evaluations, datasets,
  searches and jobs ([Experiment catalog](spectro_db.md)).

**Alias**
: A short unique name for a catalog model or NPZ dataset, usable wherever a
  model or input is expected (`spectro infer --model exp1-l1 --input p07_t48`).

**Tombstone**
: A soft-deleted catalog row (`deleted_at` set). It is hidden from queries but
  kept, so the deletion replicates on sync.

**Composition root**
: The only code allowed to wire concrete adapters to ports: `cli/` and
  `orchestration/` ([ADR 0001](decisions/0001-hexagonal-architecture.md)).
