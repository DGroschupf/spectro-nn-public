# `spectro infer-eval`

Evaluate a trained checkpoint on a dataset split: run inference, compute metrics,
and export prediction NPZs.

This is the **dataset-driven evaluation** command. It requires ground-truth labels
in the NPZ files. For prediction without ground truth use
[`spectro infer`](infer.md).

---

## Synopsis

```
spectro infer-eval [PRESET] [OVERRIDES]... [--dry-run]
```

| Option | Description |
|---|---|
| `--dry-run` | Compose + validate, print the resolved config, run nothing |

A bare first argument is preset sugar (`spectro infer-eval eval_exp1`);
everything else is a Hydra override. At minimum, point to a checkpoint and a
dataset.

---

## Examples

```bash
# Standard evaluation using a named preset
spectro infer-eval +experiment=eval_exp1

# Evaluate on a different data folder
spectro infer-eval +experiment=eval_exp1 \
  data.eval_path=/my/new/test/folder/

# Point to a specific checkpoint
spectro infer-eval +experiment=eval_exp1 \
  evaluation.checkpoint_dir=outputs/exp1/checkpoints \
  evaluation.checkpoint_name=model_epoch_300

# Rescale prediction to match input count sum before metrics
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true

# Count rescaling over full volume instead of body mask
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true \
  evaluation.renorm_count_scope=volume

# Enable SSIM and tighter VAA threshold
spectro infer-eval +experiment=eval_exp1 \
  evaluation.compute_ssim=true \
  evaluation.vaa_tolerance=0.03

# Score against the SMI reference as well (rc_smi, rc_smi_body, gaussblurred_gradient_smi)
spectro infer-eval +experiment=eval_exp1 \
  data.volumes.passthrough=[smi_map]

# Force sliding-window inference instead of the default full-volume pass
spectro infer-eval +experiment=eval_exp1 \
  evaluation.full_volume_inference=false \
  evaluation.inference_overlap=0.5

# Reduce VRAM of the sliding-window path: stage base pass on CPU
spectro infer-eval +experiment=eval_exp1 \
  evaluation.full_volume_inference=false \
  evaluation.cpu_stage_base_prediction_for_shifted_inference=true

# Evaluate on cluster data paths
spectro infer-eval +experiment=eval_exp1 data=cluster
```

---

## What It Does

> Updated (2026-09-17): inference is a single full-volume forward pass by
> default (`evaluation.full_volume_inference: true`); sliding-window is the OOM
> fallback or opt-in.

`ApplicationRunner.run_evaluation` → `orchestration/training_service.TrainingService.evaluate`
→ `application/evaluator.Evaluator`:

1. Composes and validates the config.
2. Resolves the checkpoint (see below) and loads it into `build_model(config.model, ...)`.
3. Loads normalization stats from the run directory.
4. Predicts every sample in `data.eval_path`: one full-volume forward pass
   (`core/networks/inference.predict_volume`); on CUDA OOM it falls back to
   sliding-window inference at overlap `max(inference_overlap, 0.75)` with the
   shifted pass disabled. With `full_volume_inference=false` the sliding-window
   path (plus the optional shifted second pass) is used directly.
5. Denormalizes prediction, target and input baseline to physical space.
6. Optionally rescales to the input count sum (`renormalize_to_input_counts`).
7. Computes metrics for prediction and input, writes `metrics.json` +
   `per_sample_metrics.json` and (with `save_inference_outputs`) the prediction
   NPZs to `data.output_dir/checkpoints/evaluation/<split>/`.

---

## Checkpoint Resolution

Priority order:
1. `evaluation.checkpoint_dir` + `evaluation.checkpoint_name` (explicit)
2. `data.output_dir/checkpoints/best_model.pt` (default)
3. `data.output_dir/checkpoints/final_model.pt`
4. Last `.pt` file found alphabetically in `checkpoint_dir`

```bash
# Explicit — exact file
spectro infer-eval +experiment=eval_exp1 \
  evaluation.checkpoint_dir=outputs/exp1/checkpoints \
  evaluation.checkpoint_name=best_model   # no .pt extension
```

---

## Output Layout

Prediction NPZs are written to:
```
<data.output_dir>/checkpoints/evaluation/<split>/
```

Each NPZ contains the original input arrays plus:

| Key | Description |
|---|---|
| `inference` | Model prediction |
| `inference_denormalized` | `True` when `inference` is in physical units |
| `inference_target_scale` | Target scale that was applied (`global_percentile` only) |
| `inference_preprocessing_version` | `INFERENCE_PREPROCESSING_VERSION` (currently 2) |

`metrics.json` and `per_sample_metrics.json` are written to the same directory.
These files are compatible with `spectro view` and `spectro eval-preds`.

---

## Metrics Reference

> Updated (2026-09-17): the SMI-range metrics (`cnr_smi_*`, `rc_smi_kidney`,
> `dice_smi`) and `evaluation.lesion_labels` / `smi_*_range` no longer exist.

Full definitions and the `metrics.json` layout: [../evaluation_metrics.md](../evaluation_metrics.md).

| Where | Metrics |
|---|---|
| Scalars (`output_metrics_mean`) | `vaa`; `ssim`, `ssim_body` (`compute_ssim=true`); `dice` (mirrors `region.dice`); `rc_smi`, `rc_smi_body`, `gaussblurred_gradient_smi` when `smi_map` is in `data.volumes.passthrough` |
| `organ_metrics.global` / `body` / `background` | `rc`, `nmae`; body `nmae`, `rc`, `rc_voxel`, `rc_hotcore`, `gaussblurred_gradient`, `pearson`, `ccc`, `wasserstein`; `leakage` |
| `organ_metrics.kidney` / `bone` | TotalSegmentator `rc_seg`, `cnr_seg`; bone `rc_seg` |
| `organ_metrics.kidney` / `lesion` / `combined` / `region` | From `lesion_map`: `cnr_map`, `cnr_map_dilation`, `cnr_match`, `rc_lesionmap`, `rc_lesionmap_voxel`, `rc_lesionmap_hotcore`, `nmae_map`, `contrast`, `contrast_recovery`, `dice`; lesion `false_hotspot`; combined CNR; union `dice` |
| `organ_metrics.kidney_left` / `kidney_right` / `lesion_<i>` | Per-kidney and per-lesion RC, NMAE, CNR, `volume_ml` |
| `objective_terms` / `input_objective_terms` | The search objective's terms for prediction and input |

Every metric is reported for the prediction (`output`), the first input channel
(`input`) and their paired difference (`delta`).

---

## Evaluation Config Fields

`evaluation.*` controls checkpoint resolution, inference mode (full volume or
sliding window), count rescaling and which metrics are computed; `spectro
manual` lists every field with its default and description.

---

## Count Rescaling

Multiplies the prediction by `sum(input) / sum(pred)` in physical space before
metric computation and NPZ export. Useful when the network preserves spatial
contrast but not absolute counts.

```bash
# Body mask scope (default — robust to background noise)
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true

# Whole-volume scope
spectro infer-eval +experiment=eval_exp1 \
  evaluation.renormalize_to_input_counts=true \
  evaluation.renorm_count_scope=volume
```

---

## SLURM Shortcut

```bash
sbatch slurm/run_eval.sh eval_exp1
sbatch slurm/run_eval.sh eval_exp1 <checkpoint_dir> <checkpoint_name>
```

---

## See Also

- [docs/cli/infer.md](infer.md) — predict without ground truth
- [docs/cli/eval-preds.md](eval-preds.md) — re-score saved NPZs without a model
- [docs/cli/view.md](view.md) — visualize prediction NPZs
- [docs/hydra.md](../hydra.md) — full Hydra override reference
