# `spectro infer`

Predict on new data without ground truth. No metrics computed, no labels required.

Three input modes: an NPZ folder, a single NPZ file, or NIfTI files mapped onto
the model's input channels. Config and normalization stats are read from a training
run directory, an explicit config file, or a catalog model alias.

Layers: `cli/app.py::infer` (option parsing, catalog alias resolution) →
`application/inference.run_inference` (load config/stats/model, predict, write)
→ `core/data/transforms.build_model_input_transforms` (the same normalization
chain training uses) and `core/networks/inference.predict_volume`.

---

## Synopsis

```
spectro infer [OPTIONS]
```

Exactly one of `--input` or one or more `--map` options must be provided.

---

## Options

> Updated (2026-09-17): added the count-rescaling options and catalog alias
> resolution for `--model` / `--input`.

| Option | Default | Description |
|---|---|---|
| `--run PATH` | — | Training run directory (reads `checkpoints/config.json` + normalization stats) |
| `--config PATH` | — | Explicit experiment config YAML or JSON (if not using `--run`) |
| `--model PATH` | — | Checkpoint `.pt`, **or a catalog model id/alias** (default: `<run>/checkpoints/best_model.pt`) |
| `--input PATH` | — | NPZ folder (searched recursively) or single `.npz`, **or a registered NPZ alias** |
| `--map key=path` | — | NIfTI mapping (repeatable): `key=path.nii.gz` |
| `--output PATH` | `inference_out` | Output directory (NPZ mode) or `.nii.gz` file (NIfTI mode) |
| `--device` | `auto` | `auto`, `cuda`, `cpu`, or a torch device string such as `cuda:1` |
| `--overlap` | `0.25` | Sliding-window overlap fraction → `evaluation.inference_overlap` |
| `--shifted-window / --no-shifted-window` | on | → `evaluation.use_shifted_window_inference` |
| `--rescale-to-input / --no-rescale-to-input` | config | → `evaluation.renormalize_to_input_counts` |
| `--rescale-scope body\|volume` | config | → `evaluation.renorm_count_scope` |
| `--rescale-in-scope / --no-rescale-in-scope` | config | → `evaluation.renorm_apply_in_scope` |
| `--rescale-feather FLOAT` | config | → `evaluation.renorm_feather_voxels` (needs `--rescale-in-scope`) |
| `--rescale-zero-outside / --no-rescale-zero-outside` | config | → `evaluation.renorm_zero_outside` (needs `--rescale-in-scope`) |

Every inference knob that is not passed keeps the value persisted in the run's
config. Provide either `--run` (preferred) or `--config`; `--run` also loads the
training-time normalization stats.

---

## Input Modes

### NPZ Folder

```bash
spectro infer \
  --run outputs/exp1-unet-l1 \
  --input data/test/ \
  --output preds/
```

Every `*.npz` below `--input` is processed. Output: one `<stem>_pred.npz`
per input file in `--output`.

### Single NPZ

```bash
spectro infer \
  --run outputs/exp1-unet-l1 \
  --input data/test/patient_007.npz \
  --output preds/
```

Output: `preds/patient_007_pred.npz`.

### NIfTI Input

```bash
spectro infer \
  --run outputs/exp1-unet-l1 \
  --map recon_act_conc=spect.nii.gz \
  --map rho_map=ct.nii.gz \
  --output pred.nii.gz
```

One `--map` per key in the run's `data.volumes.input` is required. Output is a
single NIfTI; when `--output` does not end in `.nii`/`.gz` it is treated as a
directory and `pred.nii.gz` is written inside it.

### Catalog aliases

A `--model` value that is not an existing file is resolved as a catalog model
id/alias, and an `--input` value that is not an existing path as a registered
NPZ alias (`spectro db register-npz`). Needs `SPECTRO_WORKSTATION` resolvable
(exit 2 otherwise).

```bash
spectro infer --model exp1-l1 --input patient1_recon1e8 --output preds/
```

Without `--run`/`--config`, the config recorded for that model at registration
is used, and the normalization stats are looked up beside the config and the
checkpoint (and their parents). Each written prediction is registered back in
the catalog as an inference linked to the model (`spectro db list-inferences`).

---

## Examples

```bash
# Basic NPZ folder inference
spectro infer --run outputs/exp1-unet-l1 --input data/test/ --output preds/

# Use a specific checkpoint instead of best_model.pt
spectro infer \
  --run outputs/exp1-unet-l1 \
  --model outputs/exp1-unet-l1/checkpoints/final_model.pt \
  --input data/test/ \
  --output preds/

# NIfTI inference, CPU device
spectro infer \
  --run outputs/exp1-unet-l1 \
  --map recon_act_conc=patient/spect.nii.gz \
  --map rho_map=patient/ct.nii.gz \
  --output patient/pred.nii.gz \
  --device cpu

# Match the input's total counts inside the body, feathered over 3 voxels
spectro infer \
  --run outputs/exp1-unet-l1 \
  --input data/test/ \
  --output preds/ \
  --rescale-to-input --rescale-scope body \
  --rescale-in-scope --rescale-feather 3
```

---

## Config and Stats Loading

When `--run` is provided:
- Config read from `<run>/checkpoints/config.json` (missing → exit 2)
- Normalization stats read from `<run>/normalization_stats.yaml` (or `.json`)

When only `--config` is provided:
- Config read from the given YAML or JSON path
- No stats can be loaded, so the command **refuses** (exit 2) unless the config's
  `input_normalization.method` is `none`. Pass `--run` alongside it.

Normalization method support: only `global_percentile` (the `base.yaml`
default) and `none` can be denormalized back to physical units; any other
method is refused rather than emitting a prediction in normalized space.

`--model` overrides the checkpoint path (loaded with `strict=True`). Without it
`<run>/checkpoints/best_model.pt` is used; if that is missing the command exits
with code 2.

**Body masking.** If the run's config sets `input_normalization.zero_outside_body: true`,
input voxels outside the body mask (`data.volumes.body_mask`) are zeroed after
normalization, exactly as in training. NPZ inputs carry the mask. In NIfTI mode
map it explicitly (`--map segmentation_body=body.nii.gz`); without it the
command refuses instead of feeding the model unmasked input.

---

## NPZ Output Format

Output NPZs contain all arrays from the input file plus:

| Key | Description |
|---|---|
| `inference` | Model prediction in physical units (denormalized with the target scale) |
| `inference_denormalized` | `True` when the target scale was applied |
| `inference_target_scale` | That scale (`global_percentile` only) |
| `inference_preprocessing_version` | `INFERENCE_PREPROCESSING_VERSION` (currently 2); see [../inference-preprocessing-bug.md](../inference-preprocessing-bug.md) |

`recon_act_conc` and `recon_noisy_act_conc` are treated as interchangeable: when
only one is present, the other is added as an alias. Count rescaling, when
enabled, is applied to `inference` after denormalization.

The output layout matches `spectro infer-eval` exports, so downstream tools work
unchanged:

```bash
# Visualize results
spectro view preds/

# Compute metrics post-hoc (requires ground-truth keys in the NPZ)
spectro eval-preds --folder-preds preds/ --output preds/metrics.json
```

---

## NIfTI Output

For `--map` inputs, the affine is taken from the first mapped input channel and
the prediction is written in the same physical space. Count rescaling in NIfTI
mode always uses the whole volume (no body mask is passed).

---

## Device Selection

| Value | Behavior |
|---|---|
| `auto` | CUDA if available, otherwise CPU |
| `cuda` / `cuda:N` | That CUDA device; falls back to CPU with a warning when CUDA is unavailable |
| `cpu` | CPU only |

---

## Full-Volume and Sliding-Window Inference

`evaluation.full_volume_inference` is `true` in `configs/hydra/base.yaml`, so by
default the whole volume goes through the network in **one forward pass** — no
patch seams. `--overlap` and `--shifted-window` only take effect when the run
disabled that, or when the full pass runs out of GPU memory: the fallback is
sliding-window inference at overlap `max(overlap, 0.75)` with the shifted pass
disabled.

On the sliding-window path the window is the run's `cropping.resolved_patch_size`
(a `z_slider` run tiles only along z). The shifted pass runs a second grid
offset by **half the sliding-window step** (`roi · (1 − overlap) / 2`) and
averages both, which cancels the stitching seams; offsetting by half the patch
would land on the base grid at overlap 0.5.

---

## See Also

- [docs/cli/infer-eval.md](infer-eval.md) — inference + metrics when ground truth is available
- [docs/cli/eval-preds.md](eval-preds.md) — re-score saved NPZs post-hoc
- [docs/cli/view.md](view.md) — visualize prediction NPZs in napari
- [docs/cli/db.md](db.md) — `register-npz`, `list-inferences`
