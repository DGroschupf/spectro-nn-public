# `spectro view`

Open exported inference NPZ files in napari for interactive 3D visualization.

No config compose step required — works directly on any NPZ file or directory.

---

## Synopsis

```
spectro view PATH [OPTIONS]
```

---

## Options

| Option | Default | Description |
|---|---|---|
| `PATH` | *required* | A single `.npz` file or a directory, searched recursively for `.npz` files |
| `--keys TEXT` | auto | Comma-separated NPZ keys to display |
| `--max-files N` | 4 | Max files loaded when PATH is a directory (≥ 1) |

---

## Examples

```bash
# Open a single prediction NPZ
spectro view preds/patient_001_pred.npz

# Open up to 4 files from a directory
spectro view preds/

# Open more files from a directory
spectro view preds/ --max-files 10

# Show only specific keys
spectro view preds/patient_001_pred.npz --keys inference,target

# Show input and prediction side by side
spectro view preds/ --keys recon_noisy_act_conc,inference,target
```

---

## Default Key Display Order

When `--keys` is not specified, keys are displayed in this order:

1. `inference` — model prediction
2. `input` — primary model input (if present)
3. `target` — ground-truth activity
4. `seg` — organ segmentation
5. `body_mask` — body mask
6. Any remaining keys alphabetically

---

## Layer Types

| Key name pattern | napari layer type |
|---|---|
| contains `seg` or `mask` | Labels layer |
| everything else | Image layer |

Labels are rendered with discrete colors; images with colormaps.

---

## Requirements

`napari` must be installed. If not present, the command exits with:
```
RuntimeError: napari is not installed. Install dependencies before visualization.
```

napari is the `viewer` extra (`napari[all]`). The default `uv sync` installs it
through the `dev` group; otherwise:
```bash
uv sync --extra viewer
```

---

## Typical NPZ Keys

Keys written by `spectro infer` and `spectro infer-eval`:

| Key | Description |
|---|---|
| `inference` | Model prediction |
| `inference_denormalized` | Boolean flag for physical-space prediction |
| `inference_target_scale` | Target scale that was applied |
| `inference_preprocessing_version` | Preprocessing version stamp |
| `recon_act_conc` / `recon_noisy_act_conc` | SPECT reconstruction input (from NPZ input) |
| `rho_map` | CT density map in g/mL (from NPZ input) |
| `smi_map` / `true_act_conc` | Ground-truth activity (from NPZ input) |
| `segmentation` | TotalSegmentator organ labels (Labels layer) |
| `segmentation_body` | Body mask (Labels layer) |
| `lesion_maps` | Lesion map: 1/2 = kidneys, ≥ 3 = lesions (Image layer — the name matches neither `seg` nor `mask`) |
| `salience`, `salience_channels` | Written by `spectro salience` |

---

## See Also

- [docs/cli/infer.md](infer.md) — generate NPZ predictions
- [docs/cli/infer-eval.md](infer-eval.md) — generate NPZs + metrics
- [docs/cli/eval-preds.md](eval-preds.md) — compute metrics on saved NPZs
- [docs/cli/salience.md](salience.md) — salience NPZs
