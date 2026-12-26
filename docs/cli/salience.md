# `spectro salience`

Gradient saliency mapping (Simonyan et al., 2013; optional SmoothGrad, Smilkov
et al., 2017) — visualises which input voxels most influence the predicted
activity in a chosen region.

Back-propagates the summed model output over the `--target` region onto the
input; the absolute gradient is the salience. Model, config and stats loading is
shared with `spectro infer` (`application/salience.py` reuses
`application/inference.py`), so a checkpoint that works for `infer` works here.

---

## Synopsis

```
spectro salience [OPTIONS]
```

## Options

| Option | Default | Description |
|---|---|---|
| `--run PATH` | — | Training run dir (config + normalization stats) |
| `--config PATH` | — | Experiment config YAML/JSON (if not using `--run`) |
| `--model PATH` | — | Checkpoint `.pt`, or a catalog model id/alias (like `spectro infer`) |
| `--input PATH` | — | A folder of `.npz` or a single `.npz` (or a registered NPZ alias) |
| `--output PATH` | `salience_out` | Output dir for `*_salience.npz` and `*_salience.png` |
| `--target` | `whole` | Region whose predicted activity is explained: `whole`, `body`, `kidney`, `lesion` |
| `--method` | `vanilla` | `vanilla` or `smoothgrad` (noise-averaged gradient) |
| `--samples INT` | `16` | SmoothGrad samples (ignored for `vanilla`) |
| `--noise FLOAT` | `0.15` | SmoothGrad noise as a fraction of the input range |
| `--also-infer / --no-also-infer` | on | Also store the prediction in the output NPZ |
| `--png / --no-png` | on | Render the slice-montage overlay PNG |
| `--slices INT` | `6` | Number of slices in the montage |
| `--device` | `auto` | `auto`, `cuda`, `cpu` |

Exit code 2 on a missing file, bad value or missing key.

## Examples

```bash
# Whole-volume salience for one NPZ
spectro salience --run outputs/exp1-unet-l1 --input data/test/case01.npz --output sal/

# Explain the predicted kidney activity, noise-averaged (SmoothGrad)
spectro salience --run outputs/exp1-unet-l1 --input data/test/case01.npz --output sal/ \
    --target kidney --method smoothgrad --samples 32

# A catalog model + input alias (like `spectro infer`) — also registers the map
spectro salience --model exp1-l1 --input patient1_recon1e8 --output sal/
```

## Details

`--target` is `whole` | `body` | `kidney` | `lesion` (`body` needs a body mask;
`kidney`/`lesion` need the `lesion_map` array — label 1/2 = kidney, ≥ 3 = lesion).

The forward pass is a single whole-patch call (gradients must flow, so the
no-grad sliding window is bypassed): salience is computed on a
`cropping.resolved_patch_size` window centred on the target region's centroid
and painted back into full-volume coordinates.

Per input, writes to `--output`:
- `<stem>_salience.npz` — source arrays + `salience` (channel-aggregated),
  `salience_channels` (C, D, H, W), `salience_input_volume` (the anatomy the map
  was computed against, under a stable key) and — unless `--no-also-infer` — the
  `inference` prediction. Openable with `spectro view`.
- `<stem>_salience.png` — montage of axial slices with the salience heatmap
  overlaid on the input (`--no-png` to skip, `--slices N` to set the count).

**Catalog.** When `--model` is a catalog alias, every map is registered in the
`salience_maps` table (`spectro db list-salience`), with its overlay PNG, source
NPZ, target and method.

**UI.** Run it from **Run → Inference → Salience** (NiiVue overlay inline);
browse registered maps later on **Analyze → Salience**, which can also adopt maps
produced from a plain checkpoint path.
