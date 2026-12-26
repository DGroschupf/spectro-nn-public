# `spectro eval-preds`

Re-compute metrics on a folder of saved prediction NPZs. No model is loaded —
this is a fast post-hoc metric pass.

Use this after `spectro infer` (which copies the ground-truth arrays through
into its `<stem>_pred.npz` files) or after `spectro infer-eval` (which already
writes metrics, but you may want to re-score old exports after a metric fix).

Layers: `cli/_evalpreds.py` (progress + printed summary) →
`application/eval_preds.py` (workflow) → `io/eval_preds_npz.py` (NPZ reading,
key aliases), `core/metrics/prediction_metrics.py` (formulas, shared with
the evaluator's `core/metrics/metrics.py`) and `core/metrics/objective.py` (the
search objective's terms — the same calls the evaluator makes).

---

## Synopsis

```
spectro eval-preds [PRESET] [OVERRIDES...] [--config PATH] --folder-preds PATH --output PATH [--cnr-dilation-radius N] [--workers N] [--no-input-cache]
```

A preset / overrides (same syntax as `spectro train`) are optional. When
given, the config is composed only to read `data.volumes.target`,
`data.volumes.input[0]` and `optimization.objective_weights`: the archives are
scored against the ground truth the run trained on, and the objective's lesion
parameters (`lesion_min_voxels`, the size weight, the degenerate penalty) are
the run's. `--config <run>/checkpoints/config.json` reads the same three things
from a trained run instead of a preset — what the UI's Evaluate page passes for
a catalog model (not combinable with a preset / overrides). Without either, the
keys are guessed from the alias lists below and the objective parameters are
the schema defaults.

---

## Options

> Updated (2026-09-17): `--smi-kidney-range` / `--smi-lesion-range` were removed
> with the SMI-range metrics; kidney and lesion regions come from `lesion_map`.

| Option | Default | Description |
|---|---|---|
| `PRESET` / `OVERRIDES` | none | Compose a config to pin the target and input keys; a bad override exits 2 |
| `--config PATH` | none | A run's `checkpoints/config.json` (or a YAML/JSON config) to take the keys and objective weights from; with a preset / overrides as well it exits 2 |
| `--folder-preds PATH` | *required* | Directory of prediction NPZs, searched recursively |
| `--output PATH` | *required* | Path of the flat metrics JSON (see [Output files](#output-files)) |
| `--cnr-dilation-radius N` | `2` | Dilation radius in voxels for the `cnr_map_*_dilation` ring (≥ 1) |
| `--workers N` | `1` | Score archives in N processes, ~3 GB RAM each; `0` = auto (half the cores, capped by free memory). Each process gets `cores / N` torch threads unless `OMP_NUM_THREADS` is set. The payload is the same for any N, in file order (float32 sums may differ in the last bit) |
| `--input-cache` / `--no-input-cache` | on | Reuse the `input_*` baseline from an earlier run on the same test files — see [Speed](#speed) |

---

## Examples

```bash
# Basic — all defaults
spectro eval-preds \
  --folder-preds preds/ \
  --output preds/metrics.json

# Larger dilation ring for the CNR-dilation metrics
spectro eval-preds \
  --folder-preds preds/ \
  --output rescore.json \
  --cnr-dilation-radius 5

# Re-score an infer-eval export
spectro eval-preds \
  --folder-preds outputs/exp1/checkpoints/evaluation/test/ \
  --output outputs/exp1/rescore_metrics.json

# Score against the run's own target (here smi_map), not the alias guess
spectro eval-preds exp1_swinfir_v8bloss \
  --folder-preds outputs/exp1-swinfir-v8bloss-e150/checkpoints/evaluation/test/ \
  --output outputs/exp1-swinfir-v8bloss-e150/rescore_metrics.json
```

---

## NPZ keys

With a preset / overrides, target and input are read from exactly the
`data.volumes` keys (a missing target fails the archive). Otherwise every key
is resolved by alias (`io/eval_preds_npz.py`), first match wins:

| Volume | Accepted keys | Required |
|---|---|---|
| prediction | `inference`, `pred` | **yes** |
| target | `target`, `true_act_conc`, `smi_map`, `true` | **yes** |
| segmentation | `segmentation`, `seg` | **yes** |
| body mask | `segmentation_body`, `body_mask` | **yes** |
| lesion map | `lesion_maps`, `lesion_map` | no — without it every kidney/lesion region metric is absent |
| input baseline | `recon_noisy_act_conc`, `input` | no — enables the `input_*` metrics |

The alias guess picks `true_act_conc` over `smi_map` when an archive carries
both. A `smi_map`-trained run (the nuk/cluster default) then gets scored
against the wrong ground truth, so pass the preset.

A missing required key fails that archive (recorded in `errors`), not the run.

**Body mask.** The prediction is set to zero outside the body mask before any
metric, as `predict_volume` does at inference since 2026-09-24 — archives
exported before that are scored as if they had been masked. The source maps
hold no activity outside the body, so `background_leakage` is then 0 and the
objective's `background` term drops out.

**Scale.** When `inference_denormalized` is false or absent and
`inference_target_scale` is present, that scale is applied to prediction,
target and input before any metric — the evaluator's physical-space
denormalization.

**Stale exports.** An archive whose `inference_preprocessing_version` is older
than the current `INFERENCE_PREPROCESSING_VERSION` (2) prints a warning, and
each sample records its `preprocessing_version` (see
[../inference-preprocessing-bug.md](../inference-preprocessing-bug.md)).

---

## Metrics Computed

Formulas are in [../evaluation_metrics.md](../evaluation_metrics.md). Flat keys
map onto the evaluator's nested `organ_metrics` groups.

**Always:**

| Key | Definition |
|---|---|
| `ssim` | SSIM over the full volume |
| `ssim_body` | Mean SSIM map inside the body mask |
| `vaa` | Voxel Activity Agreement at 5 % tolerance (body voxels with \|target\| > 1e-8) |
| `nmae_body` | Normalized MAE inside the body |
| `nmae_global` | Normalized MAE over the whole volume (charged by `objective_weights.global_nmae`) |
| `background_leakage` | Mean \|pred\| outside the body / mean \|target\| inside |
| `gaussblurred_gradient` | L1 of blurred forward-difference gradients |
| `pearson_body`, `ccc_body`, `wasserstein_body` | Uptake agreement over body voxels (reporting only) |
| `rc_global`, `rc_body` | Recovery coefficient, whole volume / body |
| `rc_body_voxel`, `rc_body_hotcore` | Peak-sensitive body RC |
| `rc_kidney`, `rc_bone` | RC over TotalSegmentator kidney (2, 3) / bone labels |
| `cnr_kidney_seg` | CNR of the TotalSegmentator kidney mask against body background |

**When a lesion map is present** (label 1/2 = left/right kidney, ≥ 3 = lesions):

| Key | Definition |
|---|---|
| `cnr_map_kidney`, `cnr_map_kidney_dilation` | Kidney CNR; ring-exclusion variant |
| `rc_map_kidney`, `rc_map_kidney_voxel`, `rc_map_kidney_hotcore` | Kidney RC, voxel RC, hot-core RC |
| `nmae_map_kidney` | Kidney NMAE |
| `cnr_match_kidney` | \|CNR(pred) − CNR(target)\| |
| `contrast_kidney`, `contrast_recovery_kidney` | Region/background ratio; pred over target |
| `cnr_map_lesion`, `cnr_map_lesion_dilation`, `rc_map_lesion`, `rc_map_lesion_voxel`, `rc_map_lesion_hotcore`, `nmae_map_lesion`, `cnr_match_lesion`, `contrast_lesion`, `contrast_recovery_lesion` | Same set over all lesion labels pooled (`nan` when the case has no lesion) |
| `false_hotspot` | Overshoot in body voxels outside lesions |
| `overshoot_other` | Overshoot where the lesion map is 0 (kidneys excluded) — the objective's `false_positive` term; `other.overshoot` in the evaluator format |
| `lesion_each_rc_absdev_wsum`, `lesion_each_weight_sum`, `lesion_each_n`, `lesion_each_n_degenerate`, `lesion_each_n_excluded` | The objective's per-lesion term for this case: numerator and denominator of the size-weighted mean `\|1 − RC\|` (`core.metrics.objective.lesion_each_case_sums`), and the lesion counts; the `lesion_each` block in the evaluator format. A subset re-scores as `sum(wsum) / sum(weight_sum)`. Present without a lesion map too (all zero). |
| `cnr_map_combined` | Mean of kidney and lesion CNR |
| `dice_kidney`, `dice_lesion` | Per-region Dice, each excluding the other region (`nan` when absent) |
| `dice_map`, `dice` | Dice over the kidney ∪ lesion union (`dice` mirrors `dice_map`) |
| `kidney_left_rc_lesionmap`, `kidney_left_nmae_map`, `kidney_right_…` | Per-kidney RC and NMAE |
| `lesion_<i>_rc_lesionmap`, `lesion_<i>_nmae_map`, `lesion_<i>_cnr_map`, `lesion_<i>_volume_ml`, `lesion_<i>_*_smaller_{1.0,5.0,10.0}ml` | Per-lesion block |

Every metric is also computed on the input baseline, prefixed `input_`, when an
input key is present (e.g. `input_nmae_body`, `input_rc_map_kidney`).

Note: `spectro eval-preds` uses a fixed VAA tolerance of 0.05 and the default
Dice parameters (threshold 0.4, window 8); the evaluator reads them from
`evaluation.*`.

---

## Output files

Three files are written:

| File | Content |
|---|---|
| `--output` | Flat payload: `n_samples`, `n_errors`, `errors`, `aggregated` (`{metric: {mean, std, n}}`, NaN excluded), `per_sample`, `objective_terms` / `input_objective_terms` (below) and the `objective_params` they were scored with |
| `metrics.json` | Evaluator-format metrics (`application/eval_preds_format.py`), readable by the UI's Compare page. Carries `objective_terms` and `input_objective_terms` — the search objective's cohort terms, aggregated by `core.metrics.objective.aggregate_objective_terms` exactly as in the evaluator's `metrics.json` — and `organ_metrics.lesion_each` as the cohort block (the ratio of sums, not a mean of per-case numerators) |
| `per_sample_metrics.json` | Evaluator-format per-sample records, with the `other` and `lesion_each` blocks the evaluator writes per case |

The evaluator-format pair is written beside `--output` when its name is
`metrics.json` (then `--output` itself holds the evaluator format), otherwise
into `<output parent>/<output stem>_evaluator_format/`, so an existing
evaluator `metrics.json` in the same directory is never overwritten.

---

## Progress Output

One line per archive (through `tqdm.write` when tqdm is installed):

```
[1/42] patient_001_pred.npz  nmae_body=0.0791  rc_map_kidney=0.9512  rc_map_lesion=nan  cnr_map_kidney=1.2341  cnr_map_lesion=nan
```

Then the aggregate summary over the metrics listed in
`cli/_evalpreds._SUMMARY_METRICS`:

```
Aggregate summary:
  ssim                     0.9123 ± 0.0234  (n=42)
  nmae_body                0.0842 ± 0.0123  (n=42)
  ...
```

---

## Speed

A full-size archive (213 × 204 × 204, ~40 lesions) scores in about 5 s on one
CPU process — 11 s before 2026-09-22. What made the difference, all without
changing a single number:

- **Masks once per archive.** Every mask the metrics read (kidney and lesion
  regions, their CNR rings, the uniform background, the Dice windows) depends
  on the ground truth only, so it is built once and shared by the prediction
  and the `input_*` baseline (`core/metrics/prediction_metrics.sample_regions`).
- **Dilation on the mask's box.** `dilate_mask` pools only the mask's
  bounding box grown by the radius, `uniform_background_mask` only the body's —
  a kidney mask costs 60× less than the whole volume.
- **Workers.** `max_pool3d` and much of the rest run on one core, so
  `--workers` scales across archives. Each process gets its share of the
  cores (`cores / N` torch threads). Before 2026-09-24 every process kept
  torch's default pool — as wide as the machine — so N processes started
  N × cores threads; the suite is a thousand small reductions, each of which
  synchronises its whole thread team, and on a many-core host shared with
  other jobs a 5 s archive took 3–5 minutes. `OMP_NUM_THREADS`, when set,
  still wins (the SLURM script pins 2).
- **Input baseline cache.** The `input_*` metrics score the model's input,
  not its output: identical for every model on the same test files. They are
  cached in `$SPECTRO_HOME/cache/eval_preds_input/`, one JSON per archive,
  keyed on the bytes of every array they read, the CNR radius and a
  fingerprint of `spectro_nn/core` plus the torch / numpy / scipy /
  scikit-image versions — any change there is a miss, never a stale number.
  Delete the directory to reclaim the space.

The largest remaining cost is the per-lesion block: each lesion's RC, NMAE and
CNR still sweep the full volume.

---

## Exit Codes

| Code | Meaning |
|---|---|
| 0 | Every archive evaluated |
| 1 | No archive evaluated, **or** at least one archive failed — the files are still written, but a partial cohort must not look complete |
| 2 | Folder missing, no NPZ found, or invalid input |

---

## See Also

- [docs/evaluation_metrics.md](../evaluation_metrics.md) — metric definitions
- [docs/cli/infer-eval.md](infer-eval.md) — inference + metrics in one step
- [docs/cli/infer.md](infer.md) — prediction only (outputs are eval-preds compatible)
- [docs/cli/view.md](view.md) — visualize prediction NPZs
