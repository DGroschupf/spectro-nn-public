# Evaluation Metrics

> **Status:** Current · **Audience:** anyone reading `metrics.json`, the Compare
> page or a search objective.

> Updated (2026-09-17): rewritten against the current evaluator. The SMI-range
> metrics (`cnr_smi_*`, `rc_smi_kidney/lesion`, `dice_smi`) and their config
> fields (`evaluation.smi_kidney_range`, `smi_lesion_range`, `lesion_labels`) no
> longer exist; kidney and lesion regions come from the multi-label
> `lesion_map`. NMAE is a ratio of means, not a mean of per-voxel ratios. Added
> Pearson / CCC / Wasserstein, contrast recovery, false hotspot, per-region Dice
> and the per-lesion blocks.

Where the numbers come from:

| Layer | Module | Role |
|---|---|---|
| core | `core/metrics/metrics.py` | Every formula below (`compute_*`), pure torch |
| core | `core/labels.py` | `TOTALSEG_KIDNEY_LABELS = (2, 3)`, `TOTALSEG_BONE_LABELS`, `LESION_MAP_KIDNEY_LABELS = (1, 2)`, `LESION_MIN_LABEL = 3` |
| core | `core/metrics/objective.py` | Objective terms (`objective_terms` in `metrics.json`) |
| application | `application/evaluator.py` (`Evaluator`) | Nested organ metrics for `spectro infer-eval` and the post-training val/test pass |
| core | `core/metrics/prediction_metrics.py` | The flat-key twin used by `spectro eval-preds` (see [cli/eval-preds.md](cli/eval-preds.md)) |

All metrics are computed per patient in **physical units** (the prediction and
target are denormalized with the run's `global_percentile` scales first), then
aggregated as mean ± std over patients with NaN values excluded.

---

## Output vs input

Every metric is computed twice per patient:

- **output** — the model prediction;
- **input** — the first model input channel (the uncorrected reconstruction),
  denormalized the same way. When `input_normalization.zero_outside_body` is on,
  the *pre-masking* copy of that channel is scored, so the baseline's background
  leakage and global RC are not artefacts of the blanking.

`delta` is the **paired** per-patient mean of `output − input` over patients
where both values are finite. A patient whose prediction failed therefore
cannot inflate the reported improvement.

Each aggregated organ metric also carries counters: `<metric>_n_valid` (patients
with a number), `<metric>_n_absent` (the VOI is missing in the input as well —
nothing to score) and `<metric>_n_degenerate` (the input scored but the
prediction did not). Ratio-to-1 metrics (`rc`, `rc_voxel`, `rc_hotcore`,
`rc_lesionmap`, `rc_lesionmap_voxel`, `rc_lesionmap_hotcore`,
`contrast_recovery`) additionally get `<metric>_absdev` = mean over patients of
`|1 − value|`, so an overshooting patient cannot cancel an undershooting one.

---

## `metrics.json` layout

Written to `<data.output_dir>/checkpoints/evaluation/<split>/metrics.json`
(`split` = `val` or `test`), next to `per_sample_metrics.json`.

| Key | Content |
|---|---|
| `split` | `val` or `test` |
| `ssim`, `dice`, `vaa` | Headline scalars (`dice` mirrors `organ_metrics.region.dice`) |
| `output_metrics_mean` / `_std` | Scalar metrics of the prediction (`vaa`, `ssim`/`ssim_body` when enabled, `dice`, the SMI set when enabled) |
| `input_metrics_mean` / `_std` | Same for the input baseline |
| `delta_metrics_mean` / `_std` | Paired `output − input` |
| `organ_metrics` | `{group: {metric: {output, output_std, input, input_std, delta}}}` — the groups below |
| `loss_metrics` | Mean loss components over the split |
| `objective_terms` / `input_objective_terms` | Cohort objective terms (`core.metrics.objective.aggregate_objective_terms`) for prediction and input |
| `paths.inference_output_dir` / `paths.per_sample_metrics_path` | Where the prediction NPZs and the per-patient file were written |

`per_sample_metrics.json` is a list of
`{sample_idx, patient_id, output: {group: {...}}, input: {group: {...}}}`.

---

## Scalar metrics (`output_metrics_*`)

| Key | Enabled by | Definition |
|---|---|---|
| `vaa` | `evaluation.compute_vaa` (default `true`) | Voxel Activity Agreement, tolerance `evaluation.vaa_tolerance` (0.05) |
| `ssim` | `evaluation.compute_ssim` (default `false`) | `skimage.metrics.structural_similarity`, `data_range = max(target) − min(target)` |
| `ssim_body` | `evaluation.compute_ssim` | Mean of the full SSIM map inside the body mask |
| `dice` | lesion map present and `evaluation.compute_dice` | Copy of `region.dice` |
| `rc_smi`, `rc_smi_body`, `gaussblurred_gradient_smi` | `smi_map` listed in `data.volumes.passthrough` | RC of the prediction against `smi_map` (over `smi_map > 0`, and over the body), and blurred-gradient agreement against `smi_map`. Not registered otherwise (logged at INFO) |

### VAA — Voxel Activity Agreement

```text
relevant = { v : body[v] > 0  and  |target[v]| > 1e-8 }
VAA      = 100 · |{ v ∈ relevant : |pred[v] − target[v]| / (|target[v]| + 1e-8) < tol }| / |relevant|
```

Percentage in [0, 100], higher is better. `nan` when no voxel is relevant.

---

## Organ groups (`organ_metrics`)

Two label spaces are used, and the key prefix says which one a metric came from:

| Mask source | Labels | Key suffix |
|---|---|---|
| TotalSegmentator `segmentation` (`data.volumes.seg`) | kidney = 2, 3; bone = sacrum 25, vertebrae 26–50, 69–78, skull 91, ribs 92–115, sternum 116, costal cartilages 117 | `*_seg` |
| Multi-label `lesion_map` (`data.volumes.lesion_map`) | 0 = background, 1 = left kidney, 2 = right kidney, ≥ 3 = one lesion each | `*_map`, `rc_lesionmap*` |

When the lesion map is absent every `*_map` / `rc_lesionmap*` / `dice` value is
`nan`. When a patient has no lesion, the `lesion` block is `nan` for that patient.

| Group | Metrics |
|---|---|
| `global` | `rc`, `nmae` (whole volume) |
| `body` | `nmae`, `rc`, `rc_voxel`, `rc_hotcore`, `gaussblurred_gradient`, `pearson`, `ccc`, `wasserstein` |
| `background` | `leakage`, `cov` (needs the lesion map) |
| `kidney` | `rc_seg`, `cnr_seg`; lesion-map: `cnr_map`, `cnr_map_dilation`, `cnr_match`, `rc_lesionmap`, `rc_lesionmap_voxel`, `rc_lesionmap_hotcore`, `nmae_map`, `contrast`, `contrast_recovery`, `dice` |
| `bone` | `rc_seg` |
| `lesion` | the kidney lesion-map set plus `false_hotspot` (all lesion labels pooled) |
| `combined` | `cnr_map`, `cnr_map_dilation` — mean of kidney and lesion |
| `region` | `dice` over the kidney ∪ lesion union (legacy; dominated by the kidneys) |
| `lesion_ring` | `rc` of the peri-lesion ring (the objective's `ring_rc`; `rc_lesion_ring` in `eval-preds`) |
| `kidney_left`, `kidney_right` | `rc_lesionmap`, `nmae_map` |
| `lesion_<i>` | `rc_lesionmap`, `nmae_map`, `cnr_map`, `volume_ml`, plus `rc_lesionmap_smaller_{1.0,5.0,10.0}ml`, `nmae_smaller_…`, `cnr_smaller_…` when the lesion is below that volume |

`volume_ml` uses the shared SPECT grid (`core.dosimetry.grid.VOXEL_VOLUME_ML`,
4 mm isotropic).

---

## Formulas

`m` is the region mask, `bg` its background (`body ∧ ¬m` unless stated), `ε = 1e-8`.

### NMAE — `compute_nmae_body`

```text
NMAE = mean(|pred[m] − target[m]|) / (mean(|target[m]|) + ε)
```

A ratio of two means: every voxel is weighted by its absolute error, so a dim
voxel with a large relative error cannot dominate. `nan` for an empty mask.
Used for `body.nmae` (m = body), `global.nmae` (whole volume) and `nmae_map`.
Lower is better.

### RC — `compute_recovery_coefficient`

```text
RC = mean(pred[m]) / (mean(target[m]) + ε)
```

Ideal 1.0. `nan` for an empty region or `sum(target[m]) < 1e-8`. Blind to peak
loss: a clipped hot core averages away.

### Voxel RC — `compute_voxelwise_rc` (`rc_voxel`, `rc_lesionmap_voxel`)

```text
keep     = { v ∈ m : target[v] > 0.05 · max(target[m]) }
voxel_RC = mean_{v ∈ keep}( pred[v] / (target[v] + ε) )
```

Averages the ratio per voxel, so a capped peak pulls it down directly. Ideal 1.0.
On this cohort the kidney value is dominated by spill-in into the coldest kept
voxels, which is why the objective weights it 0 (see `docs/methods.md` §11.2).

### Hot-core RC — `compute_hotcore_rc` (`rc_hotcore`, `rc_lesionmap_hotcore`)

```text
hot        = { v ∈ m : target[v] ≥ quantile_0.99(target[m]) }
hotcore_RC = mean(pred[hot]) / (mean(target[hot]) + ε)
```

Recovery of the top 1 % of target activity — the number that exposes a
saturating output or `clip_to_unit_range: true` while the region-mean RC still
reads ~1. Ideal 1.0.

### Pearson r — `compute_pearson_region` (`body.pearson`)

```text
r = Σ(p − p̄)(t − t̄) / sqrt( Σ(p − p̄)² · Σ(t − t̄)² )        over body voxels, float64
```

Scale- and offset-blind: a prediction at twice the true activity scores 1.0.
`nan` for an empty mask or a constant volume.

### Lin's CCC — `compute_ccc_region` (`body.ccc`)

```text
CCC = 2 · cov(p, t) / ( var(p) + var(t) + (p̄ − t̄)² )        population moments, float64
```

1 only when prediction equals target voxel for voxel; bias and spread mismatch
pull it down where Pearson stays at 1. The gap between the two is the
calibration error.

### Normalized Wasserstein-1 — `compute_wasserstein_region` (`body.wasserstein`)

```text
W1 = mean( |sort(pred[m]) − sort(target[m])| ) / (mean(|target[m]|) + ε)
```

Compares the uptake *histograms* and ignores voxel placement; reads on the NMAE
scale. Catches a compressed dynamic range a voxel-mean error can average away.
Lower is better.

Pearson, CCC and Wasserstein are reporting-only — none enters the objective.

### Background leakage — `compute_background_leakage` (`background.leakage`)

```text
leakage = mean(|pred[¬body]|) / (mean(|target[body]|) + ε)
```

Ideal 0. `0.0` when there are no out-of-body voxels, `nan` when the in-body
target is ~0.

### Background COV — `compute_background_cov` (`background.cov`)

> Added (2026-09-19): the noise metric introduced in `783e143`.

```text
region = erode(body, m) ∧ ¬dilate(kidneys ∪ lesions, m)     m = 5 voxels (20 mm)
COV    = std(image[region]) / mean(image[region])
```

The simulated ground truth is piecewise constant: every body voxel outside
the kidneys and lesions carries one activity concentration. Over a region that
also keeps clear of their spill-out, any spatial spread of an image is
therefore noise, not anatomy. COV is the noise measurement CNR was standing in
for, without CNR's flaw: it needs no contrast, so smoothing cannot be mistaken
for recovery. It is the same quantity as the NEMA background variability.

- **Region** (`uniform_background_mask`): body voxels at least `m` voxels from
  every labelled structure and from the skin. The margin of 5 voxels (20 mm on
  the 4 mm grid) is about one reconstructed FWHM of ¹⁷⁷Lu SPECT, so spill-out
  has died down before the region starts. Where the field of view cuts through
  the patient, the volume border does not count as skin.
- **Reference-free on purpose.** Score the prediction and the network input
  on the same region, and the ratio of the two COVs is the noise reduction.
  With a constant reference `a` in the region, the error there splits exactly
  into bias and noise: `NRMSE² = (RC − 1)² + (RC · COV)²`.
- Ideal 0. `nan` when the region holds fewer than 100 voxels
  (`BACKGROUND_COV_MIN_VOXELS`), when its mean is not positive, or when there is
  no lesion map.

### False hotspot — `compute_false_hotspot` (`lesion.false_hotspot`)

```text
mask          = body ∧ ¬lesion
false_hotspot = mean(relu(pred − target)[mask]) / (mean(|target[mask]|) + ε)
```

Positive overshoot outside the lesions (kidneys included). The objective's
`false_positive` term uses the same formula over `body ∧ lesion_map == 0`, i.e.
kidneys excluded (`overshoot_other` in `eval-preds`).

### Peri-lesion ring RC — `peri_lesion_ring` + `compute_recovery_coefficient` (`lesion_ring.rc`)

```text
ring    = dilate6(lesion, 3) ∧ ¬lesion ∧ ¬kidney ∧ body
ring_rc = mean(pred[ring]) / mean(target[ring])
```

`dilate6` is three 6-connected dilation steps (`core.filters.cross_dilate3d`),
the same voxels as the dosimetry's `_margin3` marrow ring. The ring's reference
is background tissue, so a lesion's residual spill-out reads as `ring_rc > 1`.
The objective term `ring_rc` is `|1 − ring_rc|` per case. The training loss has
the same ring as `losses.pvc.weight_ring_rc`, per sample `|log ring_rc|`, so a
late, low-activity time point weighs as much as an early one. Absent (`nan`)
when a case has no lesion.

### CNR — `compute_cnr_region` (`cnr_seg`, `cnr_map`)

```text
CNR = |mean(pred[m]) − mean(pred[bg])| / (std(pred[bg]) + ε)
```

`nan` when a region is empty or `std(pred[bg]) < 1e-12`. `cnr_seg` uses the
TotalSegmentator kidney mask; `cnr_map` the lesion-map region.

**`cnr_map_dilation`** keeps the original region as signal but removes a ring
from the background, so partial-volume spill-over does not inflate the noise:

```text
bg_ring = body ∧ ¬dilate(m, evaluation.cnr_dilation_radius)      # separable 3-D max-pool, kernel 2r+1
```

**`cnr_match`** = `|CNR(pred) − CNR(target)|` on the same masks — distance from
the target's own contrast, since raw CNR is gamed by oversmoothing the background.

### Contrast and contrast recovery — `compute_contrast_ratio`, `compute_contrast_recovery`

```text
contrast          = mean(img[m]) / mean(img[bg])
contrast_recovery = contrast(pred) / contrast(target)
```

Noise-blind and invariant to a global rescale. Ideal `contrast_recovery` = 1.0.
`nan` when a region is empty or a background mean / target contrast is ~0.

### Blurred-gradient agreement — `compute_gaussblurred_gradient` (`body.gaussblurred_gradient`)

Both volumes are Gaussian-smoothed (σ = 1 voxel, truncate 2σ), then the mean L1
distance between their forward-difference gradients along z, y, x is returned.
Lower is better; mirrors the `weight_gaussblurred_gradient` loss term.

### Dice — `compute_dice_map` (`kidney.dice`, `lesion.dice`, `region.dice`)

The target region is the lesion-map region itself, not a thresholded copy of
the target. The prediction is binarized with a fixed fraction of its own robust
peak inside that region (the clinical 40 %-of-max VOI rule), and scoring is
confined to a neighbourhood of the region:

```text
peak    = quantile_0.999(pred[m])
window  = dilate(m, evaluation.dice_window_dilation) ∧ body ∧ ¬other_region   # region's own voxels always kept
P       = (pred ≥ evaluation.dice_threshold_fraction · peak) ∧ window
Dice    = (2 |P ∧ m| + 1e-7) / (|P| + |m| + 1e-7)
```

| Parameter | Default |
|---|---|
| `evaluation.dice_threshold_fraction` | 0.4 |
| `evaluation.dice_window_dilation` | 8 voxels (0 = score over the whole body) |

- `kidney.dice` excludes the lesion region from its window and vice versa, so a
  brighter neighbour cannot join the predicted mask. `region.dice` (the union)
  has no exclusion and is dominated by the kidneys — read the per-region values.
- `nan` when the region is absent for a patient (the patient drops out of the
  cohort mean) and when the region is **enclosed** by the excluded region (e.g.
  a lesion inside a kidney): there the metric cannot distinguish a perfect from
  an erased prediction.
- `0.0` when the body mask is empty or the prediction is flat zero inside the
  region.

Why it is built this way (moved from the `compute_dice_map` docstring):

- **The peak is taken inside the region**, not over the body. A body-wide
  percentile lands in background tissue once the region is a small enough
  fraction of the volume, so the threshold would depend on region size.
- **Scoring is confined to a window.** Without it, a locally set threshold is
  applied globally, and every voxel of a *brighter* structure elsewhere joins
  the predicted mask. A dim lesion would then score near zero however well it
  was recovered, only because the kidneys outshine it. The window must still
  be wide enough for spill past the region to count against the prediction.
- **Other regions are excluded from the window.** For a lesion inside a kidney
  without the exclusion, a perfect prediction and one that erased the lesion
  scored bit-identically (0.1309 on an 80³ phantom), and an erased lesion
  scored *higher* on the union than a perfect one.
- **A fixed threshold, not a matched voxel count.** An earlier version matched
  the prediction's hot-voxel count to the region's (`|P| = |m|`). That left Dice
  measuring localisation only: over- and under-recovering the region's extent
  scored the same as getting it right. A fixed threshold keeps both errors
  visible, at the cost of assuming the prediction is on the target's intensity
  scale.

---

## Configuration

| Field | Default | Used by |
|---|---|---|
| `evaluation.compute_ssim` | `false` | `ssim`, `ssim_body` |
| `evaluation.compute_vaa` | `true` | `vaa` |
| `evaluation.vaa_tolerance` | `0.05` | `vaa` |
| `evaluation.compute_dice` | `true` | Mirroring `region.dice` into the flat `dice` scalar (the organ Dice values are computed regardless) |
| `evaluation.dice_threshold_fraction` | `0.4` | Dice |
| `evaluation.dice_window_dilation` | `8` | Dice |
| `evaluation.cnr_dilation_radius` | `2` | `cnr_map_dilation` |
| `data.volumes.lesion_map` | `lesion_maps` (`data=auto`) | every `*_map` metric; `null` disables them |
| `data.volumes.passthrough` | `[]` | add `smi_map` to enable `rc_smi*` |

The objective the Optuna search minimises is built from these metrics; its terms
and weights are documented in [cli/optimize.md](cli/optimize.md#objective-function)
and `docs/methods.md` §11.2.

## Thesis score (Compare page)

The search objective adds every term up with fixed weights, so calibration
trades linearly against recovery (body NMAE alone is about 40 % of it). The
Compare page's **Ranking** tab also shows the score the thesis ranks by:
recovery alone, with body calibration and overshoot held to limits.

```text
R = (mean_c e_c / e_c,in  +  w_K * e_K / e_K,in) / (1 + w_K)
B = mean per-case |1 - body RC|                  limit tau_B = 0.10
W = mean per-case other.overshoot                limit tau_W * W_in, tau_W = 0.5
S = R + P * [ (B / tau_B - 1)+  +  (W / (tau_W * W_in) - 1)+ ],   P = 10
```

`c` runs over the lesion size classes 1–5, 5–10 and ≥ 10 ml of the per-lesion
blocks (`lesion_<n>.rc_lesionmap` by `volume_ml`); `e_c` is the mean
`|1 − RC|` over every lesion of the class, and a lesion without a finite RC
counts 1.0. `e_K` is the mean per-case `|1 − kidney.rc_lesionmap|`, and `_in`
is the same quantity on the run's own uncorrected input, so the input scores
R = 1 (w_K = 0.5). The **ring** version adds `w_ring * e_ring / e_ring,in`
with `e_ring` the mean per-case `|1 − lesion_ring.rc|` (w_ring = 0.5,
denominator `1 + w_K + w_ring`); runs evaluated before the `lesion_ring` block
existed are listed as not scored. A run without `other.overshoot` is scored
with that limit reported as unchecked, never as passed.

**Reference input.** `_in` is the run's own input by default. A run whose
input comes from another reconstruction (the recon arms `nobeta_noblur`,
`beta005_noblur`) is scored against the input most runs share instead: cases
are matched by patient and time point from the case id
(`patient-005_<dataset>-t168`, where `<dataset>` names the reconstruction),
both sides are restricted to the shared cases, and the note beside the score
names the reference and how many of the run's cases were left out. Runs on
another dataset than most are preselected; the reference and the list can be
changed on the page. The overshoot limit then also uses the reference input's
overshoot.

The page stacks S per run from its parts: each lesion size class (its share
of the lesion mean), the kidneys (and the ring), which together make R, then
the penalties for leaving a limit.

The score is an analysis view of finished runs: it does not feed pruning or
checkpoint selection, which use the search objective
([ADR 0004](decisions/0004-one-objective.md)). Tolerances and weights can be
changed on the page; the defaults are the ones the searches were re-scored
with. Code: `spectro_ui/services/thesis_score_service.py`.
