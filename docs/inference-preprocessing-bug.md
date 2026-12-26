# The inference preprocessing bug

> **Status:** Historical · a post-mortem, kept for the record. The fix is in
> the code, and the notes below say what changed afterwards.

> **Update (2026-09 audit).** Two things below have moved on since this was
> written. (1) The HU window `[-1000, 2000]` used as the "correct" reference
> here was itself a second bug: `rho_map` holds mass density in g/cm³, so that
> window mapped every voxel into `[0.333, 0.334]` — a constant channel. The
> window is now `[0, 2.7]` (`configs/hydra/base.yaml`) and the dataset check
> `norm_window_collapsed` fails a run that repeats the mistake. Models trained
> before that fix were effectively single-channel. (2) The `nonzero_zscore`
> normalization mode was removed entirely (its inverse needed the target's own
> statistics); only `global_percentile` and `none` remain.

**Status:** fixed. Every prediction NPZ written by `spectro infer` or
`spectro salience` before the fix is invalid and must be regenerated.

## Symptom

Dosimetry on a patient produced predicted time-activity curves that were flat,
or rising, over 24 → 168 h. Activity from a 177Lu-labelled tracer must decay:
its effective half-life combines physical decay with biological clearance, so it
cannot exceed the 159.5 h physical half-life, and it certainly cannot increase.

Predicted activity concentration, Bq/mL, at 24 / 48 / 72 / 168 h:

```
lesion_1     prediction  185.77  137.64   90.17   26.41    -85.8%   <- decays
lesion_2     prediction   27.31   30.11   28.01   27.88    +2.1%
lesion_3     prediction   25.19   25.95   25.68   25.73    +2.2%
L4_marrow    prediction   26.62   26.84   26.95   27.03    +1.5%
L4_marrow    input        39.94   28.30   20.80    6.87   -82.8%
L4_marrow    true         23.00   10.00    5.00    2.00   -91.3%
```

Every ROI except the hottest lesion sat at a constant ~26 Bq/mL for six days.
At 168 h the model predicted 27.0 Bq/mL against a truth of 2.0.

The same model had reported healthy evaluation metrics: lesion recovery
coefficient improving from 0.368 (input) to 0.604 (output).

## Why it was not a model problem

Recovery coefficient (ROI activity ÷ true) computed from the prediction NPZs:

```
roi          src          24h       48h       72h      168h
lesion_1     input      0.363     0.405     0.428     0.422
lesion_1     prediction 0.270     0.240     0.214     0.175
lesion_2     input      0.128     0.162     0.218     0.110
lesion_2     prediction 0.040     0.052     0.066     0.184
lesion_3     input      0.188     0.194     0.209     0.171
lesion_3     prediction 0.036     0.045     0.061     0.170
```

Two facts localize the fault:

1. **Input RC 0.363 matches the evaluation cohort's input mean of 0.368.** The
   input data reaching the ROI extraction was in the right regime — correct
   units, correct scale. The fault is downstream of the input.
2. **The prediction makes recovery worse on every lesion at every timepoint**,
   including the easiest one. Evaluation measured 0.368 → 0.604; inference
   delivered 0.363 → 0.270. Not a hard-extrapolation problem at 168 h, and not
   input domain shift.

That is the signature of a train/inference preprocessing mismatch.

## Root cause

`model_input_keys` is two channels (`configs/hydra/data/{cluster,nuk}.yaml`):

```yaml
model_input_keys:
  - recon_act_conc
  - rho_map
```

and `configs/hydra/base.yaml` enables CT-range normalization for the second:

```yaml
input_normalization:
  method: global_percentile
  ct:
    enabled: true
    key: rho_map
    min_val: -1000.0
    max_val: 2000.0
```

Training and evaluation build their transform chain in
`core/data/transforms.py`. `_append_input_normalization` puts
`ClampNormalizeKeysd` on `rho_map` **first** — mapping it to
`(HU + 1000) / 3000`, clamped to `[0, 1]` — and then removes that key from the
list handed to the percentile normalizer. Correspondingly,
`npz_nifti_adapter._percentile_keys()` excludes the CT key, so **`rho_map` never
appears in `normalization_stats.yaml`**. The two exclusions are deliberate and
consistent: the CT channel is normalized by a fixed physical window, not by a
dataset percentile.

`spectro infer` did not use that chain. It carried its own reimplementation in
`application/inference.py::_stack_inputs`:

```python
if key in stats:
    arr = arr / (float(stats[key]) or 1.0)
else:
    is_ct = (config.input_normalization.ct.enabled and key == ...ct.key)
    if stats and not is_ct:
        logger.warning("Key '%s' not found in normalization stats; skipping ...")
if clip:
    arr = np.clip(arr, 0.0, 1.0)
```

`rho_map` is absent from `stats` by design, so it fell to the `else` branch,
was recognized as the CT key — and that recognition was used **only to suppress
the warning**. No clamp was applied. The branch was written on the assumption
that something downstream handled the CT channel. Nothing did. And because this
experiment sets `clip_to_unit_range: false`, not even the clip ran.

What the network actually received on channel 2:

```
   raw HU  train/eval ch2    infer ch2      ratio
    -1000          0.0000      -1000.0        inf
     -500          0.1667       -500.0   -3000.0x
        0          0.3333          0.0       0.0x
     1000          0.6667       1000.0    1500.0x
     2000          1.0000       2000.0    2000.0x
```

Channel 1 was normalized correctly. Channel 2 arrived roughly three orders of
magnitude out of range, with air inverted (trained: 0.333; served: -1000). The
network's response was to collapse toward a near-constant output floor, with
only the strongest channel-1 signal — lesion_1 — partially surviving.

`spectro salience` imports `_stack_inputs` from the same module, so it was
broken identically. Evaluation was never affected: it goes through the shared
pipeline.

## Why it hid for so long

The `is_ct` special case silenced the one signal that would have surfaced it.
Without that branch, every inference run would have logged
`Key 'rho_map' not found in normalization stats; skipping normalization for
this channel.`

More generally: the bug is not the missing clamp, it is that a second
implementation of the preprocessing contract existed at all. `_stack_inputs`
was a partial copy that covered `global_percentile` and `zero_outside_body` and
silently dropped everything else — the CT clamp, and `nonzero_zscore` entirely
(that method's inputs passed through completely unnormalized). Any future
transform added to training would have diverged the same way.

## The fix

`core/data/transforms.py` gained `build_model_input_transforms()`, which builds
the intensity stages from the same helpers `build_train_transforms` and
`build_eval_transforms` use — `_append_input_normalization`,
`MaskOutsideBodyd`, `EnsureTyped`, `BuildModelInputd` — in the same order. The
load / channel-first / RAS stages stay with the caller, because inference
already holds arrays in memory.

`_stack_inputs` now delegates to it. There is one definition of the contract;
adding a normalization step reaches training, evaluation, inference and salience
at once.

Three secondary hardening changes came with it:

- **A missing body mask is now an error.** With `zero_outside_body: true` the
  old code logged a warning and fed the unmasked volume. A model trained
  body-masked must not run unmasked.
- **`_stack_inputs` reads every normalization knob from the config** instead of
  accepting a `clip` argument, so a caller cannot pass preprocessing that
  disagrees with the trained model.
- **Only `global_percentile` and `none` exist** as normalization methods.
  The former per-sample z-score mode has been removed (see the update note at
  the top); `spectro infer` / `spectro salience` refuse anything else rather
  than emit a prediction in a normalised space labelled physical.

### Orientation

`build_eval_transforms` includes `Orientationd(axcodes="RAS")`;
`build_model_input_transforms` does not. This is not a divergence:
`LoadNpzKeysd` wraps every array in a `MetaTensor` with an **identity affine**
precisely so orientation is a pass-through for flat NPZ input. The NIfTI
inference path does its own equivalent via `nib.as_closest_canonical`.

### Tests

- `test_stack_inputs_matches_eval_pipeline` runs one NPZ through
  `build_eval_transforms` and through `_stack_inputs` and asserts the model
  input tensors are bit-identical (`torch.equal`), with and without
  `zero_outside_body`. Any future divergence fails here.
- `test_stack_inputs_applies_ct_clamp_like_training` pins the CT channel
  against `(HU + 1000) / 3000`.
- `test_stack_inputs_without_body_mask_refuses` pins the fail-loud behavior.

## Regenerating affected predictions

Prediction NPZs now carry `inference_preprocessing_version`. Version 1 (the
absent stamp) means the file predates the fix.

**These files cannot be repaired.** `scripts/rescale_inference.py` applies a
scalar correction; this bug was not a scale error. The network ran outside its
trained input range and produced curves with the wrong *shape* in time — flat
where the truth decays by 91%. No post-hoc factor recovers that. Regenerate:

```bash
spectro infer --run <run_dir> --input <timepoint_folder> --output <out_dir>
```

`spectro dosimetry` prints a warning per stale file and continues, so existing
JSON can still be inspected — but nothing derived from a version-1 prediction
should be reported.

## Related: the dosimetry fits these predictions exposed

The flat curves also surfaced genuine bugs in `cli/_dosimetry.py`, fixed
alongside. They were independent of the preprocessing bug and would have
mishandled any non-decaying ROI.

**Unbounded effective half-life.** Least squares answers a non-decaying series
by driving the decay constant to zero, and the analytic integral
`A0 * T_eff / ln2` follows it to infinity — one marrow ROI reported
`T_eff = 1.7e10 h` and `AUC = 7.97e16 Bq*s` alongside `R^2 = -0.0000`. `fit_tac`
now flags any fit with `T_eff > 159.5 h` or `R^2 < 0.5` and returns no
cumulated activity for it; `pct_diff_*` are suppressed too, which had been
reporting values like `+43680393570.7%`. The parameters stay in the JSON so the
failure is inspectable. Clamping `T_eff` to the physical half-life instead was
rejected: it replaces an obviously broken number with a plausible-looking one
(the rising marrow curve clamps to a fit with `R^2 = -1.53`).

**Badly scaled fit.** The fit seeded `A0 = 1e7` Bq against ROI activities of
1e2–1e4 Bq and ran on a time axis in seconds. On some timepoint grids
`curve_fit` stopped on `ftol` far from the optimum: a *noiseless* A0 = 1000 Bq,
T_eff = 53 h series fitted as A0 = 4.6e4 Bq, T_eff = 0.72 h, R² = -2.75. The fit
now runs in hours and seeds `A0` from the first measured point. (This did not
affect the reported patient run, whose 24/48/72/168 h grid happened to converge
correctly — it was latent.)

**Solidity above 1.** `solidity = volume / convex_hull_volume` is bounded by 1
by definition; the JSON contained 2.76. The hull was taken over voxel *centres*
while the volume counted whole voxels, so a solid 3×3×3 cube scored 27/8 =
3.375. The hull now spans voxel corners.

**Shape metrics in index space.** The grid is anisotropic — 2 mm axial, 4.07 mm
in-plane — but sphericity, elongation and surface-to-volume were computed on raw
indices, weighting an 8.15 mm² voxel face the same as a 16.6 mm² one and reading
a sphere as elongated along the fine axis. All shape metrics now work in mm.
`compute_shape_metrics` takes a `spacing` argument in place of the
`voxel_volume_ml` parameter it accepted and never used.
