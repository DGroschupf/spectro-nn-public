# `spectro dosimetry`

Red-bone-marrow cumulated activity around bone lesions, from a folder of
multi-timepoint SPECT NPZs. No model is loaded and no inference runs — this is a
fast post-hoc pass that only reads NPZ arrays.

The point of the ROI layout is the **partial-volume effect**: a hot lesion
inside a vertebra spills activity into the surrounding marrow. Comparing the
marrow ROI across `input` (PVE-blurred reconstruction), `prediction` (the PVC
network output) and `true` shows how much of that spill the network removed.

Absorbed dose in Gy is implemented but **off by default** — pass `--dose`.

Layers: [`cli/_dosimetry.py`](../../src/spectro_nn/cli/_dosimetry.py) (summary
table, Typer glue) → [`application/dosimetry.py`](../../src/spectro_nn/application/dosimetry.py)
(`compute_dosimetry`: timepoint folder → per-ROI cumulated activity) →
[`core/dosimetry/`](../../src/spectro_nn/core/dosimetry/) (`rois`, `curves`, `grid`,
`radial` — torch-free) and [`io/dosimetry_npz.py`](../../src/spectro_nn/io/dosimetry_npz.py)
(NPZ reading, key aliases). The Streamlit **Run → Patient dosimetry** page runs
this exact command per patient through
[`src/spectro_ui/services/dose_batch.py`](../../src/spectro_ui/services/dose_batch.py) →
[`compute_service.run_dosimetry`](../../src/spectro_ui/services/compute_service.py).

---

## Synopsis

```
spectro dosimetry --folder PATH [--output PATH]
                  [--true-source auto|true_act_conc|smi_map] [--dose | --no-dose]
                  [--real-data] [--voxel-size-mm MM]
```

## Options

| Option | Default | Description |
|---|---|---|
| `--folder PATH` | *required* | Directory with one `.npz` per timepoint |
| `--output PATH` | `None` | Destination JSON; omit to only print the summary table |
| `--true-source STR` | `auto` | Ground-truth array: `auto` (prefers `true_act_conc`, else `smi_map`), `true_act_conc`, or `smi_map` |
| `--dose / --no-dose` | `--no-dose` | Also convert cumulated activity to absorbed dose [Gy] |
| `--real-data` | off | For NPZs without `lesion_map`/`lesion_maps` (real patients, no lesion annotations): kidneys come from TotalSegmentator labels 2/3 in `segmentation`, every lesion-dependent ROI (lesions, per-bone / lesion-bearing marrow) is skipped — only kidneys, whole-body `red_bone_marrow` and the `clean_vertebrae_*` set (every bone counts as lesion-free) remain |
| `--voxel-size-mm FLOAT` | `4.0` | Isotropic grid spacing the NPZs were resampled to (`target_isotropic_spacing_mm` in the sibling pipeline's `co_registration_default.yaml`); sets voxel volume and ROI geometry. Recorded as `voxel_size_mm` in the JSON |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | `FileNotFoundError` (folder missing / no NPZs) or `ValueError` (unparseable filename, missing arrays, < 3 timepoints) |

---

## Process

### 1. Input layout

One NPZ per timepoint in a single folder. The hours post-injection are parsed
**from the filename**, not from any array — regex `(\d+(?:\.\d+)?)h`, case
insensitive:

```text
/data/patient_a/
  patient_4h.npz     -> t = 4.0 h
  patient_24h.npz    -> t = 24.0 h
  patient_48.5h.npz  -> t = 48.5 h
```

A filename without that pattern aborts the whole run with `ValueError` — it is
not skipped. At least **3 timepoints** are required (`_MIN_TIMEPOINTS`): the
time-activity curve is a two-parameter fit, so two points fit it exactly and
$R^2$ says nothing.

### 2. Required NPZ keys

`load_npz` normalizes aliases to canonical names:

| Canonical | Accepted keys (priority order) | Required |
|---|---|---|
| `input` | `recon_act_conc`, `input`, `recon_noiseless_act_conc` | **yes** |
| `lesion_map` | `lesion_maps`, `lesion_map` | **yes**, unless `--real-data` |
| `segmentation` | `segmentation` | no — without it, only lesion and kidney ROIs; **required** with `--real-data` |
| `prediction` | `inference`, `prediction` | no |
| `true` | `true_act_conc`, `smi_map`, `true` (see `--true-source`) | no |

The input order matters: the baseline must be the volume the network actually
saw (`recon_act_conc` is the configured model input); the noiseless
reconstruction is only a fallback. The resolved key is recorded in the JSON.

`lesion_map` is mandatory because it carries both the lesions every marrow ROI
is cut against and the kidney labels (`--real-data` relaxes that, see Options). Prediction archives
older than `INFERENCE_PREPROCESSING_VERSION` print a staleness warning — see
[../inference-preprocessing-bug.md](../inference-preprocessing-bug.md). A pinned `--true-source` that is missing from a timepoint NPZ is an
error (exit 2), not a silent drop; `auto` falls back through the priority order
instead. The key actually used is reported as `true_key` in the JSON. Volumes are
squeezed to 3-D, so a `(1, D, H, W)` ground truth is fine, but a grid that
differs from `lesion_map` is an error.

`prediction` and `true` columns only appear in the output when the key is
present in **every** timepoint — `has_prediction` / `has_true` are computed with
`all(...)` over the datasets.

### 3. ROI construction

Masks are built **from the first timepoint only** and reused for all others —
the anatomy is assumed registered and constant across timepoints.

**Lesions**, from `lesion_map`:

| Label | ROI name | Mask |
|---|---|---|
| `n ≥ 3` | `lesion_{n-2}` | `lesion_map == n` |
| `n ≥ 3` | `lesion_{n-2}_margin3` | `dilate(lesion_map == n, 3)` — lesion **plus** its ring |

The `_margin3` suffix means the opposite here from the marrow ROIs below: a
lesion's sibling *adds* the dilation ring, a marrow sibling *removes* it.

**Kidneys**, from `lesion_map`:

| Label | ROI name |
|---|---|
| `1` | `kidney_left` |
| `2` | `kidney_right` |
| — | `kidneys` — union of whichever sides are present |

A side is emitted only if its label has at least one voxel; `kidneys` exists
whenever one side does. Kidney voxels are not part of `lesion_all`, so they are
never subtracted from a marrow ROI.

With `--real-data` there is no `lesion_map`, and the kidneys come from
TotalSegmentator labels in `segmentation` instead — with the sides swapped
relative to `lesion_map`: `2` is `kidney_right`, `3` is `kidney_left`.

**Marrow**, from `segmentation` (TotalSegmentator). Every marrow bone present
gets one per-bone entry: a bone that overlaps at least one lesion voxel gets a
`vertebrae_*_marrow` pair, a lesion-free bone a `clean_vertebrae_*` mask. The
aggregates cover different things and are deliberately named apart:

| ROI name | Mask |
|---|---|
| `vertebrae_L3_marrow` | `(seg == 29) & ~lesion_all` — spill ring **kept** |
| `vertebrae_L3_marrow_margin3` | `(seg == 29) & ~dilate(lesion_all, 3)` — spill ring **removed** |
| `clean_vertebrae_l4` | `seg == 28` — lesion-free bone, whole; no `_margin3` sibling |
| `all_clean_vertebraes` | `union(every clean_vertebrae_* mask)` |
| `red_bone_marrow_l3` | `union(lesion-bearing bones) & ~lesion_all` |
| `red_bone_marrow_l3_margin3` | same, ring removed |
| `red_bone_marrow` | `union(every marrow bone in seg) & ~lesion_all` |
| `red_bone_marrow_margin3` | same, ring removed |

Clean-bone names use the lower-cased short name (`clean_vertebrae_l4`,
`clean_vertebrae_sacrum`), unlike the per-bone `vertebrae_L3_marrow`. A clean
bone holds no lesion voxel, but the ring of a lesion in the neighbouring bone
can reach into it and is not removed. With `--real-data`, `lesion_all` is empty,
so every bone is clean and `red_bone_marrow_margin3` equals `red_bone_marrow`.

`red_bone_marrow` is the **patient-level** red marrow — the union of every
marrow bone the segmentation holds, lesion-free bones included. It is the ROI
comparable to a single-value-per-patient marrow calculation, and it is built
whether or not any lesion exists.

The lesion-bearing subset lives under its own name, built from the bones it
covers: `red_bone_marrow_l3`, `red_bone_marrow_l4_t12`, `red_bone_marrow_sacrum`
(`vertebrae_` stripped, lower-cased, joined by `_`). The JSON reports both keys
as `whole_marrow_roi` and `lesion_bearing_marrow_roi` so a consumer never has to
reconstruct the name. With exactly one lesion-bearing bone that aggregate equals
that bone's own ROI — kept for a stable, self-describing key.

> Before this split, `red_bone_marrow` *was* the lesion-bearing union. On a
> patient whose only lesion sat in L4 it was a byte-identical copy of
> `vertebrae_L4_marrow` (33 mL) under a name claiming to be the whole marrow.

`lesion_all` is *every* lesion voxel, not just the lesion inside that bone — a
neighbouring lesion spills in as well. The difference between a marrow ROI and
its `_margin3` sibling isolates the activity sitting in the dilation ring, i.e.
the partial-volume contribution. Dilation is 6-connectivity, hand-rolled in
`_dilate_mask`.

`MARROW_BONE_LABELS` is sacrum (25) plus all vertebrae (26–50). Skull, femur and
humerus are excluded — mostly yellow marrow in adults, and the TotalSegmentator
labels cover the whole bone including the shaft. Ribs, sternum, scapula and
clavicle are excluded because they are one to two voxels thick on this grid, so
partial-volume effects would dominate the very quantity being measured.

### 4. Per-timepoint ROI activity

For each ROI mask and each source, sum the masked voxels and scale by the voxel
volume. NPZ arrays hold activity *concentration* in Bq/mL, so this step is what
makes the downstream numbers a real activity in Bq.

### 5. Fit, integrate, write JSON

Per ROI and per source: fit a mono-exponential, integrate it analytically from
injection to infinity, optionally convert to dose. The result dict is written to
`--output` and a summary table is printed to stdout.

---

## Formulas

### Constants

| Symbol | Code constant | Value |
|---|---|---|
| — | `VOXEL_SPACING_MM` | $(4.0,\ 4.0,\ 4.0)\ \text{mm}$ (isotropic, overridable via `--voxel-size-mm`) |
| $V_\text{vox}$ | `VOXEL_VOLUME_ML` | $4.0^3 / 1000 = 0.064\ \text{mL}$ |
| — | `LESION_MARGIN_ITERS` | $3$ dilation steps |
| $T_\text{phys}$ | `LU177_HALFLIFE_HOURS` | $159.5\ \text{h}$ |
| — | `FIT_INITIAL_HALFLIFE_HOURS` | $48\ \text{h}$ (fit seed; $A_0$ is seeded from the first measured point) |
| — | `FIT_MIN_R_SQUARED` | $0.5$ (below this the integral is withheld) |
| $S_\text{ref}$ | `S_VALUE_RED_BONE_MARROW_MGY_MBQ_S` | $1.15 \times 10^{-5}\ \text{mGy}/\text{MBq}/\text{s}$ |
| $m_\text{ref}$ | `REF_MASS_RED_BONE_MARROW_G` | $1170\ \text{g}$ |
| $\rho$ | `TISSUE_DENSITY_G_ML` | $1.04\ \text{g/mL}$ |

### ROI activity at one timepoint

For ROI $r$, source $s \in \{\text{input},\ \text{prediction},\ \text{true}\}$,
timepoint $t_k$, and voxel concentrations $c_s(v, t_k)$ in Bq/mL:

$$
A_{s,r}(t_k) = V_\text{vox} \sum_{v \in r} c_s(v, t_k) \qquad [\text{Bq}]
$$

### Mono-exponential time-activity fit

`scipy.optimize.curve_fit` on the measured points, with $t$ in **hours**,
$A_0$ seeded from the first measured point, and $T_\text{eff}$ bounded to
$[10^{-3}, \infty)$:

$$
A(t) = A_0 \, e^{-\ln 2 \, t / T_\text{eff}}
$$

$T_\text{eff}$ is the *effective* half-life — physical decay and biological
clearance combined — fitted, not assumed.

Fitting in hours rather than seconds, and seeding $A_0$ from the data rather
than from a fixed $10^7$ Bq, keeps the least-squares problem well scaled. With
the old seeding a *noiseless* $A_0 = 1000\ \text{Bq}$, $T_\text{eff} = 53\
\text{h}$ series could converge to $A_0 = 4.6\times10^{4}\ \text{Bq}$,
$T_\text{eff} = 0.72\ \text{h}$, $R^2 = -2.75$.

A `RuntimeError`/`ValueError` from `curve_fit`, or a non-finite input, sets
`fit_failed_{source}` and leaves every fit output `null` for that ROI and
source.

### Fit reliability

An effective half-life cannot exceed the physical one: biological clearance only
shortens it. A fit is flagged `fit_unreliable_{source}` with a
`fit_unreliable_reason_{source}`, checked **in this order**:

1. $T_\text{eff}$ non-finite or non-positive → `non_finite_half_life`
2. $R^2 < 0.5$ → `poor_fit`
3. $T_\text{eff} > T_\text{phys}$ → `half_life_exceeds_physical`

$R^2$ comes first because a flat series trips both 2 and 3, and "the model does
not describe this curve" is the diagnosis worth reporting. A marrow prediction
with $R^2 = -6\times10^{-7}$ — a fit to a *constant* — used to be reported as
`half_life_exceeds_physical`, which reads as a merely slow decay.
`half_life_exceeds_physical` now means what it says: the curve *is* well
described by a mono-exponential, it just decays more slowly than 177Lu can.

A flagged fit keeps its $A_0$, $T_\text{eff}$ and $R^2$ in the output — the
failure stays inspectable — but `cumulated_activity_{source}`,
`dose_gy_{source}` and every `pct_diff_*` that depends on it are `null`. The
**hybrid** cumulated activity below is not suppressed, so a flagged ROI is not
left without a number.

This matters because least squares answers a flat or rising series by driving
the decay constant toward zero, and $\tilde{A} = A_0 T_\text{eff} / \ln 2$
follows it. One marrow ROI reported $T_\text{eff} = 1.7\times10^{10}\
\text{h}$ and $\tilde{A} = 8\times10^{16}\ \text{Bq}\cdot\text{s}$
alongside $R^2 = -0.0000$, which propagated into a `pct_diff` of
$+4.4\times10^{10}\ \%$.

$T_\text{eff}$ is deliberately *not* clamped to $T_\text{phys}$: clamping
replaces an obviously broken number with a plausible-looking one. The rising
marrow curve above clamps to a fit with $R^2 = -1.53$.

### Goodness of fit

$$
R^2 = 1 - \frac{\sum_k (A(t_k) - \hat{A}(t_k))^2}{\sum_k (A(t_k) - \bar{A})^2}
$$

`null` when the denominator is zero (a perfectly flat measured curve).

### Cumulated activity

The fitted curve integrated from injection to infinity — including the
pre-first-scan window, which assumes instantaneous uptake at $t = 0$:

$$
\tilde{A} = \int_0^\infty A_0 e^{-\ln 2\, t / T_\text{eff}}\, dt
          = \frac{A_0\, T_\text{eff}}{\ln 2}
\qquad [\text{Bq}\cdot\text{s}]
$$

Reported as `cumulated_activity_{input|prediction|true}`, and `null` whenever the
fit is flagged.

### Hybrid cumulated activity

Always reported alongside the fitted one, and **never suppressed**. Three pieces
— the standard construction for curves too flat or too noisy to fit:

$$
\tilde{A}_\text{hyb} =
\underbrace{A(t_1)\, t_1}_{0 \to t_1,\ \text{plateau}}
+ \underbrace{\int_{t_1}^{t_N} A(t)\, dt}_{\text{trapezoid over the data}}
+ \underbrace{\frac{A(t_N)\, T_\text{tail}}{\ln 2}}_{t_N \to \infty}
\qquad [\text{Bq}\cdot\text{s}]
$$

$$
T_\text{tail} =
\begin{cases}
T_\text{eff} & 0 < T_\text{eff} \le T_\text{phys} \quad (\texttt{fitted}) \\
T_\text{phys} & \text{otherwise} \quad (\texttt{physical})
\end{cases}
$$

The head is a plateau, not a back-extrapolated exponential: no scan covers the
uptake phase, and extrapolating backwards through it is exactly what diverges on
a non-decaying series. The tail half-life is capped at the physical one, which is
the slowest a real 177Lu curve can decay — so a `physical` tail is an upper
bound, not a blow-up. Negative activities (a reconstruction can produce them) are
clipped to zero.

Reported as `cumulated_activity_hybrid_{source}`, with
`hybrid_tail_half_life_hours_{source}` and `hybrid_tail_source_{source}`
(`fitted` / `physical`) so the tail assumption is always visible. Percent
differences on this flavour carry a `_hybrid` suffix; with `--dose` there is a
matching `dose_gy_hybrid_{source}`.

On a curve the mono-exponential describes, the two integrals agree to a few
percent — the trapezoid over-estimates a convex decay between samples, and the
plateau is flat where the true curve still falls. Where they disagree strongly,
the fit is the thing to distrust.

### Absorbed dose — only with `--dose`

ROI mass at soft-tissue density, and the reference red-bone-marrow S-value
rescaled to it:

$$
m_r = N_\text{vox}\, V_\text{vox}\, \rho
\qquad
S_r = 10^{-9}\, S_\text{ref} \frac{m_\text{ref}}{m_r}
\qquad
D = S_r \cdot \tilde{A} \quad [\text{Gy}]
$$

The $10^{-9}$ carries $\text{mGy}/\text{MBq}/\text{s} \times \text{Bq}\cdot\text{s}$
into Gy ($10^{-3}$ for mGy→Gy, $10^{-6}$ for Bq→MBq). `s_value_gy_per_bq_s` is
`null` for an empty ROI.

### ROI volume

$$
V_r\ [\text{mL}] = N_\text{vox} \cdot V_\text{vox}
\qquad \text{(rounded to 2 decimals)}
$$

### Percent differences

`_pct(val, ref)` — `None` when `ref` is 0 or either side is `null`:

$$
\Delta\% = \frac{x - x_\text{ref}}{x_\text{ref}} \cdot 100
$$

Emitted as `pct_diff_prediction_vs_input`, `pct_diff_input_vs_true`,
`pct_diff_prediction_vs_true`, computed on the **cumulated activities**, not on
per-timepoint values. The same three with a `_hybrid` suffix are computed on the
hybrid cumulated activities, and survive a flagged fit.

### Shape complexity metrics

Computed on the first-timepoint masks (`compute_shape_metrics`), **in physical
space**. The grid is anisotropic (2 mm axial vs 4.07 mm in-plane), so every one
of these is distorted if measured on raw voxel indices: a sphere reads as
elongated along the fine axis, and the three voxel-face orientations
($8.15\ \text{mm}^2$ vs $16.6\ \text{mm}^2$) get summed as if equal.

$V = N \cdot V_\text{vox}$ in mm³. $A$ is the exposed voxel-face area in mm²
(`_surface_area_mm2`: for each True voxel, sum the areas of face neighbours that
are False or out of bounds, each weighted by that face's orientation).

**Sphericity** — 1.0 for a perfect sphere, requires $A > 0$. Face counting
overestimates the area of curved surfaces, so a digitized sphere scores below 1
(≈0.68 at $r = 6$ voxels):

$$
\Psi = \frac{\pi^{1/3}\,(6V)^{2/3}}{A}
$$

**Surface-to-volume ratio** — mm⁻¹:

$$
\text{S/V} = \frac{A}{V}
$$

**Solidity** — $V_\text{hull}$ from `scipy.spatial.ConvexHull` over the eight
physical **corners** of every voxel (`_voxel_corner_coords`); `None` on
degenerate (coplanar) geometry:

$$
S = \frac{V}{V_\text{hull}} \in (0, 1]
$$

Hulling voxel *centres* instead under-counts the occupied region by half a voxel
per side, which lets $S$ exceed the 1 it is bounded by — a solid $3\times3\times3$
cube scored $27/8 = 3.375$, and the error grows as $(1 + 1/n)^3$, so it was worst
on exactly the small lesions the metric matters for.

**Elongation** — $\lambda_i$ are the eigenvalues of the covariance matrix of the
centred voxel coordinates in mm; 0 = isotropic, $\to 1$ = highly elongated:

$$
E = 1 - \sqrt{\frac{\lambda_\min}{\lambda_\max}}
$$

Guards: all metrics `None` when $N < 2$; solidity additionally requires
$N \geq 4$. Values are rounded to 4 decimals.

---

## Output JSON format

```json
{
  "timepoints_hours": [4.0, 24.0, 48.0],
  "source_folder": "/data/patient_a",
  "timepoint_files": [
    { "hours": 4.0, "filename": "patient_4h.npz" },
    { "hours": 24.0, "filename": "patient_24h.npz" },
    { "hours": 48.0, "filename": "patient_48h.npz" }
  ],
  "true_source": "auto",
  "true_key": "true_act_conc",
  "has_prediction": true,
  "has_true": true,
  "marrow_bone_labels": [25, 26, "...", 50],
  "marrow_bones": ["sacrum", "vertebrae_L5", "vertebrae_L3", "vertebrae_L2"],
  "lesion_bearing_bones": ["vertebrae_L3", "vertebrae_L2"],
  "whole_marrow_roi": "red_bone_marrow",
  "lesion_bearing_marrow_roi": "red_bone_marrow_l3_l2",
  "lesion_margin_iters": 3,
  "dose_enabled": false,
  "rois": {
    "vertebrae_L3_marrow": {
      "n_voxels": 485.0,
      "volume_ml": 16.09,
      "timepoints": [
        { "timepoint_hours": 4.0, "input": 2.02e5, "n_voxels": 485.0,
          "prediction": 1.77e5, "true": 1.52e5 }
      ],
      "fit_failed_input": false,
      "fit_unreliable_input": false,
      "fit_unreliable_reason_input": null,
      "a0_bq_input": 213864.35,
      "eff_half_life_hours_input": 55.0,
      "r_squared_input": 0.99999,
      "cumulated_activity_input": 6.1091e10,
      "cumulated_activity_hybrid_input": 6.2043e10,
      "hybrid_tail_half_life_hours_input": 55.0,
      "hybrid_tail_source_input": "fitted",
      "fit_failed_prediction": false,
      "fit_unreliable_prediction": false,
      "fit_unreliable_reason_prediction": null,
      "a0_bq_prediction": 187383.7,
      "eff_half_life_hours_prediction": 55.0,
      "r_squared_prediction": 0.99999,
      "cumulated_activity_prediction": 5.3527e10,
      "fit_failed_true": false,
      "fit_unreliable_true": false,
      "fit_unreliable_reason_true": null,
      "a0_bq_true": 160903.09,
      "eff_half_life_hours_true": 55.0,
      "r_squared_true": 0.99999,
      "cumulated_activity_true": 4.5963e10,
      "pct_diff_prediction_vs_input": -12.38,
      "pct_diff_input_vs_true": 32.92,
      "pct_diff_prediction_vs_true": 16.46,
      "pct_diff_prediction_vs_input_hybrid": -12.41,
      "pct_diff_input_vs_true_hybrid": 32.88,
      "pct_diff_prediction_vs_true_hybrid": 16.41,
      "shape": {
        "sphericity": 0.6412, "surface_to_volume_ratio": 0.4123,
        "solidity": 0.8871, "elongation": 0.5334
      }
    },
    "vertebrae_L3_marrow_margin3": { "...": "same schema, ring removed" },
    "red_bone_marrow_l3_l2": { "...": "same schema, union of lesion-bearing bones" },
    "red_bone_marrow": { "...": "same schema, union of every marrow bone" },
    "clean_vertebrae_sacrum": { "...": "same schema, lesion-free bone" },
    "clean_vertebrae_l5": { "...": "same schema, lesion-free bone" },
    "all_clean_vertebraes": { "...": "same schema, union of clean bones" },
    "lesion_1": { "...": "..." },
    "lesion_1_margin3": { "...": "same schema, lesion plus ring" },
    "kidney_left": { "...": "..." },
    "kidney_right": { "...": "..." },
    "kidneys": { "...": "same schema, union of both sides" }
  }
}
```

With `--dose`, the top level additionally carries `s_value_ref_mgy_mbq_s`,
`ref_mass_g` and `tissue_density_g_ml`, and every ROI gains `mass_g`,
`s_value_gy_per_bq_s`, `dose_gy_{source}` and `dose_gy_hybrid_{source}`.

`source_folder` and `timepoint_files` are what let the frontend's volume viewer
re-locate the NPZs from the JSON alone.

---

## Stdout summary

One row per ROI **and source**, then one percent-difference line per AUC flavour.
`AUC` is the fitted integral (blank when the fit is flagged), `AUC_hyb` the
hybrid one, and `tail` says which half-life the hybrid tail used. The
`Dose (Gy)` / `Dose_hyb (Gy)` columns only appear with `--dose`:

```text
ROI                            Vol (mL) source            A0 (Bq)  T_eff (h)      R^2    AUC (Bq*s)       AUC_hyb tail
--------------------------------------------------------------------------------------------------------------------------
vertebrae_L3_marrow               16.09 input          2.1386e+05      55.00   1.0000    6.1091e+10    6.2043e+10 fitted
                                        prediction     1.8738e+05      55.00   1.0000    5.3527e+10    5.4361e+10 fitted
                                        true           1.6090e+05      55.00   1.0000    4.5963e+10    4.6679e+10 fitted
                                        fit         pred_vs_in=-12.4%  in_vs_true=+32.9%  pred_vs_true=+16.5%
                                        hybrid      pred_vs_in=-12.4%  in_vs_true=+32.9%  pred_vs_true=+16.5%
```

Read that example as: the reconstruction puts 32.9 % too much activity in the
marrow (spill-in from the lesion), and the prediction removes about half of the
excess, landing at +16.5 % against truth.

A flagged source drops out of the `AUC` column and its `fit` percent line, but
keeps its `AUC_hyb` and `hybrid` line — with `tail = physical`, marking the tail
as an upper bound:

```text
red_bone_marrow                    4.78 input          2.4862e+00      55.00   1.0000    7.1020e+05    7.1117e+05 fitted
                                        prediction     2.2344e+00     647.17   1.0000                  2.1343e+06 physical  [unreliable: half_life_exceeds_physical]
                                        true           2.5041e+00      55.00   1.0000    7.1531e+05    7.1629e+05 fitted
                                        fit         in_vs_true=-0.7%
                                        hybrid      pred_vs_in=+200.1%  in_vs_true=-0.7%  pred_vs_true=+198.0%
```

---

## Examples

```bash
# Summary only, no JSON
uv run spectro dosimetry --folder /data/patient_a

# Write JSON next to the NPZs
uv run spectro dosimetry \
  --folder /data/patient_a \
  --output /data/patient_a/dosimetry.json

# Pin the ground truth to smi_map even though true_act_conc exists
uv run spectro dosimetry \
  --folder /data/patient_a \
  --output /data/patient_a/dosimetry_smi.json \
  --true-source smi_map

# Include absorbed dose in Gy
uv run spectro dosimetry \
  --folder /data/patient_a \
  --output /data/patient_a/dosimetry_dose.json \
  --dose
```

---

## Frontend workflow

> Updated (2026-09-17): computing and reading were split. **Run → Patient
> dosimetry** is the only place a dosimetry is computed; **Analyze → Dosimetry
> results** only reads results. See [../frontend.md](../frontend.md#dosimetry-flow).

```bash
spectro ui     # or: uv run streamlit run src/spectro_ui/app.py
```

**Run → Patient dosimetry** (`src/spectro_ui/pages/dose_run.py`):

1. **Stage** the timepoint NPZs of the chosen patients (from catalog
   patient/timepoint provenance, or hand-picked) as symlinks under
   `<root>/<patient>/input`.
2. **Run** inference with a catalog model plus this command per patient, in one
   cancellable background batch (`src/spectro_ui/services/dose_batch.py`). Options
   exposed there map onto `--true-source`, `--dose` and `--real-data`.
3. Each patient lands in `<root>/<patient>/runs/<run id>/dosimetry.json` with a
   `models.json` manifest folded in, and is bookmarked
   (`src/spectro_ui/services/dose_store.py`).

**Analyze → Dosimetry results** (`src/spectro_ui/pages/dosimetry.py`): pick a
bookmarked or discovered result, choose the **Integration method** (Fitted: the
mono-exponential integrated 0→∞, suppressed when the fit is not physically
admissible; Hybrid: measured points plus a capped tail, always finite), then:

| Tab | Content |
|---|---|
| Overview | Cumulated activity per ROI and source, then how the prediction moved it |
| Curves | Measured time–activity points with the fitted exponential |
| Radial profile | Activity against distance from one ROI's surface — see below |
| Fit quality | Fitted $T_\text{eff}$, $R^2$, $A_0$ per ROI and source |
| Regions | Where the activity sits: the marrow spill ring and the lesions themselves |
| Absorbed dose | Only when the run used `--dose`: dose, per-ROI mass and S-value |
| Viewer | NiiVue view of the timepoint NPZs the result was computed from |
| Data | The tables behind every chart, plus a CSV |
| Method | The formulas behind the numbers (`src/spectro_ui/components/dose_method.py`) |

A per-ROI deep-dive lives on **Analyze → Object analyzer**.

### Radial profile tab

Answers a question the per-ROI numbers cannot: *how far out from a lesion does
the prediction still beat the input?* Computed in the frontend directly from the
timepoint NPZs (`src/spectro_ui/services/dose_radial.py` →
`spectro_nn.core.dosimetry.radial`), not from the JSON — so it works on every
result already on disk, and the binning stays interactive.

**Radial coordinate.** Each voxel gets a signed Euclidean distance to the ROI
surface in mm, negative inside and positive outside, with the surface at 0:

$$
sd = \begin{cases} -(\operatorname{edt}(M) - h/2) & \text{inside} \\
\operatorname{edt}(\lnot M) - h/2 & \text{outside} \end{cases}
\qquad
r_\% = 100 \cdot \frac{R_\text{eq} + sd}{R_\text{eq}}
$$

with $h$ the voxel spacing and $R_\text{eq} = (3V/4\pi)^{1/3}$ the radius of the
volume-equivalent sphere. For a spherical ROI this is exactly $r/R$; for any
shape the 100 % contour is the surface and the outside is real millimetres,
which is what spill-out physics acts in. A flat or elongated ROI never reaches
0 % — its `min_radius_pct` is reported instead.

**Dead zone.** No voxel *centre* lies within $h/2$ of the surface, so a band
$\pm 100 \cdot (h/2)/R_\text{eq}$ percent wide around 100 % holds no samples.
The tab reports its width and connects the lines across it. On a 16 mm lesion at
4 mm voxels that band is ±13 %, so 10 % shells leave a visible gap; on a 32 mm
lesion it is ±6 % and none appears.

| Panel | Quantity | Reads as |
|---|---|---|
| Radial activity profile | Mean concentration per shell (Bq/mL) | The PVE/spill signature; unconfounded by shells growing with $r^2$ |
| Cumulated activity enclosed | Running sum of shell activity (Bq) | At 100 %, exactly the ROI activity the TAC fit uses for that timepoint |
| Absolute error against true | $\lvert\text{input}-\text{true}\rvert$ vs $\lvert\text{pred}-\text{true}\rvert$ per shell | Where the lines cross is the reach of the correction |

Controls: ROI (lesions and kidneys only — the `_margin3` and marrow ROIs have no
single surface to measure from), timepoint, a radius range slider that both
zooms the charts and scopes the activity summary below them (set it to 100–130 %
to read the spill ring alone), plus bin width, a minimum-voxels floor that
withholds a shell *mean* without dropping its *sum*, and a toggle that keeps
neighbouring lesions out of the outer shells.

The reported crossover skips shells where both sources already sit within 1 % of
the truth — two sources on background activity are a tie, not a loss.

Note: the per-timepoint percent differences in the *Time–activity curves* tab are
computed in the page from the measured activity values, while the *Raw table*
percentages come from the JSON and are based on cumulated activities. They are
different quantities.

---

## Caveats

- **Voxel size is a constant.** `VOXEL_VOLUME_ML` assumes the 4 mm isotropic
  grid the co-registration pipeline resamples to (override with
  `--voxel-size-mm`). A different reconstruction grid silently invalidates
  `volume_ml`, every activity in Bq, and the dose scale. The evaluator's
  per-lesion `volume_ml` and `*_smaller_{1,5,10}ml` buckets read the same
  constant, so the two stay in step.
- **Uptake is assumed instantaneous.** Integrating the fitted curve from $t = 0$
  extrapolates backwards through the uptake phase, which no measurement covers.
  For a tracer that is still accumulating at the first scan this overestimates
  $\tilde{A}$.
- **A mono-exponential is one compartment.** Lesion and marrow kinetics that need
  a bi-exponential will show it as a low $R^2$ — check the *Fit quality* tab
  before trusting a number.
- **The hybrid integral is not a fix for a broken curve.** It bounds the damage;
  it does not create information. A prediction that does not decay still carries
  its whole late-timepoint activity into the tail, so a `physical` tail on a flat
  curve means "at most this much", not "this much". Read
  `hybrid_tail_source_{source}` before quoting the number.
- **The fit is unweighted.** Least squares on absolute activities is dominated by
  the earliest, largest timepoint; a marrow curve spanning a decade fits its late
  points loosely. Legacy shares this.
- **Whole-marrow ≠ whole patient.** `red_bone_marrow` spans the marrow bones
  *this segmentation holds* — a field of view that stops at the pelvis gives a
  whole-marrow ROI that is only the part that was scanned.
- **Fixed ROIs.** Masks come from the first timepoint; unregistered timepoints
  will bias every downstream number.
- **Marrow ROIs are whole bones.** TotalSegmentator labels the entire vertebra —
  cortical shell, trabecular bone and marrow cavity together — and at 4.07 mm
  voxels the cavity cannot be resolved anyway. `mass_g` therefore counts bone as
  marrow and overestimates the red-marrow mass of those vertebrae by roughly a
  factor of two.
- **Dose is relative, not absolute.** The reference S-value is for the *whole*
  reference red marrow (1170 g). A single lesion-bearing vertebra weighs far
  less, so $S \propto m_\text{ref}/m_r$ makes absolute Gy read high, and the
  1/mass rescale ignores photon escape from small volumes. Input-vs-prediction-vs-true
  *ratios* are unaffected — they share the ROI mass — which is why dose is opt-in
  and the activity numbers are the default deliverable.

---

## See also

- [docs/cli/eval-preds.md](eval-preds.md) — post-hoc metric pass on prediction NPZs
- [docs/cli/infer.md](infer.md) — produces the per-timepoint NPZs
- [docs/cli/view.md](view.md) — inspect NPZ arrays in napari
- [docs/frontend.md](../frontend.md) — Streamlit hub overview
