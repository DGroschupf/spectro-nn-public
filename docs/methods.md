# Methods — Data loading and network training (`spectro-nn`)

> **Status:** Current, as a snapshot · **Audience:** thesis readers and anyone
> reproducing a result. Written against commit `939b161`. Its line-number
> links point at that state of the code and may have drifted since.

Source material for the *Materials and Methods* chapter. Describes, at the level
of detail needed for reproduction, how a patient volume travels from an `.npz`
archive on disk to a gradient step, how the loss is assembled, how models are
selected, and how the two hyperparameter searches (`search_arch_v7`,
`search_loss_v8`) and the trained reference presets
(`hyper_l1_v4_best_unet_smi_map_body_masked` and its `t96` / timepoint variants)
were configured.

Every statement below is taken from the code as of commit `939b161`
(branch `claude/count-code-lines-repos-w1xay3`, 2026-09-12). Code locations are
given so each claim can be checked.

---

## 1. Overview of the processing chain

```
NPZ archive (one file per patient)
  └─ patient discovery + format detection      adapters/npz_nifti_adapter.py
  └─ start-of-run dataset check                application/data_precheck.py
  └─ global percentile statistics (train only) adapters/npz_nifti_adapter.py
  └─ MONAI transform chain                     core/data/transforms.py
        load → channel-first → RAS → normalise → body-mask → float32
        → patch crop → (augment) → build input channels
  └─ DataLoader (pad_list_data_collate)        application/trainer.py
  └─ UNet3D forward (AMP bfloat16)             core/networks/u_net/unet3d.py
  └─ CompositeLoss = pvc_weight·PVC + dice_weight·SoftDice
                                               core/losses/{composite,pvc,dice}.py
  └─ Adam + OneCycleLR, gradient clipping      application/trainer.py
  └─ full-volume validation every 5 epochs → model selection / pruning
  └─ evaluation in physical units (denormalised) application/evaluator.py
```

Layering follows a strict hexagonal contract (`docs/architecture.md`): pure
tensor math in [core/](../src/spectro_nn/core/), use-case orchestration in
[application/](../src/spectro_nn/application/), I/O in
[adapters/](../src/spectro_nn/adapters/). Configuration is composed with Hydra and
validated against the Pydantic schema in
[experiment.py](../src/spectro_nn/config/experiment.py) *before* any compute
starts.

---

## 2. Data on disk

### 2.1 Layout

Two layouts are auto-detected per split directory
([`_detect_format`](../src/spectro_nn/adapters/npz_nifti_adapter.py#L59)):

1. **Flat per-patient NPZ** (the layout actually used): one `.npz` archive per
   patient, holding every volume as a named member array.
2. Per-patient sub-directory with one file per volume (`input.npz`,
   `target.npz`, …) or NIfTI (`*.nii.gz`).

Detection is an O(1) shortcut — only the first patient/archive is inspected.
Per-patient completeness is the job of the dataset check (§2.4).

A dataset lives at `training_data_root / training_data /{train,val,test}`; the
three split paths are derived by
[`DataConfig._derive_split_paths`](../src/spectro_nn/config/experiment.py#L327), so
an experiment swaps datasets with a single `data.training_data=…` override. With
`data=auto` the machine (cluster / nuk / mac) is detected at compose time by
checking which `training_data_root` exists
([data_locations.py](../src/spectro_nn/config/data_locations.py)).

The dataset used for the searches and the reference runs is

```
pvc_recon_beta_0_05_10iterzpvc_20iterstd_nn_1e8_fa4_narrow_lesion_maps_smi_map_otsu
```

with timepoint-specific siblings `…_t48h`, `…_t72h`, `…_t168h`, and
`…_all_timepoints` (the pooled set used by
`hyper_l1_v4_t96_best_unet_smi_map_body_masked_all_timepoints`).

### 2.2 Volume roles

The pipeline never addresses volumes by their on-disk name. It uses five
canonical **roles** ([core/volume_roles.py](../src/spectro_nn/core/volume_roles.py)):

| Role | Meaning | Disk key (`data=auto`) |
|---|---|---|
| `input` | model input channels, ordered | `[recon_act_conc, rho_map]` |
| `target` | regression target | `smi_map` |
| `seg` | TotalSegmentator organ labels | `segmentation` |
| `body_mask` | binary body mask | `segmentation_body` |
| `lesion_map` | multi-label map: 0 = bg, 1/2 = left/right kidney, ≥ 3 = individual lesions | `lesion_maps` |
| *passthrough* | extra arrays loaded raw, evaluation only | `[]` (presets add `smi_map`) |

The role → disk-key mapping is `data.volumes` (`DatasetSchema`). Roles are
required together: `required_keys()` returns the model inputs plus
`target`, `seg`, `body_mask`, and both the loader and the transform builders
resolve their key set through that one function, so a role cannot reach one and
miss the other.

`len(data.volumes.input)` must equal `model.in_channels`; this is asserted at the
start of [`Trainer.run`](../src/spectro_nn/application/trainer.py#L1988). All
presets discussed here use **two input channels** (reconstructed activity
concentration + density map) and **one output channel**.

**Passthrough keys** are loaded unnormalised under their own name for the
evaluation split only. The `smi_map` presets list `smi_map` as a passthrough
even though it is also the target, so the SMI-anchored metrics
(`rc_smi`, `rc_smi_body`, `gaussblurred_gradient_smi`) stay comparable with the
`true_act_conc` runs.

### 2.3 Reading a member array

[`_load_npz_member`](../src/spectro_nn/adapters/npz_nifti_adapter.py#L255) is
deliberately strict: when an explicit NPZ member name is configured it must
exist (`KeyError` otherwise) — there is no fallback to another member. Reading
"whatever the first member happens to be" was the mechanism by which a wrong
normalisation scale (`rho_map` read as the input's percentile source) once
slipped through. Only in the per-key directory layout (`patient/target.npz`
holding one array) is the `"array"` sentinel or a single-member archive
accepted; several members without an explicit key raise.

Arrays are cast to `float32` on load.

### 2.4 Start-of-run dataset check

The very first statement of `Trainer.run` is
[`_run_dataset_precheck`](../src/spectro_nn/application/trainer.py#L1958) —
before the signal handlers, the overwrite guard, the tracking run, and any
artifact write, so a broken dataset never leaves a half-created run behind.
The same check is available standalone as `spectro check-data`.

`data.check.mode`:

| mode | what is verified |
|---|---|
| `off` | nothing |
| `keys` | layout + presence of every required key, on every patient |
| `schema` (default) | + header shapes on every patient, content rules on `max_patients` (8) sampled patients per split |
| `full` | content rules on every patient |

Content rules include: kidney labels present in the segmentation
(`require_kidney_labels`), non-empty body mask, roles that may legitimately be
all-zero (`seg`, `body_mask`, `lesion_map`), an optional target value range, and
— importantly for the CT channel — the two normalisation-window failure modes
`norm_window_collapsed` (data spans < 5 % of the configured clamp window) and
`norm_window_clipping` (clamping onto the 0/1 rails moves the volume by more
than 2 % of the window on average — a displacement, not a voxel count, because
air noise dithering just below 0 g/mL puts ~80 % of `rho_map` voxels under a
`[0, 2.7]` window while moving each by about 1 %). Splits checked
by default: `train`, `val`; the test split is added automatically when the run
will score it.

Two checks cover what sampling cannot. The train-split percentile pass (§3.1)
reads every voxel of every training patient anyway and fails on any NaN/Inf
voxel, naming the patients — the default sample of 8 misses a single bad
patient easily. And the split contents are compared after stripping timepoint
suffixes: one patient in two splits logs an ERROR (fatal under
`data.check.require_disjoint_splits: true`; off by default because split
directories that restart their numbering look identical to a leak by name).

An ERROR fails the run. WARNINGs pass unless `fail_on_warning: true`.

---

## 3. Intensity normalisation

### 3.1 Global percentile scaling

`input_normalization.method` has exactly two settings, `none` and
`global_percentile`; all runs here use **`global_percentile`** with
`percentile: 99.9`. A per-sample z-score mode existed earlier and was removed:
it normalised the target with its own statistics, so absolute activity was
unlearnable and predictions could only be denormalised using ground-truth
numbers.

For each normalised key $k$ a single dataset-level scalar $s_k$ is computed and
every voxel is divided by it:

$$x'_k = \frac{x_k}{s_k}, \qquad s_k = P_{99.9}\bigl(\{x_k(v) : v \in \text{body},\ x_k(v) \text{ finite}\}\bigr)$$

Properties, each a deliberate decision
([`_ensure_percentile_stats`](../src/spectro_nn/adapters/npz_nifti_adapter.py#L821)):

* **Training split only.** Validation drives model selection, pruning and early
  stopping; a preprocessing statistic derived from it would let that split shape
  the model twice. Val and test are scaled with the same train-derived numbers.
  (Artifacts written before this rule — schema version < 5, computed over
  train + val — are never reused; they are recomputed.)
* **Body-masked.** `use_body_mask: true`. Background air is a large mass of
  ≈ 0 values that biases the percentile rank; masking it anchors the scale to
  real anatomy.
* **Input and target share one scale.**
  `share_input_target_scale: true`: the target scale is overwritten with the
  primary (first non-CT) input scale
  ([`_apply_shared_target_scale`](../src/spectro_nn/adapters/npz_nifti_adapter.py#L539)).
  Input (reconstruction) and target (reference activity) carry the same physical
  unit, so an independent target percentile would make normalised-space recovery
  coefficients depend on two separate round-trips. One shared scale makes
  physical-space RC provably scale-invariant.
* **Percentiles are exact**, not sampled: every finite (body) voxel of every
  training patient is concatenated and `np.percentile` is taken over the union.
* **No clipping.** `clip_to_unit_range: false` everywhere. Clipping the
  normalised values to $[0,1]$ also caps the *target* at the percentile scale;
  lesion and kidney peaks sit well above the 99.9th percentile (up to ≈ 15×),
  so the network would train toward a saturating output that matches region
  *means* (RC ≈ 1) while flatlining the peaks. This is invisible to mean-based
  RC — it is exactly why the peak-sensitive metrics of §8.2 exist.

### 3.2 Persistence and provenance

The statistics are written to `output_dir/normalization_stats.yaml`
(schema `version: 5`) together with the provenance needed to decide whether they
may be reused
([`_write_percentile_artifact`](../src/spectro_nn/adapters/npz_nifti_adapter.py#L795)):
method, percentile, input keys, the set of normalised keys, the resolved
`normalized_source_keys` (which disk array each scale came from), the body-mask
and shared-scale flags, the full volume schema, and a cheap `stat`-only
`dataset_fingerprint` (name + size of every training NPZ). On any mismatch the
artifact is rejected with the offending field logged, and the statistics are
recomputed. Only when the training split is unavailable is a mismatched artifact
used as-is (best effort) — a wrong scale is otherwise invisible until the
metrics look wrong.

The same file is read back at evaluation time to denormalise (§8.1), so the
forward and inverse transforms cannot drift apart.

### 3.3 Anatomical (density) channel

The second input channel is *not* percentile-normalised. It is clamped and
linearly rescaled ([`ClampNormalizeKeysd`](../src/spectro_nn/core/data/transforms.py#L152)):

$$x' = \operatorname{clamp}\!\left(\frac{x - x_{\min}}{x_{\max} - x_{\min}},\, 0,\, 1\right)$$

with `input_normalization.ct = {enabled: true, key: rho_map, min_val: 0.0, max_val: 2.7}`.

**The window must be expressed in the unit the array is stored in.** `rho_map`
holds *mass density in g/mL* (air 0 … soft tissue ≈ 1.0 … cortical bone ≈ 1.9 …
implants ≈ 2.7), **not** Hounsfield units.

> **Caveat that must appear in the thesis.** The previous default was the HU
> window $[-1000, 2000]$, which maps every density voxel into $[0.333, 0.334]$.
> Every run of `hyper_l1_v4_best_unet_smi_map_body_masked`, its `t96` variant
> and all timepoint variants **trained before the 2026-08-28 fix** therefore fed
> a *constant* second channel and are effectively single-channel models. They
> are not comparable with runs after the fix. Both experiment presets carry this
> caveat in their header. The dataset check now catches the mismatch
> (`norm_window_collapsed`).

### 3.4 Body masking of the input

With `input_normalization.zero_outside_body: true`
([`MaskOutsideBodyd`](../src/spectro_nn/core/data/transforms.py#L218)) every input
voxel outside the body mask is set to exactly 0. Outside the patient the
reconstruction carries only scatter/noise, which the network would otherwise
have to learn to suppress.

Three properties matter methodologically:

1. Masking runs **after** intensity normalisation, so the persisted percentile
   statistics and their inverse are bit-identical to an unmasked run; masked and
   unmasked runs denormalise the same way and stay directly comparable.
2. **Only the model input channels** are masked. The target keeps its raw
   support, so losses and metrics see unchanged ground truth.
3. The identical masking is applied in the evaluation and inference pipelines
   (`build_eval_transforms`, `build_model_input_transforms`), so train and test
   preprocessing match. All four builders route every voxel-touching step
   through the same helper `_append_input_normalization`, so a normalisation
   change cannot reach one path and miss another.

All four presets under discussion set `zero_outside_body: true`.

---

## 4. Transform pipeline

Built by [`build_train_transforms`](../src/spectro_nn/core/data/transforms.py#L897)
and [`build_eval_transforms`](../src/spectro_nn/core/data/transforms.py#L1057)
(MONAI `Compose`).

### 4.1 Training chain, in order

| # | Transform | Notes |
|---|---|---|
| 1 | `LoadNpzKeysd` (flat NPZ) or `LoadImaged` | each role read from its configured member; wrapped in a `MetaTensor` with identity affine and `original_channel_dim: "no_channel"` |
| 2 | `EnsureChannelFirstd` | → `(C, D, H, W)` |
| 3 | `Orientationd(axcodes="RAS")` | canonical orientation for every role |
| 4 | `ClampNormalizeKeysd` on `rho_map` | §3.3; excluded from step 5 |
| 5 | `GlobalPercentileNormalizeKeysd` | float inputs **and** the target (§3.1) |
| 6 | `MaskOutsideBodyd` | input channels only, if `zero_outside_body` |
| 7 | `EnsureTyped(dtype=float32)` | |
| 8 | index precompute + **patch crop** (+ pad) | §5 |
| 9 | `RandFlipd` / `RandAffined` | **off by default**, see §4.3 |
| 10 | `BuildModelInputd` | concatenates the input keys along the channel axis into the canonical `input` tensor |

Categorical roles (`seg`, `body_mask`, and `lesion_map` when configured) are
excluded from every intensity transform and use nearest-neighbour interpolation
wherever resampling occurs.

`BuildModelInputd` also normalises rank: a 3-D array is unsqueezed to one
channel; a multi-channel categorical volume is reduced by `argmax`, a
multi-channel float volume by its mean.

### 4.2 Evaluation chain

Identical to steps 1–7 and 10, plus the passthrough keys and the lesion map in
the load set. **No cropping and no augmentation** — evaluation and in-training
validation always see whole volumes.

### 4.3 Spatial augmentation

`training.augmentation` is **disabled by default and was disabled in every run
reported here** (`enabled: false`, `random_flip: false`, `random_affine: false`).

The rationale is recorded in
[`AugmentationConfig`](../src/spectro_nn/config/experiment.py#L852): the task is
partial-volume correction, i.e. deblurring. Resampling augmentations
(`RandAffine`, rotate ± 15°, translate ± 10 voxels) interpolate the input *and*
the target and therefore smooth exactly the high-frequency detail the network
must learn to recover. `RandFlip` is lossless but mirrors anatomy, which is not
physically valid on every axis. Both are available and per-transform opt-in.

The only "augmentation" actually in effect is the stochastic patch position
(§5), which is lossless.

### 4.4 Caching

The **training** split is wrapped in a MONAI `CacheDataset` with the configured
`cache_rate` (schema default `0.0`; the adapter default is `1.0`). Validation and
evaluation always use `cache_rate = 0.0` and a plain `Dataset`, because they
serve full-resolution volumes whose caching would exhaust system RAM.

The cache boundary is set by MONAI at the first `Randomizable` transform. The
deterministic prefix (load, orient, normalise, mask, and the foreground/target
index precomputation) is therefore executed **once per patient**, and only the
random crop runs per `__getitem__`. This is why `FgBgToIndicesd` and
`AimedCropCoordsd` exist as separate deterministic transforms: they move the
`argwhere` / `nonzero` scan over the full-resolution mask out of the per-step hot
path. Conversely, the custom crops declare `randomize()` explicitly so that
`CacheDataset` recognises them as non-deterministic — without it, each patient
would be permanently frozen at the single crop computed during cache fill.

---

## 5. Patch sampling (cropping)

Volumes are too large to train on whole, so each training sample is one 3-D
patch. Four strategies exist; **`smart` was used in every run reported here.**

### 5.1 `smart` — foreground-biased random crop

`FgBgToIndicesd` precomputes the foreground/background voxel indices of the crop
label (`cropping.label_key: body_mask`) inside the cached prefix. MONAI's
`RandCropByPosNegLabeld` then samples one patch centre per call from those index
lists with

$$P(\text{centre} \in \text{body}) = \texttt{foreground\_prob} = 0.7,$$

`num_samples=1`, `allow_smaller=True`, followed by `SpatialPadd` (constant 0) to
the nominal patch size. The precomputed index arrays are dropped again
(`DeleteItemsd`) before collation, because they are variable-length per sample
and would break `default_collate`.

### 5.2 The other strategies (available, not used here)

* **`aimed`** ([`MixedAimedCropd`](../src/spectro_nn/core/data/transforms.py#L269)):
  with probability `aimed_probability` the centre is drawn uniformly from voxels
  carrying a targeted TotalSegmentator label — kidney labels `{2,3}` with
  probability `aimed_kidney_fraction`, otherwise the "other target" label set
  (vertebrae, ribs, pelvis, …). Otherwise a uniform centre. Empty region → uniform
  fallback.
* **`aimed_lesion`** ([`MixedLesionMapAimedCropd`](../src/spectro_nn/core/data/transforms.py#L490)):
  same policy but reading the multi-label lesion map directly (1/2 = kidney,
  ≥ 3 = lesion), with a fallback to the other region when the targeted one is
  empty in that patient.
* **`none`**: no cropping.

Both aimed samplers share the crop arithmetic: centre → start
$= \operatorname{clip}(c - \lfloor p/2 \rfloor,\ 0,\ \dim - p)$, slice, then
symmetric zero-padding to $p$ where the volume is shorter.

### 5.3 Patch geometry

`cropping.patch_geometry`:

* **`cubic`** (used everywhere here): crop `patch_size` on all three axes.
* **`z_slider`**: crop `patch_size[0]` in $z$ and take the **full native
  in-plane extent**, sliding only in $z$. Implemented via the sentinel `-1` per
  axis (MONAI's `fall_back_tuple` convention), which the project's own croppers
  honour identically.

`z_slider` exists because this cohort's in-plane matrix is a constant
$204 \times 204$ while $z$ spans 177–383 slices
(`scripts/dataset_shape_stats.py`). A cubic patch therefore crops the one pair of
axes with nothing to select: at patch 192 only 12 voxels of in-plane freedom
remain, so two crops of the same patient overlap by ≥ 94 % and `foreground_prob`
has nowhere to aim. A $(160, 204, 204)$ crop is 6.66 Mvox against a cubic 192's
7.08 Mvox — cheaper, full in-plane field of view, and 47 voxels of real
$z$-jitter. It requires `z_slider_inplane` to be stated explicitly, because the
HPO pre-flight memory probe must size a dummy batch before any volume is loaded.

### 5.4 Data-per-epoch equalisation across patch sizes

An epoch is, by default, **one crop per patient**, so the data seen per epoch
scales with the patch *volume*. Searching over patch size against a fixed epoch
budget therefore compares architectures fed wildly different amounts of data: at
a 192 reference, a 64 patch sees 3 % of what a 192 patch sees and would lose the
search on starvation rather than on merit — and Hyperband would cut it at an
early rung before it could catch up.

`cropping.reference_patch_size` fixes this. Each patient is visited

$$n_{\text{visits}} = \operatorname{round}\!\left(\frac{p_{\text{ref}}^3}{V_{\text{crop}}}\right), \qquad 1 \le n_{\text{visits}} \le 64$$

times per epoch, computed from the crop **volume** (so it is correct for
`z_slider` too). Implemented as
[`_RepeatedEpochDataset`](../src/spectro_nn/application/trainer.py#L224), an index
wrapper `base[i % len(base)]` — the underlying cached dataset is untouched and
its deterministic prefix is still cached exactly once; only the random crop
differs between visits. It is deliberately **not**
`RandCropByPosNegLabeld(num_samples=k)`: that returns $k$ crops per item, which
`pad_list_data_collate` flattens, so a loader asked for `batch_size` patients
would silently hand the model `batch_size · k` patches and multiply the very
allocation the memory guard prices.

`search_arch_v7` sets `reference_patch_size: 192`, giving 1× at patch 192, 2× at
160, 3× at 128 and 27× at 64 — voxels-per-epoch held within a third of the
reference at every sampled patch. It is `null` (one visit) in the fixed-patch
presets, where it would be meaningless.

---

## 6. Network

`model=unet`: [`UNet3D`](../src/spectro_nn/core/networks/u_net/unet3d.py), a fully
convolutional 3-D encoder–decoder after Çiçek et al. (MICCAI 2016).

* **Encoder**: `DoubleConv(in → F)` at full resolution, then `depth − 1`
  `DownConv` stages (`MaxPool3d(2)` + `DoubleConv`), channels
  $F, 2F, 4F, \dots, 2^{\text{depth}-1}F$.
* **Bottleneck**: one more `DownConv` to $2^{\text{depth}}F$.
* **Decoder**: `depth` `UpConv` stages (`ConvTranspose3d(2)` + concat skip +
  `DoubleConv`), mirroring the encoder widths.
* **Head**: `Conv3d(F → out_channels, kernel 1)`. The output is **unbounded** —
  no activation, no clamp — which is required for the hot cores (§3.1) and is
  why the Dice term can exceed 1 (§7.3).
* `DoubleConv` = `Conv3d(3³, padding=same)` → norm → activation, twice.
* **Normalisation**: `InstanceNorm3d(affine=True)` by default;
  `use_batchnorm: false` in every run here.
* **Activation**: `relu` (default), `leaky_relu` (slope 0.01) or `silu`. Only
  activations with an `inplace=True` variant are offered — activation tensors
  dominate a 3-D UNet's footprint, and an out-of-place activation (e.g. GELU)
  would shift the OOM frontier the search space is built around, making one
  sampled activation infeasible at a width the others handle.

`model.in_channels = 2`, `model.out_channels = 1`.

Alternative architectures are implemented behind the same factory
(`swin_ir`, `swin_fir`, `swin_unetr`, `restormer`, `mamba`, each with its own
search preset); they are not part of the runs described here.

---

## 7. Loss function

[`CompositeLoss`](../src/spectro_nn/core/losses/composite.py):

$$\mathcal{L} = w_{\text{pvc}} \cdot \mathcal{L}_{\text{PVC}} + w_{\text{dice}} \cdot \mathcal{L}_{\text{Dice}}$$

Either term is skipped at zero cost when its weight is 0. The loss is computed
in **normalised space** (denormalisation happens only for evaluation metrics).

### 7.1 Region masks

All region terms are derived from the multi-label lesion map, not the organ
segmentation:

* kidney: `lesion_map ∈ {1, 2}`
* lesion: `lesion_map ≥ 3`
* body / outside-body: `body_mask > 0` and its complement

Tensors are aligned to their shared spatial overlap before any term is computed,
and the lesion map is truncated to the prediction's extent.

### 7.2 `PVCLoss` terms

[pvc.py](../src/spectro_nn/core/losses/pvc.py). Seventeen weighted terms; the ones
active in the runs here are marked ★.

| Term | Definition | |
|---|---|---|
| `l1_body` ★ | $\operatorname{mean}_{\Omega}\lvert \hat{y}-y\rvert$ over the body mask | anchor, weight fixed at 1.0 |
| `l1_other` ★ | same over the complement of the body mask | |
| `l1_kidney` ★ | $\frac{1}{\lvert R\rvert}\sum_{R}\lvert \hat{y}-y\rvert$, $R$ = kidney | normalised by **region** voxel count, so small regions are not diluted |
| `l1_lesion` ★ | same, $R$ = lesion | |
| `l2_body`, `l2_other`, `l2_kidney`, `l2_lesion` | squared-error twins, normalised identically | **new in `search_loss_v8`**, 0 before |
| `boundary_rmse` ★ | RMSE inside a penumbra shell | see below |
| `gaussblurred_gradient` ★ | L1 between the spatial gradients of Gaussian-smoothed prediction and target ($\sigma$ = `gauss_gradient_sigma`) | blurring first removes the high-frequency noise texture the plain gradient term would otherwise teach |
| `false_hotspot` ★ | $\frac{1}{\lvert M\rvert}\sum_{M}\operatorname{ReLU}(\hat{y}-y)$, $M$ = body ∧ lesion-map label 0 (neither kidney nor lesion) | asymmetric: penalises only *positive* overshoot, i.e. hallucinated uptake. Until `search_loss_v8b` the mask was body ∧ non-lesion, kidneys *included*, so every recovered kidney peak was charged as a false hotspot — against the kidney L1/L2 terms and the kidney-RC objective |
| `ring_overshoot` | $\frac{1}{\lvert R\rvert}\sum_{R}\operatorname{ReLU}(\hat{y}-y)$, $R$ = body tissue within `ring_steps` 6-connected steps outside the lesions, kidneys and lesions excluded | `false_hotspot` with its region narrowed to the peri-lesion ring, so a ring voxel weighs $1/\lvert R\rvert$ instead of $1/\lvert M\rvert$. Off except in `exp1_v7d2_v8c2_safe_ringovershoot` (2.87). The earlier `ring_rc` term ($\lvert\log \mathrm{RC}_R\rvert$ per sample, `exp1_v7d2_v8c2_safe_ring`) is region-mean and two-sided |
| `transport` | per sample, $\dfrac{\sum\lvert d\rvert + \sum_s s\sum\lvert G_s * d\rvert + w_\mathrm{tot}\lvert\sum d\rvert}{(1 + \sum_s s + w_\mathrm{tot})\sum_B y}$, $d = (\hat{y}-y)\,\mathbb{1}_B$, $G_s$ a Gaussian of $s$ = `transport_sigmas` voxels (1, 2, 4, 8), $w_\mathrm{tot}$ = `transport_total_weight` (16) | multi-scale earth mover's distance (Indyk & Thaper 2003; Shirdhonkar & Jacobs 2008): a displacement by $\delta$ cancels on every scale wider than $\delta$, so moved activity is charged by the distance, created or deleted activity on every scale. A uniform level error $f$ costs $f$, an error of one sign its NMAE, a relocation less; scale-free per crop, so every time point weighs the same. Zero-padded blur. Off except in `exp1_v7d2_transport` (1, alone) and `exp1_v7d2_v8c2_safe_transport` (5.8) |
| `lesion_balance` | $\operatorname{mean}_{l}\ \operatorname{smoothL1}_\beta\!\Big(\dfrac{\sum_{N_l}(\hat{y}-y)}{\sum_{L_l} y}\Big)$, $L_l$ = lesion $l$ (body voxels), $N_l$ = $L_l$ plus the body voxels within `ring_steps` 6-connected steps that are nearer to it than to any other lesion, kidneys left out; $\beta$ = 0.05, lesions of fewer than 16 voxels or without reference counts skipped | the signed count balance of each lesion's neighbourhood, relative to the lesion's reference counts. Activity moved inside $N_l$ costs nothing, activity created or deleted costs its size in lesions, wherever in $N_l$ it sits; errors outside $N_l$ are invisible to it, every lesion of the batch weighs the same. Off except in `exp1_v7d2_v8c2_safe_ft_balance{01,05,25}` (0.1, 0.5, 2.5). Safe's ring excess is mostly created activity (net $+0.45$ per 1–5 ml lesion, $+0.48$ per ≥10 ml lesion); the ring terms charge single voxels and lower the lesion edge with the ring, the crop-normalised `transport` term barely sees a lesion neighbourhood. `core.losses.lesion_balance` |
| `gradient` | plain finite-difference gradient L1 over all 3 axes | off |
| `masked_gradient` | $x$-gradient L1 inside the body | off |
| `rc` | $\operatorname{mean}_\ell \lvert 1 - \text{RC}_\ell \rvert$ over selected organ labels | off |
| `activity_conservation` | $\lvert \sum_\Omega \hat{y} - \sum_\Omega y \rvert / \lvert \sum_\Omega y\rvert$ | off |
| `metabolic_fidelity` | per sample over the body: $(1-r) + \lvert\mu_y-\mu_{\hat{y}}\rvert/\sigma_y + \lvert\log(\sigma_y/\sigma_{\hat{y}})\rvert$ | off; searched by `search_swinfir`. From Grigas & Maskeliūnas (2026), except the bias is scaled by $\sigma_y$, not $\sigma_{\hat{y}}$ — the paper's form rewards inflating the output variance |
| `focal_frequency` | $\operatorname{mean}_{u} w(u)\,\lvert\mathcal{F}(\hat{y}-y)(u)\rvert^2$, orthonormal 3-D FFT, $w = \lvert\cdot\rvert^{\alpha}$ normalised to $[0,1]$ per sample and held constant | off; searched by `search_swinfir`. Jiang et al. (2021), $\alpha$ = `focal_frequency_alpha` (1.0); $\alpha=0$ is the patch MSE by Parseval |

**Penumbra shell** (`boundary_rmse`): a morphological shell around the selected
organs, built with separable 3-D max-pooling as
$\text{dilate}(M) - \text{erode}(M)$ at half-width `boundary_width` (default 1,
i.e. a 3-voxel-thick shell). When a lesion map is present the shell is
intersected with the lesion-map boundary, so the emphasis concentrates on voxels
that are boundaries in *both* label sources. `selected_indices` defaults to
kidneys (2, 3) plus the full bone label set (sacrum 25, vertebrae 26–50,
humerus/scapula/clavicula/femur/hip 69–78, skull 91, ribs 92–115, sternum 116,
costal cartilage 117).

**Denominator convention (`region_normalized_l1`).** The body/other L1 terms can
be averaged either over the *region's own* voxels (`true`, the default) or over
the *whole patch* (`false`, legacy). The legacy mode makes the effective loss
weight batch-dependent: a patch that is 30 % body weights the body term at 30 %
of a patch that is all body. It is kept only so that weights searched under it
reproduce their trial — and **all four `hyper_l1_v4_*` presets set
`region_normalized_l1: false`** for exactly that reason. The `search_arch_v7` /
`search_loss_v8` stages use the schema default (`true`).

All sixteen scalars are read back to the host in **one** `torch.stack(...).tolist()`
call, because each `.item()` is a device synchronisation and this runs every
training step.

### 7.3 `SoftDiceLoss`

[dice.py](../src/spectro_nn/core/losses/dice.py), on continuous (non-thresholded)
predictions:

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2\sum \hat{y} y + \varepsilon}{\sum \hat{y}^2 + \sum y^2 + \varepsilon}, \qquad \varepsilon = 10^{-7}$$

Prediction and target are first divided by their **shared** maximum, which keeps
the sums numerically comfortable without changing the ratio. The term is
therefore invariant to a *joint* rescale but deliberately **not** to a scale
mismatch *between* prediction and target — a prediction at half the target
amplitude scores $1 - 4/5 = 0.2$. It rewards matching shape *and* relative
amplitude.

When a lesion map is supplied the sums are restricted to the kidney ∪ lesion
region (the same union `PVCLoss` uses), because whole-volume overlap is dominated
by background. Since the network output is unbounded, an anti-correlated
prediction can score up to 2.

> Added (2026-09-19): moved here from the `SoftDiceLoss` docstring.

**Despite its name, the term is not a set-overlap measure.** Nothing is
thresholded and the denominator is quadratic, so up to ε it is algebraically

$$\mathcal{L}_{\text{Dice}} = \frac{\lVert \hat{y} - y \rVert^2}{\lVert \hat{y} \rVert^2 + \lVert y \rVert^2},$$

a scale-normalised MSE over the scored region. Two consequences matter when
tuning `dice_weight`:

- For $\hat{y} = c\,y$ it reduces to $(c-1)^2 / (c^2+1)$ (the 0.2 above is
  $c = 1/2$). Its only minimum is at $c = 1$ and $L(1/c) = L(c)$, so the term
  is a log-symmetric penalty on the region's recovery coefficient, not a shape
  term.
- Its gradient is $\frac{2}{D}\left[(\hat{y} - y) - L\,\hat{y}\right]$ with
  $D = \lVert \hat{y} \rVert^2 + \lVert y \rVert^2$. The second summand scales
  the prediction up in proportion to its own magnitude, so unlike L1 the term
  actively opposes regression to the mean, the mechanism that caps recovery
  coefficients below 1 on hot lesion cores.

**Reduction.** `reduction="batch"` (the default, and what every run before the
option existed used) pools every voxel of the batch into one ratio. The
per-voxel gradient scales with $1/D$, so a sample's influence grows with the
*square* of its activity. Under the persisted `global_percentile` scale (one
constant for the whole dataset) a 24 h kidney outweighs a 168 h one by
$(418/21.9)^2 \approx 3.6 \cdot 10^2$, so on a mixed-timepoint dataset the late
timepoints, which the time-activity curve and the dosimetry depend on,
contribute almost nothing. Two samples wrong by 50 % and by 10 %, the second
100× hotter, score 0.0055 pooled (the hot sample's own score) against 0.103
averaged per sample. `reduction="per_sample"` scores each batch element on its
own and averages, dropping samples whose scored region is empty.

---

## 8. Training loop

[`Trainer`](../src/spectro_nn/application/trainer.py).

### 8.1 Per-step mechanics

```python
for batch in train_loader:                       # DataLoader, pad_list_data_collate
    with torch.autocast(device_type, dtype=amp_dtype, enabled=use_amp):
        prediction = model(batch["input"])
        loss, breakdown = loss_fn(prediction, target, seg, body_mask, lesion_map)
    optimizer.zero_grad()
    loss.backward()                              # scaler.scale(...) for float16
    grad_norm = clip_grad_norm(model, gradient_clip_norm)
    optimizer.step()
```

* **Optimizer**: `torch.optim.Adam`, no weight decay, learning rate from config.
* **AMP**: `use_amp: true`, `amp_dtype: bfloat16`. bfloat16 needs no loss
  scaling, so the `GradScaler` is disabled while autocast stays active; float16
  remains available for GPUs without bf16.
* **Gradient clipping**: global-norm clip at `gradient_clip_norm = 0.5` in all
  four presets — kept as a safety net, measured as having negligible impact. The
  mean gradient norm is logged per epoch (`train/grad_norm`).
* **DataLoader**: `shuffle=True` (single process), `persistent_workers=True`
  when `num_workers > 0` — without it the worker pool is torn down and every NPZ
  re-opened cold at each epoch boundary. `pin_memory` per config.
  `pad_list_data_collate` handles the residual shape variation.
* MONAI's `MetaTensor` wrapper is stripped before the model
  ([`_model_input`](../src/spectro_nn/application/trainer.py#L80)): `torch.compile`'s
  AOTAutograd cannot dispatch `aten.detach` on it. `compile_model: false` in all
  four presets anyway — compile artifacts are not freed between HPO trials.

### 8.2 Learning-rate schedule

`scheduler_type: one_cycle` in every run here — `OneCycleLR` led cosine and
warmup-cosine at every Hyperband rung in the v5/v6 studies.

Built by [`_one_cycle`](../src/spectro_nn/core/schedulers.py#L79):
`max_lr = 10 × learning_rate` (`max_lr_factor`), `total_steps = num_epochs`
(**stepped per epoch, not per batch**), `pct_start = 0.3`.

Two consequences worth stating in the thesis:

1. `OneCycleLR` reads `pct_start`, **not** `warmup_epochs`. The `warmup_epochs`
   values in the presets (71, 88) are inert; they are kept only for parity with
   the searched `warmup_fraction` parameter. `warmup_epochs` reaches
   `warmup_cosine` only.
2. Because `total_steps = num_epochs`, a 1000-epoch retrain of a 300-epoch trial
   places the LR peak at epoch 300 rather than epoch 90. Such a retrain is a
   **longer schedule of the same shape**, not a bit-for-bit replay of the trial.

Other available policies: `step`, `multistep`, `cosine`, `plateau`,
`warmup_cosine`, `poly` (power 0.9), `none`.

### 8.3 Distributed training

`runtime.distributed` supports `auto` / `off` / `ddp` / `fsdp`
([distributed.py](../src/spectro_nn/application/distributed.py)). Under DDP each
rank holds a full replica and the data is sharded by a `DistributedSampler`
(which then owns the shuffling, so the loader is built with `shuffle=False`);
rank-0 weights are broadcast at wrap time so all replicas start identical.

Validation is one full-volume inference per case and is therefore run by **rank 0
only**; the resulting selection metric is broadcast so every rank takes the same
early-stopping and best-checkpoint decision.

### 8.4 Reproducibility and preemption

`runtime.seed: 42` seeds `random`, `numpy`, `torch` and all CUDA devices
(`seed_everything`, called by the launcher and by every distributed worker).
Resuming from `latest.pt` deliberately **restores the RNG state instead of
reseeding**, so the data-shuffling stream continues rather than restarting.
`latest.pt` is written every `training.resume_checkpoint_every` epochs (default
1; the last epoch and any preemption always write). Search trials set 0: their
checkpoint directory is deleted when the trial ends and a preempted trial is
marked PRUNED rather than resumed, so the bundle — about three times the
parameter bytes — was write load nothing ever read.

`SIGUSR1` (SLURM's pre-kill warning) and `SIGTERM` are caught
([slurm_signals.py](../src/spectro_nn/slurm_signals.py)) so a preemption mid-epoch
is noticed at the next epoch boundary: the state in `latest.pt` is sufficient to
continue, and finalisation/evaluation (which assume a completed run) are skipped.

The training shuffle draws from its own `torch.Generator` seeded from
`runtime.seed`, not from the global generator: MONAI's DataLoader rewinds the
global generator whenever one is built with `num_workers=0`, which — with the
validation loader rebuilt inside the epoch loop — froze the batch order with a
period of `validate_every_n_epochs`. The validation schedule is keyed on the
global epoch index, so a resumed run validates on the same epochs as an
uninterrupted one instead of on a grid shifted by the preemption point.

---

## 9. Validation, model selection and early stopping

This is the part most easily got wrong in a thesis description, so it is spelled
out in full.

### 9.1 What a validation pass is

Every `evaluation.validate_every_n_epochs` epochs (**5** in all four presets;
schema default 1), rank 0 runs — under FSDP every rank enters the forward, which
is a collective there, and only rank 0 derives metrics — under `torch.no_grad()`
and with the model in `eval()` mode:

* **one seam-free full-volume forward pass per validation case** —
  `predict_volume(..., full_volume=True)`, with automatic fallback to
  Gaussian-weighted sliding-window inference at overlap 0.75 on CUDA OOM;
* the sampled (trial-specific) loss on that prediction;
* optionally a **fixed-weight reference loss** (`optimization.prune_reference_loss`)
  on the same prediction, so trials with different loss weights remain comparable;
* the recovery metrics of §9.2.

No random crop is involved, and the batch size is forced to 1. Two passes on
identical weights therefore give identical metrics — this is the property that
makes Hyperband rung comparisons meaningful. In the epochs between validations
the most recent metrics are re-reported, so every epoch still carries a
validation-derived number, and every trial refreshes on the same schedule.

**Tier 1 — patch loss every epoch.** `evaluation.fast_validation` (on by
default) additionally computes, every epoch, the training loss on **one fixed
anatomy-centred patch per validation patient** (`val/patch/…`). It is loss-only
and never reaches selection: `_select_prune_metric` raises when only patch
metrics are present. Its purpose is a train/val gap measured on the same
support as the training loss (`train_val_gap/source` = 1 for the patch tier,
2 for the full volume) and, opt-in, a dense `ReduceLROnPlateau` signal
(`drives_lr_plateau`). The patch dataset is not cached, so every epoch reloads
every validation volume; `search_loss_v8b` and `search_arch_v7` switch it off.

The validation split is checked for existence and non-emptiness right after the
overwrite guard (the check materialises `normalization_stats.yaml`, which the
guard would otherwise refuse as a leftover artifact) and before the tracking
run. There is deliberately **no** fallback to the
training loss for model selection: that would silently select the most overfitted
epoch, so a run without validation metrics raises.

### 9.2 Objective terms used for selection

Since `search_loss_v8b` the per-epoch selection metric is **the study
objective itself**, computed by the same code the optimizer scores a finished
trial with ([`core/metrics/objective.py`](../src/spectro_nn/core/metrics/objective.py)).
[`compute_objective_terms`](../src/spectro_nn/core/metrics/objective.py) scores,
per validation case:

* for the regions *body*, *kidney*, *lesion* (pooled labels ≥ 3):
  * **region-mean RC** $\;=\dfrac{\operatorname{mean}(\hat{y}[R])}{\operatorname{mean}(y[R])}$
  * **hot-core RC**: RC restricted to $\{v \in R : y(v) \ge Q_{0.99}(y[R])\}$ — the
    top 1 % of target activity, i.e. the peak uptake a clipped output destroys
  * **voxel RC**: $\operatorname{mean}_v\bigl(\hat{y}(v)/y(v)\bigr)$ over
    $\{v \in R : y(v) > 0.05\max y[R]\}$ — averaging the ratio *at each voxel*, so a
    capped peak pulls the value down directly
* **per-lesion RC**: the region-mean RC of *every individual lesion label*
  ($\ge 8$ voxels) together with its volume — see §11.2 for how these pool
* **body NMAE** $= \operatorname{mean}_{\Omega}\lvert \hat{y}-y\rvert \,/\, \operatorname{mean}_{\Omega}\lvert y\rvert$,
  global NMAE, **background leakage** (mean $\lvert\hat{y}\rvert$ outside the
  body over mean $\lvert y\rvert$ inside) and the **false-positive overshoot**
  (mean $\operatorname{ReLU}(\hat{y}-y)$ over body voxels that are neither kidney
  nor lesion, normalised by the target activity there)
* contrast recovery and CNR-match per organ (computed, weighted 0 since v8b);
  the voxel-RC variants and the lesion hot core are likewise computed and
  weighted 0 since v8c (§11.2)

Every term is probed with the identity prediction first ($y$ scored against
$y$): a term the target itself cannot define for a case is **absent** and
contributes nothing, so a lesion-free case cannot fake perfect recovery; a
term that exists but for which the prediction returns no finite number is
**degenerate** and is charged `degenerate_case_penalty` (1.0, the deviation
of RC = 0) — a broken output never reads as a missing VOI.

[`aggregate_objective_terms`](../src/spectro_nn/core/metrics/objective.py) then
takes $\lvert 1 - \text{RC}\rvert$ **per case** before averaging. Averaging RC
first and taking $\lvert 1 - \overline{\text{RC}}\rvert$ afterwards lets an
overshooting case cancel an undershooting one, so a model badly wrong in both
directions would report a perfect zero deviation. The per-lesion records are
pooled over *all* lesions of *all* validation cases (§11.2). The same
aggregation produces `EvaluationResult.objective_terms` in the evaluator, so
the pruner, `best_model.pt` selection and the final score are one number
series; the trainer additionally logs every aggregate as `val/objective/<term>`.

**Why.** Up to `search_loss_v8` the per-epoch metric was a *sub-sum* (RC terms
and body NMAE) while the final score added contrast recovery, false hotspots
and leakage. On v8 the objective sat 0.15–0.27 above each trial's best
selection value, and that gap varied by 0.12 between trials against a 0.19
spread of the objective itself: trial #37 had the 3rd-best selection value and
the 2nd-worst objective. About half of the final ranking was decided by terms
no checkpoint had been selected for.

### 9.3 The selection metric

[`_select_prune_metric`](../src/spectro_nn/application/trainer.py), by
precedence:

1. **`val/objective`** (`optimization.prune_metric: "objective"`; the older
   names `"recovery"` / `"recovery_full_volume"` are accepted aliases that now
   select the same full objective) — recovery + denoise penalty of §11.2,
   identical to what the optimizer computes for the finished trial.
2. `val/ref/loss_total` — the fixed-weight reference loss.
3. `val/loss_total` — plain training runs, where weights are constant anyway.

A non-finite value — a diverged model, or a pass in which no weighted term
could be measured (NaN, not a flawless 0.0) — is scored **+inf**: it can never
become `best_model.pt`, it counts toward early stopping, and it reaches the
pruner as the worst value.

**Why not an L1 validation loss.** Measured on study `search_l1_v5`, organ L1 ran
*against* the objective: Spearman $\rho = -0.39 / -0.58 / -0.51$ at rungs
25 / 75 / 225. L1 is minimised by regressing toward the local mean, which
undershoots activity and drives RC away from 1 — exactly what an
$\lvert 1-\text{RC}\rvert$ objective penalises. A pruner fed L1 systematically
discards the trials the study wants. Equally, the region-*mean* RC alone is
peak-blind, so `kidney_rc_hotcore` is what lets the pruner see a clipped
kidney peak. On this cohort the lesion hot-core and voxel variants restate
`lesion_rc`, and the voxel variants measure cold-voxel spill-in rather than the
peak (§11.2) — which is why only the kidney hot core is weighted since v8c.

### 9.4 Selection smoothing (new in `search_loss_v8`)

`evaluation.selection_smoothing_window: N` makes `best_model.pt`, early stopping
and the value reported to the pruner the **median of the last $N$ fresh
validation passes**. Re-reported epochs (no fresh validation) neither extend the
window nor change its median. $N = 1$ (default) is the raw value.

`search_loss_v8` uses $N = 3$ (= 15 epochs). The justification, measured on
`search_arch_v7b`: a single validation pass jumped by 0.46 (epochs 0–50), 0.29,
and 0.20 (epochs 100–150) between consecutive checks, while the *finished trials
spanned only 0.18*. The raw minimum therefore crowned the luckiest dip — every
trial's objective sat at $\min + 0.16..0.23$ (rank $\rho = 0.95$ with the
minimum, 0.41 with the last-50-epoch mean), and two identical configurations
(#22 / #23) came out 0.4 apart. Three passes is the smallest window that damps a
single outlier check without lagging the plateau by more than 10 epochs.

**The trial value is the smoothed value (since `search_loss_v8c`).** Up to
v8b a trial's final score was the post-training evaluation of `best_model.pt`
— one raw pass of the checkpoint the median had selected. On v8b the leading
trial's raw pass read 1.194 against a smoothed minimum of 1.277 (its
last-50-epoch mean was 1.424, worse than two other finished trials), while the
other four finished trials sat within 0.013 of their smoothed minimum: the
lucky dip the window removes from selection had come back at the level of the
final ranking, and TPE spent its next four trials in that corner.
[`Optimizer._selection_scored_value`](../src/spectro_nn/application/optimizer.py) now scores
a trial on the smoothed selection value at the selected epoch whenever
selection ran on `val/objective` — the exact number the pruner ranked it on.
The raw pass stays on the trial as the user attribute `final_eval_objective`.

### 9.5 Checkpointing and early stopping

`best_model.pt` is written whenever the (smoothed) selection metric improves;
`latest.pt` carries the full training state (model, optimizer, scheduler, RNG,
epoch, selection history) for resumption. The patience counter increments on
every non-improving *validation pass* — re-reported epochs neither improve nor
count; `early_stopping_patience` = 500 in the 1000-epoch
presets (i.e. effectively a safety net, not an active constraint).
At the end of training the best weights are loaded back before finalisation and
post-training evaluation.

Logged per epoch: `train/epoch_loss`, every loss sub-component under
`phase/<name>/…`, `train/learning_rate`, `train/grad_norm`,
`train/epoch_time_s`, all `val/…` metrics (`val/patch/…` for tier 1),
`val/selection_metric`, and `train_val_gap/loss_total` with
`train_val_gap/source`. Destination is the SQLite catalog
(`spectro_db`), gated on `SPECTRO_WORKSTATION`; the text log goes to
stdout/SLURM only.

---

## 10. Evaluation

[`Evaluator`](../src/spectro_nn/application/evaluator.py). Runs on the validation
split after training (`val_after_training: true`) and, for milestone runs only,
on the held-out test split (`final_test_after_training: true` in the
`hyper_l1_v4_*` presets; `false` during tuning, to keep the test set
uncontaminated).

### 10.1 Inference

`full_volume_inference: true`: a single forward pass over the whole volume, which
for a fully convolutional UNet produces **no internal stitching seams** (padding
is confined to the volume border). On GPU OOM it falls back automatically to
MONAI `sliding_window_inference` with Gaussian blending.

The `hyper_l1_v4_*` presets additionally configure the fallback path:
`use_shifted_window_inference: true` (a second pass whose window grid is offset
by *half the sliding-window step* — not half the ROI, which at overlap 0.5 would
land back on the base grid and reinforce the seams instead of cancelling them),
`inference_overlap: 0.5`, and
`cpu_stage_base_prediction_for_shifted_inference: true` (stage the base pass on
host memory to lower peak VRAM). Predictions are clamped at 0 from below.

### 10.2 Back to physical units

Losses stay in normalised space; **metrics do not**. Before any metric is
computed, prediction, target and the primary input channel are multiplied back
by their persisted percentile scales
([`_denormalize_global_percentile`](../src/spectro_nn/application/evaluator.py#L1685)):

$$\hat{y}_{\text{phys}} = \hat{y}\cdot s_{\text{target}},\quad y_{\text{phys}} = y\cdot s_{\text{target}},\quad x_{\text{phys}} = x\cdot s_{\text{input}}$$

The input uses **its own** scale, never a fallback to the target's. A missing
scale is a hard error, not a silent skip — denormalised RC/NMAE would otherwise
be wrong without any visible symptom. The method is read from the config, never
inferred from whether a scale happens to exist.

### 10.3 Metric set

Full definitions in [docs/evaluation_metrics.md](evaluation_metrics.md).
Every metric is computed **twice** — once on the prediction and once on the raw
input (first channel) — and reported together with the delta
(output − input), which is the network's actual contribution. The input is
scored on the copy taken *before* `zero_outside_body` masking — scoring the
masked input made its background leakage 0 by construction and depressed its
global RC. The delta is the mean of per-patient differences over patients where
both values are finite, not a difference of two independently formed cohort
means (which let a patient with a NaN prediction inflate the improvement).
Aggregates are mean ± std across patients, plus the per-case `*_absdev`
companions. A metric over an empty region is NaN — not measured — never its
best value (VAA used to return 100 %, NMAE 0).

* **VAA5**: fraction of in-body, target-positive voxels whose relative error is < 5 %.
* **NMAE body**, **background leakage** (out-of-body activity normalised by the
  in-body target mean).
* **Background COV** (`background.cov`): std / mean of the image over the uniform
  tissue, i.e. body voxels at least 5 voxels (20 mm, cubic window) from every
  lesion-map label and from the skin; the volume border does not erode the body.
  The simulated truth is constant there, so the spread is noise. Reference-free,
  scored for prediction and input alike; NaN without a lesion map or below 100
  voxels. With a constant truth, `NRMSE² = (RC − 1)² + (RC · COV)²` in that
  region. Reporting only, not in the objective.
* **RC** per region — segmentation-based (kidney = labels 2/3, bone) and
  lesion-map-based (`rc_lesionmap`) — each with its `_hotcore` and `_voxel`
  companions.
* **CRC** (contrast recovery): $C_{\hat{y}}/C_{y}$, a ratio of contrast ratios,
  invariant to a global activity rescale — it isolates how much region/background
  contrast the prediction recovers.
* **Pearson r, Lin's CCC and normalised Wasserstein-1** over body voxels
  (float64): uptake-pattern agreement, scale-blind (Pearson), bias- and
  spread-sensitive (CCC), histogram-level (Wasserstein). Reporting only — none
  enters the objective.
* **CNR** (segmentation- and lesion-map-based, plus ring-exclusion dilated
  variants) and **CNR-match**
  (distance from the *target's* CNR, because raw CNR is gamed by oversmoothing
  the background).
* **Dice** per region, prediction thresholded at 40 % of its regional peak
  (mirroring the clinical 40 %-of-SUVmax VOI rule), scored within a
  `dice_window_dilation = 8` voxel neighbourhood from which the *other*
  labelled region is excluded (otherwise kidney voxels near a lesion clear the
  lesion's threshold, and an erased lesion scores like a perfect one). A region
  whose one-voxel boundary shell is mostly the other VOI — a lesion enclosed by
  kidney — has no measurable Dice and reports NaN.

Optional post-processing (`renormalize_to_input_counts`, off by default) can
rescale the prediction so its summed in-body activity matches the input's, with
a sanity bound on the factor (0.2–5.0) and optional feathering at the skin.

---

## 11. Hyperparameter optimisation

[`Optimizer`](../src/spectro_nn/application/optimizer.py) +
[optuna_adapter.py](../src/spectro_nn/adapters/optuna_adapter.py).

### 11.1 Study mechanics

* **Sampler**: TPE. **Pruner**: Hyperband.
* **Storage**: Optuna `JournalStorage` on a shared file
  (`journal://<output_dir>/optuna/study.journal`). SQLite is *not* usable — it
  breaks on NFS with concurrent writers.
* **Parallelism**: a SLURM job array of independent workers against the same
  journal, so pruning has real peers to compare against
  (`run_search_b200_2gpu.sh <preset>`).
* Trials are reported to the pruner at every epoch via the trainer's
  `on_epoch_end` callback; a shutdown signal fails the trial rather than pruning
  it, because an interruption says nothing about the configuration's quality and
  TPE samples from COMPLETE + PRUNED trials.
* Each trial gets an isolated `output_dir` (`trial_NNNNN/`), and its artifacts are
  cleaned up afterwards — except its two per-epoch traces, which are copied to
  `trial_traces/trial_NNNNN/checkpoints/` first (since `search_loss_v8c`).
  `validation_trace.jsonl` holds one line per fresh validation pass with the
  selection key, the raw and smoothed selection value and every
  `val/objective/<term>`, so a study can be re-scored under changed objective
  weights (not under a changed per-lesion size weighting, which needs the
  per-lesion records) without retraining; `grokking_trace.jsonl` holds train
  loss, weight norm, train/val gap, learning rate and weight decay per epoch.
  Search trials need these files because they opt out of catalog registration,
  which discards their per-epoch metrics.

### 11.2 Objective

Single-objective minimisation of

$$\text{objective} = \underbrace{\mathcal{P}_{\text{recovery}}}_{\text{partial-volume accuracy}} + \underbrace{\mathcal{P}_{\text{denoise}}}_{\text{fidelity}}$$

computed from the **full-volume validation evaluation** of the trial's
`best_model.pt` — by the same terms, aggregation and weighted sum
([`objective_penalties`](../src/spectro_nn/core/metrics/objective.py)) the trainer
evaluates at every validation pass (§9.2):

$$
\mathcal{P}_{\text{recovery}} = \sum_{R \in \{\text{kidney},\text{lesion}\}} \Bigl[ w^{R}_{\text{rc}}\,\delta(\text{RC}_R) + w^{R}_{\text{hot}}\,\delta(\text{RC}^{\text{hot}}_R) + w^{R}_{\text{vox}}\,\delta(\text{RC}^{\text{vox}}_R) + w^{R}_{\text{crc}}\,\delta(\text{CRC}_R) \Bigr] + w_{\text{body}}\,\delta(\text{RC}_{\text{body}}) + w_{\text{body,vox}}\,\delta(\text{RC}^{\text{vox}}_{\text{body}}) + w_{\text{each}}\,\Delta_{\text{lesions}}
$$

$$
\mathcal{P}_{\text{denoise}} = w_{\text{body,nmae}}\,\text{NMAE}_{\text{body}} + w_{\text{glob}}\,\text{NMAE}_{\text{global}} + w_{\text{bkg}}\,\text{leakage} + w_{\text{fp}}\,\text{overshoot}_{\text{other}}
$$

with $\delta(\cdot)$ the **per-case mean absolute deviation from 1**, i.e.
$\overline{\lvert 1 - m \rvert}$, and

$$
\Delta_{\text{lesions}} = \frac{\sum_{\ell} w_\ell\,\lvert 1 - \text{RC}_\ell\rvert}{\sum_{\ell} w_\ell},
\qquad w_\ell = \max(V_\ell,\,1\,\text{ml})^{-1/3},
$$

the **size-weighted per-lesion deviation** over *every* lesion label $\ell$ of
*every* validation case (`lesion_each_rc`). The pooled `lesion` region is
activity-weighted — its RC is the big, hot lesions' RC and its hot core is the
single hottest lesion's peak — so small lesions, where the partial-volume
effect is largest and dosimetry needs each one individually, barely registered
before. The exponent $1/3$ (`lesion_size_weight_exponent`) makes a lesion's
weight proportional to its expected partial-volume deficit, which at fixed
resolution scales with surface/volume $\propto V^{-1/3}$: a 1 ml lesion counts
1.0, 5 ml 0.58, 30 ml 0.32. Lesions below 8 voxels (`lesion_min_voxels`,
0.5 ml at 4 mm) are not scored — their RC is noise and, below the system
resolution, not recoverable. Per size class (< 1, 1–5, 5–10, ≥ 10 ml) the
unweighted mean deviation, mean RC and count are reported alongside, so a
study can be re-weighted by class afterwards and the results table falls out
directly. Pooling is over lesions, not over patients: a patient with many
small lesions carries exactly the weight its lesions deserve, without
hand-picking validation cases.

Weights (`optimization.objective_weights`), identical in `search_loss_v8c` and
the re-runnable `search_arch_v7` so the stages compose:

| term | weight | | term | weight |
|---|---|---|---|---|
| `kidney_rc` | 1.0 | | `body_rc` | 0.5 |
| `lesion_rc` | 1.0 | | **`lesion_each_rc`** | **1.5** |
| `kidney_rc_hotcore` | 0.5 | | `body_nmae` | 2.0 |
| `background` | 0.5 | | `false_positive` | 1.0 |
| `*_rc_voxel`, `lesion_rc_hotcore` | 0 | | `kidney_crc`, `lesion_crc`, `global_nmae` | 0 |

The lesion group carries 2.5 against the kidneys' 1.5. Studies up to
`search_loss_v8` (and `search_arch_v7b` as run) scored `kidney_crc` /
`lesion_crc` at 0.5, `global_nmae` at 0.01, no per-lesion term, and
`false_positive` with the kidneys inside its mask; `search_loss_v8b` added the
per-lesion term and the kidney-free false-positive mask but still weighted
`kidney_rc_voxel`, `lesion_rc_voxel`, `lesion_rc_hotcore` and `body_rc_voxel`
at 0.5 each. None of those values are comparable with v8c's. Contrast recovery
was dropped because, with body RC pinned near 1 by `body_rc`, it restates the
region RC; `global_nmae` was never delivered by the evaluator's summary
metrics.

**Why the voxel and lesion hot-core terms went (v8b read-out, 2026-09-17).**
`kidney_rc_voxel` — the mean of $\hat{y}(v)/y(v)$ over kidney voxels above 5 %
of the kidney's peak — read 1.79–1.98 on every finished v8b trial while the
same trials' region-mean kidney RC was 0.98–1.02 and their hot-core RC
0.87–0.90. A ratio of 1.9 with both the mean and the peak recovered can only
come from voxels where the target is small and the prediction is not: spill-in
into the kidney's low-activity voxels. That residual is real, but a mean of
ratios is unbounded above and dominated by the coldest voxels that clear the
floor, so at weight 0.5 the term contributed 0.39–0.49 of totals between 1.19
and 1.37 — about 35 % of the score, with the largest between-trial spread of
any term — and it ranked trial #0 (size-weighted per-lesion RC 0.870) above
trial #11 (0.899) against every lesion term. `lesion_rc_hotcore` and
`lesion_rc_voxel` equalled `lesion_rc` to eight digits on every trial: each
case's lesions share one target activity, so the top-1 % quantile of the pooled
lesion region is the whole region and the per-voxel ratio is the region ratio —
a hidden 2× on `lesion_rc`, not peak sensitivity. `kidney_rc_hotcore` moves
independently of the region RC and stays. All four metrics are still computed
and reported (`rc_lesionmap_hotcore` / `rc_lesionmap_voxel`, §7); they no
longer rank trials.

Three anti-gaming provisions:

* A VOI absent from the whole cohort contributes **zero** penalty, so
  lesion-free patients do not skew the search. A *degenerate* case — the region
  exists but the prediction produced no finite number — instead counts at
  `degenerate_case_penalty = 1.0` (the deviation of RC = 0), so a broken output
  can never read as "no penalty". A degenerate lesion is charged the same way
  inside $\Delta_{\text{lesions}}$.
* The `false_positive` term is the **evaluation** overshoot over body voxels
  with lesion-map label 0, *not* the loss component of the same name.
  `PVCLoss` short-circuits that component to exactly 0 whenever its weight is
  ≤ 0, so a trial that sampled the weight to 0 would otherwise collect the
  penalty term for free — a direct objective leak in any study that searches
  `pvc_false_hotspot_weight` down to 0. Excluding the kidneys matters as much:
  with them inside the mask, every recovered kidney peak was charged as a
  hallucinated hotspot while `kidney_rc` asked for exactly that peak. The term
  stays one-sided on purpose — in non-organ tissue undershoot is not a
  partial-volume failure, overshoot is invented uptake.
* `*_cnr_match` penalises distance from the *target's* CNR rather than
  maximising CNR, which is otherwise gamed by oversmoothing the background
  (computed, weighted 0).

Weights live in the config, so they are stored with every trial and are ablatable
and citable without a code change. A Pareto (multi-objective) mode over the two
penalty groups exists but was not used.

### 11.3 Memory guard

Trials are pre-screened by a closed-form peak-memory model fitted per block depth
(`memory_guard.levels`, coefficients from `scripts/probe_local_memory.py`) against
a GPU budget (159.1 GB for a B200). Architectures the model rules out are pruned
before any allocation, and the prediction is recorded on every guarded trial —
feasible or not — so a finished study carries the memory cost of each
architecture next to its score. OOM-pruned trials are tagged with the failing
worker's VRAM and the full `(filters, blocks, patch, batch)` point, and the
dominance relation over those four monotone axes is used to clamp later
suggestions. When a recorded OOM point makes the whole offered filter range
infeasible, the trial is pruned with an error instead of silently collapsing
`model_num_filters` to its lower bound. A host-RAM OOM fails the trial
(excluded from the sampler) and records no infeasibility point — it says
nothing about GPU memory.

A second guard prices wall-clock time. Some corners fit comfortably in memory
but hit a pathologically slow cuDNN backward: 160 filters at patch 192, batch 2
took 164 s for forward + backward, against 0.79 s for a full step at 224
filters, patch 160 (B200, torch 2.11.0+cu130) — the smaller arithmetic load,
two hundred times slower. `optimization.max_step_seconds` (30 s in
`search_arch_v7`, off by default) prunes a trial whose training step exceeds
the budget once `step_time_warmup_steps` (1) steps are past, and publishes the
overshoot as a second Optuna constraint, so TPE learns the region is unrunnable
without scoring it. It is enforced in single-process runs only: under DDP/FSDP
a raise on one rank would leave the others hanging in a collective.

#### The peak-memory model

> Added (2026-09-19): moved here from the `core/memory_model.py` docstring.

Peak allocation for one forward + backward + Adam step is a closed form in the
four axes a search varies (`f` filters, `L` block depth, `s` patch edge, `b`
batch):

```text
peak_gb(f, L, s, b) = p_L * f**2  +  b * s**3 * (a1_L * f + a0_L)
                      \_________/    \____________________________/
                      parameters +          activations
                      Adam state
```

- **Parameters and Adam state** do not depend on patch or batch size. A UNet's
  parameter count is dominated by its deepest level, whose channel count is
  `f * 2**L`. 3×3×3 conv weights go as in-channels × out-channels, so the term
  scales as `f**2` at fixed depth and by roughly 4× per added level. Adam holds
  the parameter, its gradient and two moments: about 16 bytes per parameter.
- **Activations** are stored per sample, so they scale linearly in batch size.
  The level-0 feature maps dominate, so they scale as `s**3` and linearly in
  `f`. `a0_L` is the `f`-independent remainder (input, output and skip
  bookkeeping at full resolution). Each deeper level adds a geometric tail that
  quarters its own contribution (spatial size /8, channels ×2).

The form was fitted against 81 successful B200 probes spanning blocks 2–4,
patch 192–256, filters 64–256 and batch 1–8. It reproduces every measurement
to within 1e-4 GB, and it predicts a held-out blocks = 5 point (never in the
fit) to 0.004 GB. A caching allocator on a fixed cuDNN algorithm choice is
deterministic, so the residual is quantisation, not noise.

**Every depth is fitted on its own**, including `a0_L`, which is physically the
same quantity at every depth and was once fitted as a single shared value.
Sharing it made the fit fragile. A depth whose measurements do not follow the
form (for example a very deep network whose bottleneck is 3 voxels across,
where padding and algorithm choice stop being negligible) dragged the shared
coefficient, and the damage showed up in the predictions for depths that had
been measured well. Per-depth fits cost one coefficient each and contain the
damage: a bad depth reports a bad residual and is excluded, and the others are
untouched.

The practical consequence is that a memory sweep needs no grid. It needs enough
probes to identify `2 * len(blocks) + 1` coefficients, plus a bisection for the
one genuinely unknown scalar, the device's usable VRAM ceiling
(`scripts/probe_local_memory.py --mode model`).

### 11.4 Two-stage split

`search_l1_v5`/`v6` carried 12 search dimensions; v5 produced only 11 COMPLETE
trials out of 84, which is far too few for TPE to build a useful surrogate over
12 dimensions. The search was therefore split so each stage gets the full budget
over a smaller space:

#### Stage 1 — `search_arch_v7` / study `spectro-exp1-arch-search-v7b`

Architecture searched, **loss fixed**.

| | |
|---|---|
| Search space | `model_num_blocks` 2–5 (step 1); `model_num_filters` 64–128 (step 32); `model_activation` ∈ {relu, leaky_relu, silu}; `learning_rate` 5·10⁻⁶–2·10⁻⁴ (log); `patch_size` ∈ {64, 128, 160, 192}; `batch_size` ∈ {2, 4} |
| Fixed | loss = study `spectro-exp1-l1-search-v4` trial #6 (identical in every trial); L2 terms 0; `one_cycle`, `pct_start` 0.3; `gradient_clip_norm` 0.5; `compile_model` false |
| Budget | `num_epochs` 300; Hyperband `min_resource` 50, `max_resource` 300, `reduction_factor` 3 |
| Equalisation | `reference_patch_size: 192` (§5.4) — required, because patch size is searched |

Two design decisions worth reporting:

* **The loss is pinned to a tuned point, not to plain L1.** Plain L1 is not a
  neutral baseline but a degenerate corner of the loss family (it zeroes Dice,
  `false_hotspot`, `gaussblurred_gradient` and `boundary_rmse`, all of which
  materially shape the prediction), and v5's journal measured it running *against*
  this study's objective. Ranking architectures under it would answer "which
  architecture, trained toward mean reversion, still lands nearest RC = 1", which
  is not the question. Note that the pinned point has `weight_l1_lesion = 0.0049`
  and `weight_l1_kidney = 0.0899`, i.e. the v4 search independently found the same
  "organ L1 fights the RC objective" effect.
* **A bug in the pin.** Before the fix to `OptimizationSearchSpaceConfig`,
  `pvc_weight` and `dice_weight` defaulted to a *live* 0.1–2.0 search range, so
  omitting them from a stage's `search_space` sampled them rather than pinning
  them — swinging the PVC : Dice ratio across a factor of 400 while the stage
  claimed to hold the loss fixed. They are opt-in now. This affects any v7 (not
  v7b) result quoted from before the fix.

**Result** (42 trials, 11 complete, ≈ 155 GPU-h on 2× B200, cancelled 2026-09-07
once TPE had converged): **64 filters × 5 blocks at patch 192, batch 4** wins.
All seven best finished trials had that shape (steady-state score 1.10–1.27 vs.
1.26–1.30 for 128 × 4 and ≥ 1.27 for any smaller patch). Deep-and-narrow beat
every wider net at every depth; activation made no measurable difference (ReLU,
leaky ReLU and SiLU all in the top four); batch 4 finished ahead of batch 2
(1.13 vs 1.20 mean steady state); patch 64 was uniformly bad *and* slow (27
visits/patient).

Three caveats that belong in the results discussion:

1. **Seed noise ≈ architecture effect.** Trials #22 and #23 had identical
   configurations (64×5, SiLU, p192, b4, lr 1.0·10⁻⁴); #22 finished with tail
   1.14, #23 was pruned at epoch 150 with 1.55.
2. **The objective is a noisy minimum (winner's curse).** It scores
   `best_model.pt`, chosen by the *raw* minimum of a noisy validation series, so
   objective ≈ min + ≈ 0.2 for every trial (Spearman 0.95 with the minimum, 0.41
   with the tail mean). Completions should be re-ranked by the last-50-epoch mean,
   not by the reported objective. This is what motivated §9.4.
3. **Rung 50 is uninformative.** Its value has Spearman −0.13 with the final
   objective (a coin flip) at 14 % of the GPU-hours; rung 150 reaches 0.40 but
   trials pruned there cost 58 % of the GPU-hours. Validation noise (mean |Δ| per
   5 epochs): 0.46 (0–50), 0.29, 0.20, 0.07 (150–200), 0.02 (200+); the OneCycle
   LR peak sits at epoch 90.

#### Stage 2 — `search_loss_v8` / study `spectro-exp1-loss-search-v8`

Loss searched, **architecture fixed** to stage 1's winner (64 × 5, leaky ReLU,
patch 192, batch 4 — activation is a free choice, taken from trial #19).

| | |
|---|---|
| Search space | `learning_rate` 5·10⁻⁶–2·10⁻⁴ (log); `lr_scheduler_pct_start` 0.05–0.45; `dice_weight` 0.4–0.8; `pvc_l1_other` 0.1–0.5; `pvc_l1_kidney` 0–0.5; `pvc_l1_lesion` 0–0.25; `pvc_boundary_rmse` 0–0.3; `pvc_false_hotspot` 0–1.5; `pvc_gaussblurred_gradient` 0–1.5; **`pvc_l2_body` 0–10, `pvc_l2_kidney` 0–5, `pvc_l2_lesion` 0–2.5** |
| Fixed | `pvc_weight = 1.0`; architecture, patch, batch; `one_cycle`; `gradient_clip_norm` 0.5 |
| Budget | `num_epochs` 300; Hyperband `min_resource` **60**, `max_resource` 300, factor 3 |
| New | `selection_smoothing_window: 3` (§9.4) |

Rationale for the L2 terms: L1 alone is minimised by regressing toward the local
mean, which undershoots peak activity and drives RC away from 1 — precisely the
quantity the objective penalises. v8 therefore offers the sampler an
error-scaled (squared) ruler per region and lets it find the L1/L2 trade-off
rather than assuming one.

Rationale for dropping `pvc_weight` from the space: `PVCLoss` anchors
`weight_l1_body` at 1.0, so `pvc_weight` only sets the PVC : Dice ratio that
`dice_weight` already sets, and the leftover overall scale is absorbed by the
searched learning rate. Fixing it removes a non-identifiable direction TPE would
otherwise spend budget mapping.

Both stages state `full_volume_inference: true` and `val_after_training: true`
explicitly, even though these are schema defaults, so that a future default
change cannot silently split the two stages' scoring.

#### Stage 2 restarts — `search_loss_v8b` → `search_loss_v8c`

`search_loss_v8b` (study `spectro-exp1-loss-search-v8b`, 2026-09-14 → 17)
restarted v8 under the repaired objective of §11.2 with a single ASHA rung at
epoch 180 and three bounds widened. Its warm start
(`scripts/warm_start_study.py --enqueue`) was never run and only one worker
ever ran, so its first ten trials were TPE's random start-up. Fifteen trials in
(5 complete, 8 pruned, 1 failed, 1 running) the read-out found four faults,
none visible from the values alone; `search_loss_v8c` is the restart:

| | v8b | v8c |
|---|---|---|
| `kidney_rc_voxel`, `lesion_rc_voxel`, `lesion_rc_hotcore`, `body_rc_voxel` | 0.5 each — the first ≈ 35 % of the score and a spill-in artefact, the lesion pair a hidden 2× on `lesion_rc` (§11.2) | 0 |
| Trial value | raw post-training pass of `best_model.pt` (#0: 1.194 against a smoothed minimum of 1.277) | smoothed selection value at the selected epoch (§9.4) |
| Regularisation | none (`weight_decay` did not exist as a field) | `weight_decay` 10⁻⁶–10⁻¹ (log) under AdamW, pinned in the experiment preset |
| `pvc_l1_lesion` | 0–0.25 (the two best trials on the lesion terms at the cap) | 0–0.5 |
| Warm start | not run | v8's four best by steady state and all five v8b finished trials, each queued at `weight_decay = 10⁻⁶` (`--set`) |
| Per-trial curves | discarded with the trial dir | kept in `trial_traces/` (§11.1) |

The regulariser is there because every finished v8b trial reached its smoothed
minimum between epochs 180 and 250 and then rose by 0.10–0.15 while the
one-cycle learning rate annealed to zero — the signature of overfitting in the
low-LR tail. The tier-2 train/val gap (`train_val_gap/loss_total`, source 2)
and `train/weight_norm` are logged so decay-as-compression can be told from
decay-as-underfitting without tier-1 patch validation.

v8b could not be re-scored onto v8c's weights instead of retrained, although
its loss, data and architecture are identical: a search trial never flushes
its per-epoch metrics to the catalog, and its output directory — including the
grokking trace — was deleted at trial end, so only the journal's per-epoch
totals and the five finished trials' final terms survived. From v8c on every
trial keeps its traces (§11.1). The five v8b configurations re-run in v8c
double as a seed-noise measurement: each re-run's `final_eval_objective` is
the same statistic as v8b's own final pass re-scored under v8c's weights
(#0 0.675, #11 0.682, #7 0.719, #3 0.743, #10 0.759), so the pair differences
bound how finely the stage can rank.

v8b's single worker also slowed from ≈ 57 s/epoch (trials 0–11) to 67, 191 and
≈ 3600 s/epoch on trials 12–14 with identical code and architecture; the cause
was not established from the journal. v8b, v8 and v7b objective values are not
comparable with v8c's, nor with each other.

### 11.5 Retrain

The winning configuration is then retrained at full length (1000 epochs) on
`jobs-gpu-long`. `scripts/write_retrain_config.py` builds the retrain **on the
search experiment preset**: every value the search pinned — model, fixed loss
weights, patch and batch size, LR schedule shape and peak, validation cadence,
selection smoothing, objective weights and `prune_metric` — is copied, the best
trial's parameters are injected (an unmapped parameter is fatal,
`--allow-unmapped` to override), and the retrain template may only change
length, patience, output directory, tracking and evaluation extras; any other
key in it is rejected. A one-cycle schedule over 1000 epochs is therefore the
trial's schedule stretched, with the same warm-up fraction and peak, and
`best_model.pt` is selected on the same objective as in the search.

**Before 2026-09-14** the parameters were injected into a standalone template
instead, which silently replaced the search's pins: `exp1_l1_retrain.yaml` set
`max_lr_factor: 1.0` (searches: 10.0), `pct_start: 0.025` (0.3), batch 8 and
patch 128, and selected its checkpoint on the validation loss.
`exp1_l1_retrain_from_journal.yaml` (v4 trial #6) is such a retrain: peak LR
1.308e-5 against the trial's 1.308e-4.

---

## 12. Configuration of the runs

### 12.1 The four presets

| | `hyper_l1_v4_best_…_body_masked` | `hyper_l1_v4_t96_best_…_body_masked` (+ `_t48h/_t72h/_t168h/_all_timepoints`) | `search_arch_v7` | `search_loss_v8` |
|---|---|---|---|---|
| Source trial | v4 #6 | v4 #96 | — (searches arch) | — (searches loss) |
| Filters × blocks | 128 × 5 | 128 × 5 | **searched** 64–128 × 2–5 | 64 × 5 (pinned) |
| Activation | relu (default) | relu (default) | **searched** | leaky_relu |
| BatchNorm | false (InstanceNorm) | false | false | false |
| Patch / batch | 192³ / 4 | 192³ / 4 | **searched** {64,128,160,192} / {2,4} | 192³ / 4 |
| Epochs | 1000 | 1000 | 300 | 300 |
| LR | 1.3083·10⁻⁵ | 2.1330·10⁻⁵ | **searched** 5·10⁻⁶–2·10⁻⁴ | **searched** |
| Scheduler | one_cycle, `pct_start` 0.3 | one_cycle, `pct_start` 0.3 | one_cycle, `pct_start` 0.3 | one_cycle, `pct_start` **searched** |
| Grad clip | 0.5 | 0.5 | 0.5 | 0.5 |
| Early stop | 500 | 500 | — (Hyperband) | — (Hyperband) |
| Cropping | smart, 192³ | smart, 192³ | smart, `reference_patch_size` 192 | smart, 192³ |
| `zero_outside_body` | true | true | (base: false) | (base: false) |
| `region_normalized_l1` | **false** (legacy) | **false** (legacy) | true (default) | true (default) |
| Validation cadence | schema default | schema default | every 5 epochs | every 5 epochs |
| Selection smoothing | 1 | 1 | 1 | **3** |
| Test evaluation | yes | yes | no | no |
| Target | `smi_map` | `smi_map` | `smi_map` (auto) | `smi_map` (auto) |

### 12.2 Loss weights of the two trained presets

| weight | v4 trial #6 | v4 trial #96 |
|---|---|---|
| `pvc_weight` | 1.147791 | 1.310507 |
| `dice_weight` | 0.540129 | 0.507280 |
| `pvc.weight_l1_body` | 1.0 (anchor) | 1.0 (anchor) |
| `pvc.weight_l1_other` | 0.288628 | 0.203667 |
| `pvc.weight_l1_kidney` | 0.089898 | 0.071059 |
| `pvc.weight_l1_lesion` | 0.004942 | 0.000304 |
| `pvc.weight_boundary_rmse` | 0.088605 | 0.010342 |
| `pvc.weight_false_hotspot` | 0.787682 | 0.669879 |
| `pvc.weight_gaussblurred_gradient` | 0.778983 | 0.461094 |
| (searched `warmup_fraction`) | 0.088394 | 0.071000 |

Objective (minimised, recovery + denoise): **4.9456** for #6 vs. **4.3574** for
#96 (recovery 4.0972 → 3.8355, denoise 0.8484 → 0.5219). Architecture, batch,
patch and scheduler are identical in both trials — the search had converged on
that region; the entire gain comes from the loss balance (the denoising side got
cheaper while the overall `pvc_weight` rose and the LR moved up ≈ 1.6×).

Both presets are kept side by side, untouched, so their already-trained runs stay
reproducible and comparable head to head.

> Reported caveat on `false_hotspot` / `gaussblurred_gradient`: the #6 preset's
> header asserted that these two must stay in the 0.70–0.85 band or the network
> hallucinates uptake. Trial #96 sits below that band (0.67 / 0.46) and scores
> better on *both* penalty components, so the band was a trial-#6-shaped
> observation, not a law. Predicted volumes should still be inspected for
> spurious hot spots.

### 12.3 Timepoint variants

`_t48h`, `_t72h`, `_t168h` are identical to the `t96` preset except for
`data.training_data` (a per-timepoint dataset) and `data.output_dir`.
`_all_timepoints` pools every timepoint into one dataset. Because the
normalisation statistics are computed per dataset and fingerprinted (§3.2), each
variant carries its own scale and its own `normalization_stats.yaml`.

---

## 13. Reproduction

```bash
# environment
uv sync

# validate a composition without training (fails fast on any typo)
uv run spectro validate +experiment=search_loss_v8c

# verify the dataset against the volume schema before the first run
uv run spectro check-data data=auto --mode full

# train a reference model
uv run spectro train +experiment=archived/hyper_l1_v4_t96_best_unet_smi_map_body_masked_all_timepoints

# run a search (SLURM array of workers against one journal)
./run_search_b200_2gpu.sh search_loss_v8c

# evaluate an existing checkpoint
uv run spectro infer-eval +experiment=eval_exp1
```

A bare first argument is preset shorthand: `spectro train exp1` ≡
`spectro train +experiment=exp1`. Every config-driven command validates the
composed configuration against `ExperimentConfig` before any compute starts, so
a typo fails at compose time rather than 30 s into a SLURM job. The fully
resolved configuration is persisted as `config.json` next to the checkpoints, so
a run can always be replayed from what it actually ran with.

---

## 14. Summary of caveats to carry into the thesis

1. **Constant density channel before 2026-08-28.** All `hyper_l1_v4_*` runs
   trained before the `rho_map` window fix are effectively single-channel models
   (§3.3). Not comparable with post-fix runs.
2. **Loss not actually pinned in `search_arch_v7` (pre-fix).** `pvc_weight` and
   `dice_weight` were sampled, not pinned, swinging the PVC : Dice ratio by a
   factor of 400 (§11.4). v7b is the valid stage-1 study.
3. **Winner's curse in the reported objective.** It scores a checkpoint chosen by
   the raw minimum of a noisy validation series; re-rank by the tail mean
   (§11.4). Addressed prospectively by `selection_smoothing_window` in v8.
4. **Seed noise is of the same order as the architecture effect** in stage 1
   (§11.4) — architecture conclusions should be stated as "dominates the
   steady-state band", not as a point estimate.
5. **`warmup_epochs` is inert under `one_cycle`** (§8.2); a 1000-epoch retrain of
   a 300-epoch trial is a longer schedule of the same shape, not a replay.
6. **Legacy L1 denominator.** The `hyper_l1_v4_*` presets set
   `region_normalized_l1: false` to reproduce their trials; the effective body/
   other L1 weight is therefore patch-composition-dependent (§7.2). The search
   stages use the corrected default.
7. **Peak recovery must be reported via `rc_*_hotcore` / `rc_*_voxel`.**
   Region-mean RC is peak-blind and reads ≈ 1 even when hot cores are destroyed
   (§3.1, §9.2).
8. **`global_nmae` was never charged before 2026-09-14.** The optimizer read a
   key the evaluator never emitted, so the 0.01 weight of every earlier study
   multiplied a hard zero. Negligible next to `body_nmae` 2.0, but earlier
   objectives omit the term.
9. **Input-vs-output deltas before 2026-09-14 are unreliable.** They subtracted
   unpaired cohort means and scored a body-masked input (leakage 0 by
   construction), overstating improvement (§10.3).
10. **Retrains generated before 2026-09-14 ran a different recipe than their
    trial** — a tenth of the peak LR, another warm-up, batch and patch size,
    selection on the validation loss (§11.5). Do not report them as the
    trial's full-length counterpart.
