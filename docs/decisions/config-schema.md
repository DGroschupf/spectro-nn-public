# Config schema decisions

> **Status:** Living record · **Audience:** anyone changing a config default.

Why defaults and fields in `src/spectro_nn/config/experiment.py` are what they
are. The schema itself states each field's contract (`spectro manual` renders
it); this page keeps the evidence and history behind the non-obvious ones.

## Model

### Shorthand fields win over the sub-config block

`model.num_blocks=3` is copied into every sub-config and overrides it. Every
`configs/hydra/model/*.yaml` writes its sub-config block explicitly, so if the
nested value won, the shorthand could never take effect. It used to: a CLI depth
ablation (`for d in 2 3 4 5; do spectro train ... model.num_blocks=$d`) produced
four identical models whose `config.json` files looked different, and led to the
conclusion "depth has no effect on RC". Only keys present at the top level are
copied, so a group default never overrides an explicit nested value, and no
shipped config uses the shorthand form. The Optuna path writes the sub-config
directly and is unaffected.

### UNet: InstanceNorm and inplace activations

BatchNorm's running statistics are unstable at the small batch sizes that 128³
patches allow, which blurs 3D intensity regression at evaluation, hence
`use_batchnorm: false`. `unet.activation` offers only inplace-capable functions
so that switching one never moves the out-of-memory frontier a search space was
built around (GELU has no inplace form). `relu` reproduces every run made before
the field existed.

### SwinFIR window 4

4×4×4 = 64 tokens per window, 8× cheaper attention than SwinIR's 8×8×8. The
spatial-frequency block's FFT branch already sees the whole patch, so the window
only has to model local structure.

## Losses

### `region_normalized_l1`

The body and outside-body L1/L2 terms average over the region's own voxels, so a
body term means "per-voxel error inside the body" whatever share of the patch the
body covers. The legacy denominator (the whole patch) made the effective body
weight scale with each batch's body fraction: a patch that is 30 % body weighted
the body term at 30 % of an all-body patch. `false` is kept only to reproduce the
`hyper_l1_v4` presets, whose weights were searched that way.

### L2 terms

L1 weights every voxel error equally and is minimised by predicting toward the
local mean, which undershoots peak activity and drags RC below 1 — the deviation
`search_l1_v6` fought. L2's gradient scales with the error, so it pushes hardest
on the hot voxels where the undershoot lives. The cost is noise sensitivity: on
background scatter it chases outliers, which is why `weight_l2_other` exists but
was left out of the `search_l1_l2_v7` space.

### `dice_reduction: batch`

`batch` pools every voxel into one ratio, which weights each sample by the square
of its activity; on a mixed-timepoint dataset the cold late timepoints barely
reach the term. `per_sample` fixes that, but every run and study before the field
existed used `batch`, so it stays the default.

## Normalization

`clip_to_unit_range` is off because lesion and kidney peaks sit well above the
99.x percentile; clipping would cap the target at the percentile scale and the
network could never learn the hot cores. `use_body_mask` keeps background air —
a large mass of ~0 values — from pulling the percentile down.
`share_input_target_scale` uses one scale for input and target (both kBq/ml), so
physical-space RC does not depend on two independent round trips.

## Training

### `optimizer_type` and `weight_decay`

The defaults (plain Adam, no decay) reproduce the behaviour before these fields
existed. Torch's Adam folds L2 into the gradient, where the second-moment
estimate divides it, so the effective decay varies per parameter and the
coefficient means something else than every published AdamW number;
`build_optimizer` warns on that pairing. Decaying a normalisation gain rescales
the layer's output instead of penalising complexity, hence
`weight_decay_skip_norm_and_bias`.

### `init_from_checkpoint` is not `--resume`

A resume continues one run: config from its `config.json`, optimizer moments,
LR schedule and RNG restored, same output directory. Fine-tuning is the opposite
on every count — new dataset, fresh optimizer and schedule, own output directory
— and only the weights carry over. The adapter fits percentile scales per
dataset, so a synthetic pretraining and a real fine-tune would normalise
differently; `docs/synthetic_pretraining.md` pins both phases to one set of
scales.

### `compile_model: true`

The fixed-shape 3D UNet training pass is compute-bound, where `torch.compile`
gives roughly 20-40 % throughput; the one-time warm-up is negligible against
multi-hour runs. The sliding-window evaluator stays eager because its varying
shapes would trigger recompilation.

### `resume_checkpoint_every`

The resume bundle is weights + Adam moments + scheduler/scaler/RNG, about 3× the
parameter bytes: ~5.6 GB per write at 470 M parameters. On the cluster (job
4211888) that was 45 s of a 2.5 min epoch, ~30 % of wall time, with two array
workers writing to the same filesystem. Search trials set it to 0: their
checkpoints are deleted at trial end and a preempted trial is pruned, not
resumed.

## Cropping

### `patch_geometry: z_slider`

This cohort's in-plane matrix is a constant 204×204 while z spans 177-383
(`scripts/dataset_shape_stats.py`). A cubic patch crops the one pair of axes with
nothing to select: at patch 192 it leaves 12 voxels of in-plane freedom, two
crops of the same patient overlap by at least 94 % and `foreground_prob` has
nowhere to aim. (160, 204, 204) is 6.66 Mvox against a cubic 192's 7.08 Mvox —
cheaper, with the full in-plane field of view and 47 voxels of real z-jitter.
`z_slider_inplane` exists because the search pre-flight builds its dummy batch
before any volume is loaded; too small a value lets a trial pass pre-flight and
then run out of memory on real data.

### `reference_patch_size`

An epoch is one crop per patient, so the data seen per epoch scales with patch
volume. Searching patch size against a fixed epoch budget therefore compares
architectures fed very different amounts: at a 192 reference, a 64 patch sees
3 % of the data and loses for that reason alone, with Hyperband's early rungs
making it worse. Visiting each patient `round(reference³ / crop_volume)` times
holds voxels per epoch roughly constant.

## Evaluation

### Validation is full-volume and every trial refreshes on the same schedule

Validation is one seam-free full-volume inference per case, measured like the
final evaluation, so two passes on the same weights agree bit for bit. Every
search trial refreshes on the same `validate_every_n_epochs` schedule, so the
values Hyperband compares at a rung were produced the same way.

### `selection_smoothing_window`

In `search_arch_v7b` a single validation pass jumped by 0.2-0.5 between checks
during the first 150 epochs while the finished trials spanned only 0.18. The raw
minimum crowned the luckiest dip (objective = min + ~0.2 in every trial; rank
correlation 0.95 with the minimum, 0.41 with the plateau) and the pruner cut on
noise. The median over the last N fresh passes removes that.

### Tier-1 fast validation

Full-volume validation is expensive, and a sparse signal made the LR schedule,
early stopping and the train/val gap read a number that only moves every N
epochs. Tier 1 runs one fixed, deterministic patch per patient every epoch, so
the curve is comparable epoch to epoch and `gap/...` compares like with like. It
is loss-only and never influences selection; `Trainer._select_prune_metric`
asserts that.

### Retired fields

`compute_psnr` and `compute_pvc` never had an implementation. Every run started
before their removal still carries them in `config.json`; under
`extra="forbid"` that would make those runs unresumable, so they are stripped
with a warning while genuine typos still fail.

## Optimization

### `prune_reference_loss`

Without it the pruner receives `val/loss_total`, the composite loss under the
trial's own sampled weights, which is not comparable between trials: small
sampled weights score small for free. On study `spectro-exp1-l1-search-v4` the
reported value correlated with the sampled `pvc_l1_lesion_weight` at ρ = +0.73
and with the final objective at ρ = +0.07 (n = 9, p = 0.86).

### `prune_metric`

`reference_loss` is consistent across trials but measures L1, which is minimised
by undershooting activity — the opposite of what an `|1 - RC|` objective
rewards. On `search_l1_v5` the rung metric ran against the study objective
(ρ = -0.39/-0.58/-0.51 at rungs 25/75/225), so Hyperband kept the trials that
finished worse. `objective` ranks on the study objective itself. Its predecessor
`recovery` ranked on a sub-sum (RC terms + body NMAE); on `search_loss_v8` the
terms it left out moved the final score by 0.15-0.27 and decided about half of
the ranking. `recovery`/`recovery_full_volume` remain accepted so earlier
studies' configs still compose, but they now select the full objective.

### `max_step_seconds`

A guard against corners whose backward pass is pathologically slow on the current
CUDA/cuDNN build while fitting in memory. On B200 / torch 2.11.0+cu130
(`scripts/probe_bwd_one.py`), 224 filters at patch 160 took 0.79 s per step
while 160 filters at patch 192 — less arithmetic — took 164 s for
forward+backward. `cudnn.benchmark`, `channels_last_3d` and the activation do not
change it, and the memory guard cannot see it. Unchecked, such a trial turns a
1.6 min epoch into 2.8 h and never reaches a Hyperband rung. The overshoot is an
Optuna constraint, not a bad objective value: the corner is infeasible on this
machine, not bad.

### `memory_guard`

A search space wide enough to be interesting otherwise has to be shrunk until its
worst corner fits, so every shallow trial inherits the deepest trial's filter
cap. Sampling pre-validated (patch, filters, batch) tuples as one categorical
removes the cap but fuses the axes, and per-parameter importances stop meaning
anything. The guard keeps every axis real: the closed form prices the sampled
trial in microseconds, and the overshoot goes to TPE's infeasible bucket
(`optuna.samplers._tpe.sampler._split_trials`) instead of the objective model.

### Search-space defaults

Loss-weight ranges default to `None`. `pvc_weight` and `dice_weight` used to
default to a live 0.1-2.0 range, which silently sampled them in every study that
did not list them and turned the architecture-only `search_arch_v7` into one
where the PVC:Dice ratio also swung 400×. `PVCLoss` pins `weight_l1_body` as its
anchor, so a searched `pvc_weight` next to a searched `dice_weight` adds nothing
the ratio does not already express.

`warmup_fraction` is read only by `warmup_cosine`; search v4 spent one of
fourteen dimensions tuning it for `one_cycle` trials. `lr_scheduler_pct_start`
is the `one_cycle` control.

For `weight_decay`, do not transplant grokking-literature magnitudes: Kataria
(2026) reports a band around λ ∈ [0.3, 1.0] for AdamW on small MLPs doing
modular arithmetic, collapsing again at λ = 3.0. Dense voxel regression over 3D
volumes is a different regime; search 1e-6..1e-1 on a log scale.

### `false_positive` excludes the kidneys

The term is the mean positive residual over body voxels that are neither kidney
nor lesion. Kidneys used to be inside that mask, which charged every recovered
kidney peak as a hallucinated hotspot.
