# Synthetic pretraining and fine-tuning

> **Status:** Current · **Audience:** anyone pretraining on `spectro synth`
> corpora or fine-tuning on the real cohort.

```bash
# 1. Make training data — seconds per case, no SIMIND, no cluster
spectro synth /path/to/data --name synth_grok --cases 48

# 2. Pretrain on it
spectro train +experiment=synth_grok_probe \
  data.training_data_root=/path/to/data data.training_data=synth_grok

# 3. Fine-tune on the real cohort from those weights
spectro train +experiment=finetune_real \
  training.init_from_checkpoint=<pretrain_output_dir>/checkpoints/best_model.pt
```

**Read [§2, the normalisation caveat](#2-the-caveat-normalisation) before step 3.**
It is the one thing that silently breaks the transfer, and when it bites it
looks like the fine-tune failed rather than like a units problem.

This document is about making the data and moving the weights. Reading the
result — regimes, the compression rate, tuning lambda — is
[grok.md](grok.md).

---

## 1. Generate a corpus

```bash
spectro synth /path/to/data --name synth_grok --cases 48 --size 96
```

Seconds per case. No SIMIND, no cluster, no database. It writes
`/path/to/data/synth_grok/{train,val,test}/*.npz` in exactly the format the
real corpus uses — same keys, same dtypes, same 4 mm isotropic grid — so it
trains with no change beyond pointing `data.training_data` at it.

**The default is noise-free, and that is deliberate.** Only an exactly
invertible operator has a provably-correct solution for a network to converge
on, which is the precondition the grokking question depends on. Once the
question shifts from *does it grok* to *does it transfer*, add noise:

```bash
spectro synth /path/to/data --name synth_pretrain --cases 512 --counts-per-ml 200
```

Other knobs worth knowing:

| Flag | Default | Why that default |
|---|---|---|
| `--voxel-mm` | `4.0` | What the sibling pipeline resamples to (`co_registration_default.yaml`). A different grid teaches the wrong voxel↔mm relationship. |
| `--fwhm-mm` | `10.0` | Midpoint of the real system's 8–12 mm FWHM (`spectro:docs/methods.md:196`). |
| `--recovery-iterations` | `0` | `0` matches a `BLUR_NONE` reconstruction. Raise it only if the fine-tuning corpus was reconstructed *with* the collimator blur model. |

Activities are drawn from the measured Lu-177 PSMA cohort table
(background / kidney / bone metastases, per post-injection timepoint), cycling
t24→t48→t72→t168 across cases so the corpus spans the same contrast range the
real dataset does.

---

## 2. The caveat: normalisation

The adapter fits its percentile scales **per dataset** and persists them as
`normalization_stats.yaml` in the run's `output_dir`, keyed by a fingerprint of
the train split. A synthetic pretraining and a real fine-tune therefore
normalise their inputs by *different* scales by default, and the transferred
weights see a shifted input distribution. The transfer then looks like it
failed, when what actually happened is that the units moved underneath it.

Pin both phases to the real cohort's scales:

```bash
# 1. Make the real cohort's scales exist (any completed real run has them).
REAL=/path/to/outputs/exp1-l1-best-v4-t96
SYNTH=/path/to/outputs/synth-grok-probe

# 2. Copy them into the pretraining run's output dir BEFORE it starts,
#    and drop the fingerprint so the artifact is not rejected for belonging
#    to a different dataset.
mkdir -p "$SYNTH"
grep -v '^dataset_fingerprint:' "$REAL/normalization_stats.yaml" > "$SYNTH/normalization_stats.yaml"
```

The artifact is only rejected when a *stored* fingerprint disagrees with the
current one; absent, it is accepted as-is
(`adapters/npz_nifti_adapter.py`, `_artifact_is_current`). Both phases then
share one set of scales, which is the only condition under which the
pretrained weights mean the same thing in both.

---

## 3. Pretrain, then fine-tune

```bash
# Pretrain (the probe preset; long, constant LR, no early stopping)
spectro train +experiment=synth_grok_probe \
  data.training_data_root=/path/to/data data.training_data=synth_grok

# Fine-tune on the real cohort from those weights
spectro train +experiment=finetune_real \
  training.init_from_checkpoint=$SYNTH/checkpoints/best_model.pt
```

`init_from_checkpoint` loads **weights only** — no optimizer moments, no
schedule, no epoch counter. That is what makes it a fine-tune rather than a
resume. It is not `--resume`, which continues one run in the same output dir
with its own config read back from disk.

A missing checkpoint file is a hard error. Training from a random init when the
config asked for pretrained weights would produce a plausible-looking run whose
entire premise is wrong, and nothing downstream would reveal it.

The architecture must match: `init_from_strict` (default `true`) rejects a
checkpoint whose shapes differ rather than half-initialising the network.

---

## 4. Watch the regime

```bash
spectro grok /path/to/outputs/synth-grok-probe
```

or the **Grokking** tab in `spectro ui`, which refreshes live.

Both read `checkpoints/grokking_trace.jsonl`, which the trainer appends one
line per epoch — a sidecar rather than the catalog, because the catalog's
per-epoch metrics are held in memory and flushed once at `end_run()`, so
nothing is readable there while a run is in flight.

The regimes, what each is telling you, the compression rate, what the
projection is and is not, and how to tune `weight_decay`: [grok.md](grok.md).
Not repeated here, so the two cannot drift apart.

---

## 5. What the analytic corpus is not

It reproduces the partial-volume effect: a Gaussian of the system FWHM is what
smears a hot kidney into its surroundings and hollows out a small lesion, and
undoing that is the task.

It does not reproduce the residual of a real reconstruction. Against the
current training data — OSEM-PQUAD, 20 iterations, blur model
`BLUR_SYMBIA_LU177_MELP_COLLI2ROR_PAPER2016` — the network's input is *already*
partially resolution-recovered, so what remains is not a Gaussian convolution
of the truth. It carries edge overshoot from the recovery, an
iteration-dependent noise texture, and scatter and attenuation residuals.

**The gap narrows sharply against a `BLUR_NONE` reconstruction**, where the
recon does geometry, attenuation and scatter and leaves resolution entirely to
the network. The sibling repo now carries two such arms —
`full_pipeline_auto_noblur` (blur model dropped, PQUAD penalty kept) and
`full_pipeline_auto_plain` (both dropped) — and analytic pretraining transfers
much better to either than to the resolution-recovered chain.

For a corpus with the real physics rather than an approximation of it, the
sibling repo's `phantom_simind` workflow runs generated maps through the
identical SIMIND chain. Two things must be aligned first: set
`phantom_prep.simulation.total_photons` to `4.0e8` (the phantom workflows ship
`1.0e9`; the real data uses `4.0e8` per `simind_prep_default.yaml`), and supply
`smi_map` plus a `ct` — those are the only required inputs, everything else is
derived.

### Why a noise-free operator (for the grokking probe)

> Added (2026-09-19): moved here from the `core/pvc_forward.py` docstring.

Only a noise-free analytic operator is exactly invertible, so only there does a
provably correct solution exist for the network to converge on. The grokking
literature's modular-arithmetic setting satisfies that precondition, and a
noisy inverse problem does not. With noise in the data the "correct" mapping is
not a function, generalisation saturates below perfect, and a delayed jump to
exactness cannot occur even in principle. `counts_per_ml=None` (the default)
is the exactly invertible case. The other knobs walk the data away from it on
purpose, so the distance at which the phenomenon disappears can be measured.
Weights pretrained here learn "invert a known blur", a related but not
identical task to cleaning up a resolution-recovered OSEM reconstruction. They
are a starting point for fine-tuning on real pairs, never a substitute.

### Physical constants of the forward model

Every number is taken from the sibling `spectro` repository (`spectro:` paths), not invented:

| Quantity | Value | Source in the sibling repo |
|---|---|---|
| Grid | 4.0 mm isotropic (`DEFAULT_VOXEL_MM`) | `spectro:co_registration_default.yaml`, `target_isotropic_spacing_mm` |
| System resolution | 8–12 mm FWHM; default 10.0 mm | `spectro:docs/methods.md` ("SPECT resolution is approximately 8–12 mm FWHM") |
| Resolution floor | about 3.8 mm: the detector's intrinsic 0.38 cm, added in quadrature with the collimator term | `spectro:docs/simind_center.md`. Smaller `fwhm_mm` values are accepted, because tests need cheap blurs. |
| FWHM → σ | `sigma = FWHM / (2 * sqrt(2 * ln 2)) = FWHM / 2.3548` | `spectro:docs/methods.md` |
| Activity unit | kBq/ml, rounded to whole kBq/ml and stored as int16 | so sub-1 kBq/ml structure in a hand-made phantom is below what the real corpus can express |

The real chain is SIMIND (Lu-177, Siemens Symbia, MELP collimator, 208 keV)
followed by OSEM-PQUAD with resolution recovery (20 iterations, penalty β = 0.05),
at hours per case. The analytic operator runs in seconds. It uses numpy and
scipy only, because a corpus generator that pulls in torch and a CUDA context to
blur a 128³ array costs more to start than to run. `core/filters.py` has a torch
`gaussian_blur3d` for the loss path, deliberately not reused (wrong array
library), with compatible conventions (see `_blur_fixed_fwhm`).

### Digital phantoms for the SIMIND chain

> Added (2026-09-19): moved here from the `core/phantoms.py` and
> `io/phantom_nifti.py` docstrings.

`spectro synth` blurs analytically. The phantom path instead manufactures the
two inputs the real Monte-Carlo chain consumes (an activity map and a
density/CT pair) and hands them to the sibling repo's `phantom_prep` stage,
exactly where a patient's ingested maps would enter. The collimator, scatter
and reconstruction are the same, and only the anatomy is synthetic.

- **Activity values come from the measured cohort**, not from intuition. They
  use `spectro:configs/reference/activity_concentrations.yaml`
  (n = 5 patients, four timepoints), drawn with the same uniform-integer rule
  the patient pipeline uses. The HU written is the exact inverse of the
  bilinear fit that pipeline applies. A phantom with plausible geometry but the
  wrong concentrations teaches a mapping that has to be unlearned on real data.
- **int16 quantisation matters.** `smi_map` is int16 kBq/ml because SIMIND's
  source map is. At 168 h the background is 1.75 ± 0.82 kBq/ml, so the cohort
  spread collapses onto {1, 2, 3}, and the lungs (a fraction of that) round to
  0. Check the phantom's `meta` for the pre-rounding draws before concluding
  that a late-timepoint phantom is flat.
- **The file names are the wiring.** The sibling repo's `nifti_maps` assigns
  each NIfTI its role from whole tokens of the file name (`smi`, `rho`, `ct`,
  `lesion`, `seg`, `body`). A name without a matching token falls through to a
  guess from the voxel range. A density map guessed as an attenuation map is a
  plausible-looking physics error that survives the whole chain, so
  `io/phantom_nifti.py`'s `FILE_NAMES` is load-bearing.
- **The axis order is reversed on disk.** In memory a volume is `(z, y, x)`
  with `z = 0` cranial (`+y` anterior, `+x` patient-left). On disk it is
  canonical `(x, y, z)` with `z = 0` at the feet and a positive-diagonal
  affine, mirroring the sibling's `write_nifti_zyx`. Got wrong, the phantom
  simulates head-to-foot inverted, which reconstructs and trains perfectly well
  and is wrong.
- **4 mm isotropic is a contract**, because the chain's co-registration
  resamples to 4.0 mm. Another grid would interpolate the int16 activity map
  and the label map, so a non-4 mm phantom is refused.
- `phantom.json` beside the volumes records `Phantom.meta` and the
  `PhantomSpec` that produced them (seed, timepoint, draws), so every
  synthetic case can be regenerated.
- The phantom code is numpy-only. The two constant sets it copies (the label
  conventions of `core/labels.py` and the sibling's HU fit) are pinned against
  their originals by `tests/core/test_phantoms.py`.

