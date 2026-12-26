# Grokking: the whole loop in three commands

> **Status:** Current · **Audience:** anyone judging whether a run memorises,
> generalises or underfits, or tuning weight decay.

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

Watch it, live, while step 2 runs:

```bash
spectro grok <pretrain_output_dir>          # or the Grokking tab in `spectro ui`
spectro grok <pretrain_output_dir> --json   # same thing, for a script
```

**Before step 3, read [§ The normalisation trap](#the-normalisation-trap).** It is
the one thing that silently breaks the transfer, and it looks like the
fine-tune failed rather than like a units problem.

Data generation is covered in [synthetic_pretraining.md](synthetic_pretraining.md);
this document is about reading the result.

---

## What is actually being asked

A run whose training loss has gone flat looks identical from the loss curve
whether it has memorised the training set and is on its way to generalising,
or has simply been decayed into underfitting. The weight-norm trajectory, read
together with the loss, is what separates them — which is why the trainer logs
both every epoch.

The phenomenon, as arXiv:2609.10657 describes it: a network first memorises
its training set perfectly, then — after continued training *with weight
decay* — abruptly generalises. The delay between the two spans orders of
magnitude depending on hyperparameters. Memorisation has to **succeed** first;
weight decay then makes that solution expensive rather than impossible.

### Three preconditions, and where this repo stands on each

| Precondition | Status here |
|---|---|
| A provably-correct solution must exist | Only on a **noise-free analytic** corpus. `spectro synth` defaults to noise-free for exactly this reason; `--counts-per-ml` destroys the property. |
| The training set must be memorisable | That is why `synth_grok_probe` uses a deliberately small corpus against a 128×5 UNet. Small is the precondition, not a mistake. |
| There must be a compression force | `weight_decay`. It did not exist in this repo before, so every run predating it reports `unregularised`. Turn it on with `+experiment=hyper_l1_v4_t96_best_unet_wd` (the reference config, AdamW, lambda 0.01) or by setting `training.optimizer_type=adamw training.weight_decay=...` on any run. |

---

## Reading the report

```
regime:  compressing

Training loss has plateaued while the weight norm keeps falling.

  memorisation onset (T_mem)   412
  weight-norm ratio            0.63
  compression rate (per epoch) 8.10e-03
  projected transition         1180
  observed transition          n/a
```

| Field | What it is |
|---|---|
| `memorisation onset (T_mem)` | First epoch from which the training loss stays inside a tolerance band of its running minimum. The regression analogue of "train accuracy > 99 %". |
| `weight-norm ratio` | ‖θ(t)‖ / ‖θ(T_mem)‖. Undefined before T_mem. |
| `compression rate` | Least-squares slope of −ln‖θ‖ against epoch over the trailing window. Positive means compressing. **This is the headline number.** |
| `projected transition` | Extrapolation of that rate to the top of the 0.3–0.5 ratio band. |
| `observed transition` | Largest relative improvement in the selection metric after T_mem, when it clears a threshold. |

**Why the rate and not the norm.** The same work found the absolute norm at the
transition essentially uninformative (Spearman ρ = 0.06) while the *rate* of
compression predicted where the transition fell. Reporting the norm as the
headline would be reporting the number that did not work.

### The regimes

| Regime | What it is telling you | What to do |
|---|---|---|
| `unregularised` | `weight_decay == 0`. No compression force, so the delayed transition is not expected. | Set `training.weight_decay`. This is the honest default for every pre-existing run in this repo. |
| `fitting` | Training loss still improving. Nothing keyed to memorisation is defined yet. | Wait. |
| `memorising` | Plateau reached, weight norm flat. The paper's λ < λ\* case: the memorising solution is a stable fixed point. | Raise `weight_decay`. |
| `compressing` | Plateau reached, norm falling, training loss not rising. | The interesting one. Keep going — the delay is the phenomenon. |
| `transition` | Norm ratio inside the 0.3–0.5 band and the selection metric improving. | Nothing. This is the event. |
| `generalised` | Past the band, improved and settled. | Done. |
| `underfitting` | Norm falling **and training loss rising**. | Lower `weight_decay`. Decay is too strong. |

That last row is the whole reason `train_val_gap/loss_total` is carried
alongside the norm. A shrinking weight norm on its own cannot tell compression
from underfitting, and on a loss curve they look the same.

### What the projection is, and is not

`projected_transition_step` extrapolates the current compression rate to the
top of a norm-ratio band (0.3–0.5, median 0.42, IQR 0.31–0.54) measured on
**two-hidden-layer MLPs doing modular arithmetic**. Nothing has shown that band
transfers to dense voxel regression. Every report that produces a projection
carries a note saying so.

Treat it as a hypothesis to test — "if the mechanism is the same, the
transition lands around here" — not as a forecast.

---

## Tuning λ

Two presets, in the order you want them:

```bash
# A/B against the reference: same config, AdamW, lambda 0.01. Answers
# "does decay help at all" in one run instead of a study.
spectro train +experiment=hyper_l1_v4_t96_best_unet_wd

# Then find the value. One axis, nothing else moving.
spectro optimize +experiment=search_wd_v9
```

`hyper_l1_v4_t96_best_unet_wd` is `hyper_l1_v4_t96_best_unet_smi_map_body_masked`
with exactly two lines changed — `optimizer_type: adam -> adamw` and
`weight_decay: 0.0 -> 0.01`. The composed configs differ in those two lines and
nothing else, so a difference in the result is the regulariser and not a
confound. The parent is left untouched on purpose: it is the reference every
earlier number is measured against.

lambda 0.01 there is a GUESS — the ordinary deep-learning starting point, not a
transplant from anywhere. `search_wd_v9` is what replaces it with a measurement:
a one-axis Optuna study over `weight_decay` ∈ [1e-6, 1e-1] (log), AdamW only,
architecture and loss balance pinned so nothing else moves. `search_loss_v8c`
searches the same range as one of 14 dimensions, alongside the loss balance of
the pinned stage-1 architecture.

**Reading a search trial.** A trial's output dir is deleted when it ends, but
its traces are copied to `<search output_dir>/trial_traces/trial_NNNNN/`
first, laid out like a run dir, so

```bash
spectro grok <search output_dir>/trial_traces/trial_00042
```

diagnoses a finished or pruned trial exactly like a standalone run. That is
how a decayed trial's score is read as compression or as underfitting.

**Do not transplant the paper's magnitudes.** It sweeps λ ∈ {0.1, 0.3, 1.0, 3.0}
and the abstract reports a boundary at λ ≳ 1.0. The per-width heatmaps say
something different — at λ = 3.0 the grok rate falls to 62/62/12/0 % across
learning rates for H = 128, and to 0 % at the highest learning rate for all
three widths. It is a **band** (roughly 0.3–1.0), not a floor, and those
numbers belong to tiny MLPs fitting 12,769 modular-arithmetic pairs against a
discrete 0/1 accuracy. On a 3D UNet doing dense regression, λ = 1.0 underfits.

Two further caveats on the source: the main sweep used **one seed per
configuration** (CV ≈ 8 %, up to 18 % near the boundary, and one configuration
in its seed table shows CV 68 %), and the per-model "scaling laws" with
α = 1.00, R² = 1.000 are tautological — FLOPs is *defined* as
`T_grok × C_step(H)`, so at fixed H that plot is x against a constant times x.
The fitted exponents in its Table 1 are sound; the compute-optimal framing is
not worth citing.

---

## Re-pinning `finetune_real` when search_loss_v8c finishes

`finetune_real.yaml` currently pins v4 trial #96 — the best fully determined
configuration in the repo. `search_loss_v8c` (the restart of v8b — see
`configs/hydra/optimization/search_loss_v8c.yaml` for what v8b's read-out
found) is searching the loss balance and weight decay against a repaired
objective and will supersede it.

**Do not read the winning numbers off a dashboard and retype them.** The repo
already has a generator for exactly this, and it exists because the hand-built
version got it wrong: `exp1_l1_retrain` once set `max_lr_factor: 1.0` against
the searches' 10.0, `pct_start: 0.025` against 0.3, batch 8 against 4 and patch
128 against 192 — a "retrained winner" that was a different model trained at a
tenth of its trial's peak learning rate.

### 1. Check the study is worth pinning

```bash
uv run python scripts/show_best_params.py search_loss_v8c
```

Prints the best trial, parameter importances, and a YAML snippet already mapped
onto the retrain config keys. Before going further, confirm the best trial is
COMPLETE rather than still running, and look at the spread — v8's read-out
found nine of ten finished trials within 0.05 of each other, and a winner
inside that band is a coin toss, not a result. Since v8c the trial value is the
smoothed selection value, so the user attribute `final_eval_objective` (the raw
post-training pass) is the number to compare against older studies' values.

### 2. Generate the retrain preset

```bash
uv run python scripts/write_retrain_config.py \
  --search-experiment search_loss_v8c \
  --template          exp1_l1_retrain \
  --out               configs/hydra/experiment/exp1_l1_retrain_v8c.yaml
```

This copies every value the search pinned — model, fixed loss weights, patch
and batch size, the shape and peak of the LR schedule, validation cadence,
selection smoothing, the objective the checkpoint was selected on — and injects
the winning trial's parameters. It rejects a template that sets anything else,
which is the guard that makes it trustworthy.

### 3. Copy two blocks into `finetune_real.yaml`

From the generated file, replace in `configs/hydra/experiment/finetune_real.yaml`:

- the whole `losses:` block
- `model.unet.num_filters` and `model.unet.num_blocks`

Nothing else. The rest of `finetune_real` is fine-tuning policy — the low
learning rate, the short budget, `init_from_checkpoint` — and has nothing to do
with which trial won.

### 4. Verify the swap did exactly what you meant

```bash
spectro validate +experiment=finetune_real > /tmp/after.yaml
diff /tmp/before.yaml /tmp/after.yaml
```

(Take `/tmp/before.yaml` the same way *before* editing.) Every differing line
should be a loss weight or a model dimension. Anything else means the copy took
a line it should not have.

### 5. Re-pin the architecture on the pretraining side too

`init_from_strict` rejects a checkpoint whose shapes differ, so if v8c's winner
changes `num_filters` or `num_blocks`, the synthetic pretraining must be re-run
at the new dimensions or the fine-tune will refuse to start. That refusal is
the feature — a half-initialised network would train and look plausible.

The same applies to `search_wd_v9` and `hyper_l1_v4_t96_best_unet_wd`, which
both pin v4 #96: re-pin them in the same pass, or note in their headers that
they deliberately still measure against the older balance.

---

## Where the numbers come from

Per-epoch metrics land in **two** places, and only one of them is live:

- `checkpoints/grokking_trace.jsonl` — one JSON object per epoch, appended by
  the trainer. This is what `spectro grok` and the UI tab read.
- The catalog (`spectro_db`) — held in memory and flushed **once**, at
  `end_run()`. Nothing is readable there while a run is in flight, which is
  why the sidecar exists at all.

A torn final line in the trace is the normal state of a file a running trainer
is appending to. It is dropped, not raised.

The trace survives a crash, so a run that died mid-training can still be
diagnosed.

---

## The normalisation trap

The adapter fits its percentile scales **per dataset** and persists them as
`normalization_stats.yaml` in the run's `output_dir`, keyed by a fingerprint of
the train split. A synthetic pretraining and a real fine-tune therefore
normalise their inputs by *different* scales by default, and the transferred
weights see a shifted input distribution. The transfer then looks like it
failed, when what actually happened is that the units moved underneath it.

Pin both phases to the real cohort's scales:

```bash
REAL=/path/to/outputs/exp1-l1-best-v4-t96
SYNTH=/path/to/outputs/synth-grok-probe

mkdir -p "$SYNTH"
grep -v '^dataset_fingerprint:' "$REAL/normalization_stats.yaml" \
  > "$SYNTH/normalization_stats.yaml"
```

The artifact is only rejected when a *stored* fingerprint disagrees with the
current one; absent, it is accepted as-is
(`adapters/npz_nifti_adapter.py`, `_artifact_is_current`). Do this **before**
the pretraining run starts.

---

## Why `init_from_checkpoint` and not `--resume`

They are opposites on every count, and `--resume` cannot express a fine-tune:

| | `--resume` | `training.init_from_checkpoint` |
|---|---|---|
| Config | Read back from the old run's `config.json` | Composed fresh |
| Dataset | The same one | A different one |
| Optimizer moments | Restored | Fresh |
| LR schedule | Continues | Restarts |
| RNG | Restored | Fresh |
| Epoch counter | `epoch + 1` | 0 |
| Output dir | The same one | Its own |
| Checkpoint | `latest.pt` | `best_model.pt` / `final_model.pt` |

A missing checkpoint file is a **hard error**, not a warning. Training from a
random init when the config asked for pretrained weights would produce a
plausible-looking run whose entire premise is wrong, and nothing downstream
would reveal it.

The architecture must match. `init_from_strict` (default `true`) rejects a
checkpoint whose shapes differ rather than half-initialising the network.

---

## If the probe does not grok

That is a result, not a failure, and it is worth reading in this order:

1. **`unregularised`** — `weight_decay` is 0. Set it.
2. **`fitting` forever** — the corpus is too large or the network too small to
   memorise. Cut `--cases`, or raise capacity. There is no gap without
   memorisation.
3. **`memorising` and stuck** — λ below the threshold that destabilises the
   memorising solution. Raise it, or run `search_wd_v9`.
4. **`underfitting`** — λ too high. Lower it.
5. **Everything above tried, still nothing** — then the honest conclusion is
   that dense voxel regression does not exhibit this phenomenon, which is a
   real finding about the task and costs one cheap analytic experiment rather
   than a Monte-Carlo corpus. The synthetic pretraining may still pay off on
   transfer alone; those are separate claims.
