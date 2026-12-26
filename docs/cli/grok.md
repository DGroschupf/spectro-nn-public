# `spectro grok`

Diagnose whether a run is memorising, compressing, or underfitting, from its
per-epoch weight-norm trace. Works on a run that is still training.

Layers: `cli/app.py::grok` → `cli/_grok.run_grok` (rendering) →
`io/grokking_trace.load_trace` (reads `checkpoints/grokking_trace.jsonl`,
tolerating a half-written last line) → `core/grokking.analyse` (regime
classification). The Streamlit **Analyze → Grokking** page calls the same
`analyse`.

How to read the regimes, what the projection means and how to tune weight decay:
[../grok.md](../grok.md).

---

## Synopsis

```
spectro grok RUN [--window N] [--json]
```

---

## Options

| Option | Default | Description |
|---|---|---|
| `RUN` | *required* | Run output directory, or its `checkpoints/` subdirectory. A search trial's trace dir (`<search output_dir>/trial_traces/trial_NNNNN`) works too |
| `--window N` | `20` | Trailing epochs the compression rate is fitted over, and the shortest run of flat epochs that counts as a plateau (≥ 2) |
| `--json` | off | Print the report as JSON |

---

## Output

Text report: run dir, epoch count, regime, a one-line headline, then:

| Field (`--json` key) | Meaning |
|---|---|
| `regime` | `insufficient_data`, `unregularised`, `fitting`, `memorising`, `compressing`, `transition`, `generalised` or `underfitting` (`core.grokking.Regime`) |
| `memorization_step` | Step at which the training loss plateaued (T_mem), from `_plateau_onset` |
| `norm_ratio` | `‖w(t)‖ / ‖w(T_mem)‖`; undefined before T_mem |
| `compression_rate` | `−d ln‖w‖ / d step`, fitted over the last `--window` steps; positive = shrinking |
| `projected_transition_step` | Extrapolated transition epoch (a hypothesis — see notes) |
| `detected_transition_step` | Transition actually observed, if any |
| `notes` | Caveats, including that the projection extrapolates a band measured on modular-arithmetic classifiers (arXiv:2609.10657) |

The trace is written by the trainer (`Trainer._append_grokking_trace`), one JSON
line per epoch: `step`, `phase`, `train_loss`, `weight_norm`, `val_selection`,
`train_val_gap`, `lr`, `weight_decay`, `optimizer`.

Exit codes: **0** diagnosed (every regime, including unwelcome ones) · **2** no
readable trace (e.g. a run trained before the trace existed).

---

## Examples

```bash
spectro grok outputs/synth-grok-probe
spectro grok outputs/synth-grok-probe --window 50 --json
spectro grok outputs/exp1-search-loss-v8c/trial_traces/trial_00042
```

---

## See Also

- [../grok.md](../grok.md) — regimes, tuning λ, re-pinning `finetune_real`
- [synth.md](synth.md) — the exactly invertible corpus the probe trains on
