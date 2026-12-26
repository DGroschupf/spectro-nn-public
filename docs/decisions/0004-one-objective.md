# 0004 — Use one objective for pruning, checkpoint selection and the trial score

> **Status:** Accepted · **Date:** 2026-09-14

## Context

A search ranks models in three places: the pruner (every validation epoch),
`best_model.pt` selection (the same values) and the final trial score (from
the evaluator's output). These computed *different* sub-sums of the objective.
The per-epoch metric knew the recovery terms and body NMAE, and the final score
added contrast recovery, false hotspots and background leakage. On study
`spectro-exp1-loss-search-v8` the terms the pruner never saw moved the final
score by 0.15–0.27, against a 0.19 spread of the objective itself. About half
of the ranking was decided by quantities no checkpoint had been selected for.

## Decision

`spectro_nn.core.metrics.objective` defines the objective once: a per-case term
function (masked means, cheap enough for every validation pass), one cohort
aggregation and one weighted sum. The trainer's validation pass and the
evaluator both call it. Two rules are built in:

- **A missing region is not a perfect one.** An absent region contributes
  nothing. A region that exists but gets a non-finite value is *degenerate* and
  scores `degenerate_case_penalty`. The two cases are distinguished by scoring
  the target against itself.
- **Every lesion counts, small ones more.** The pooled `lesion` region is
  activity-weighted: its RC is the big, hot lesions' RC, and its hot core is
  the single hottest lesion's peak. `lesion_each_rc` therefore scores each
  lesion label of every validation case individually, pooled over the cohort
  and weighted by `max(V, lesion_min_volume_ml) ** -lesion_size_weight_exponent`.
  The default exponent 1/3 makes the weight proportional to the expected
  partial-volume deficit, which at fixed resolution scales with surface over
  volume, ∝ V^(−1/3). A 1 ml lesion counts 1.0, a 5 ml lesion 0.58 and a 30 ml
  lesion 0.32. Lesions under `min_lesion_voxels` are left out: a two-voxel RC
  is noise, and below the system resolution the lesion is not recoverable
  anyway.

## Consequences

- Pruning, selection and the reported score agree by construction.
- Objective weights are shared config, so re-weighting changes all three places
  at once.
- Cost: study scores from before the change are not comparable with scores
  after it. `validation_trace.jsonl` stores every per-pass term, so a study
  can be re-scored offline under new weights.

## Evidence

- `da8cb6a` — "one objective for pruning, selection and the final score".
- `src/spectro_nn/core/metrics/objective.py`; `tests/core/metrics/test_objective.py`,
  `tests/application/test_degenerate_cases.py`.
- [Methods §9–§11](../methods.md#9-validation-model-selection-and-early-stopping), [Evaluation metrics](../evaluation_metrics.md).
