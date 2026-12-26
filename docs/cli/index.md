# CLI Reference

All `spectro` subcommands.

| Command | Doc | Description |
|---|---|---|
| `spectro train` | [train.md](train.md) | Train a model end-to-end, or `--resume` an interrupted run |
| `spectro infer-eval` | [infer-eval.md](infer-eval.md) | Inference + metrics on a labeled dataset split |
| `spectro infer` | [infer.md](infer.md) | Predict only — no ground truth required |
| `spectro salience` | [salience.md](salience.md) | Gradient salience map for a checkpoint + overlay PNG |
| `spectro optimize` | [optimize.md](optimize.md) | Distributed Optuna hyperparameter search |
| `spectro synth` | [synth.md](synth.md) | Generate a synthetic, analytically paired PVC corpus |
| `spectro grok` | [grok.md](grok.md) | Diagnose a run's regime from its weight-norm trace |
| `spectro eval-preds` | [eval-preds.md](eval-preds.md) | Re-score saved prediction NPZs without a model |
| `spectro dosimetry` | [dosimetry.md](dosimetry.md) | Red-bone-marrow cumulated activity around bone lesions (absorbed dose opt-in) |
| `spectro view` | [view.md](view.md) | Visualize NPZ files in napari |
| `spectro check-data` | [check-data.md](check-data.md) | Validate a dataset against its `data.volumes` schema, no training |
| `spectro validate` | [validate.md](validate.md) | Compose + validate a config, print the resolved YAML, run nothing |
| `spectro presets` | [presets.md](presets.md) | List experiment presets and config groups |
| `spectro manual` | [manual.md](manual.md) | Print the auto-generated config reference |
| `spectro db` | [db.md](db.md) | Catalog commands for models, inferences, evaluations, datasets, jobs, sync |
| `spectro ui` | [ui.md](ui.md) | Launch the Streamlit hub |

See [../hydra.md](../hydra.md) for the full Hydra override syntax and all config fields,
and [../evaluation_metrics.md](../evaluation_metrics.md) for every metric the evaluators report.
