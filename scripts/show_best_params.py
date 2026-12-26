#!/usr/bin/env python
"""Inspect a finished/running Optuna search and print results.

Composes a search experiment preset (study_name + storage), then prints the
best trial, parameter importances, and a YAML snippet whose values map onto the
retrain config keys.

Usage (inside the container):
    python scripts/show_best_params.py search_loss_v8c
    python scripts/show_best_params.py +experiment=archived/search_swinunetr
"""

from __future__ import annotations

import sys
from pathlib import Path

# Same directory on sys.path[0] when run as `python scripts/show_best_params.py`.
from write_retrain_config import _config_key_for


def main() -> int:
    """Print the best trial's parameters of a study journal."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2

    import optuna

    from spectro_nn.adapters.optuna_adapter import _resolve_storage
    from spectro_nn.cli.app import compose_config

    # Accept a bare preset name ("archived/<name>" too), "+experiment=name", or
    # a path to the preset file.
    arg = sys.argv[1]
    if arg.startswith("+experiment="):
        name = arg.split("=", 1)[1]
    elif arg.endswith(".yaml"):
        path = Path(arg).resolve()
        name = path.with_suffix("").name
        if path.parent.name == "archived":
            name = f"archived/{name}"
    else:
        name = arg
    config = compose_config([f"+experiment={name}"])
    opt = config.optimization
    storage = _resolve_storage(opt.storage)
    study = optuna.load_study(study_name=opt.study_name, storage=storage)

    states = {}
    for t in study.trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    print(f"Study: {opt.study_name}")
    print(f"Trials: {len(study.trials)}  states={states}")

    best = study.best_trial
    print(f"\nBest trial #{best.number}  objective={best.value:.6f}")
    print("Best params:")
    for name, value in sorted(best.params.items()):
        print(f"  {name} = {value}")

    try:
        importances = optuna.importance.get_param_importances(study)
        print("\nParameter importances (high -> low):")
        for name, score in importances.items():
            print(f"  {score:0.3f}  {name}")
    except Exception as exc:  # noqa: BLE001 - importance needs >1 completed trial
        print(f"\n(importance unavailable: {exc})")

    model_name = config.model.name.value
    print("\n--- Equivalent retrain overrides ---")
    for name, value in sorted(best.params.items()):
        key = _config_key_for(name, model_name) or f"# UNMAPPED:{name}"
        print(f"  {key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
