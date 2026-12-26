#!/usr/bin/env python
"""Generate a concrete retrain experiment preset from a finished Optuna search.

The retrain is built ON the search experiment preset: every value the search
pinned — model, fixed loss weights, patch and batch size, the shape and peak
of the LR schedule, validation cadence, selection smoothing, the objective the
checkpoint is selected on — is copied verbatim, the best trial's parameters
are injected, and the retrain template contributes only what a full-length
retrain changes (length, patience, output dir, tracking, evaluation extras).
A template that sets anything else is rejected: the retrain must train the
winning trial under the recipe it was selected with.

The earlier design injected the parameters into a standalone template and lost
every pin on the way. ``exp1_l1_retrain`` set ``max_lr_factor: 1.0`` (the
searches ran at the default 10.0), ``pct_start: 0.025`` (0.3), batch 8 (4) and
patch 128 (192), and selected its checkpoint on the validation loss rather
than the study's metric — a retrained winner was a different model, trained at
a tenth of its trial's peak learning rate.

Usage (inside the container):
    python scripts/write_retrain_config.py \
        --search-experiment search_loss_v8c \
        --template          exp1_l1_retrain \
        --out configs/hydra/experiment/exp1_l1_retrain_generated.yaml
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXPERIMENT_DIR = _REPO_ROOT / "configs" / "hydra" / "experiment"

# Optuna param name -> dotted key in the retrain config (non-architecture).
# Must cover every name the optimizer suggests (see
# Optimizer._suggest_and_apply_search_space) — an unmapped param means the
# retrain silently falls back to the search preset's value instead of the
# best-trial value.
PARAM_TO_CONFIG_KEY = {
    "learning_rate": "training.learning_rate",
    "weight_decay": "training.weight_decay",
    "optimizer_type": "training.optimizer_type",
    "pvc_weight": "losses.pvc_weight",
    "dice_weight": "losses.dice_weight",
    "lr_scheduler_type": "training.lr_scheduler.scheduler_type",
    "lr_scheduler_pct_start": "training.lr_scheduler.pct_start",
    "batch_size": "training.batch_size",
    "gradient_clip_norm": "training.gradient_clip_norm",
    "cropping_strategy": "cropping.strategy",
    "pvc_l1_body_weight": "losses.pvc.weight_l1_body",
    "pvc_l1_other_weight": "losses.pvc.weight_l1_other",
    "pvc_l1_kidney_weight": "losses.pvc.weight_l1_kidney",
    "pvc_l1_lesion_weight": "losses.pvc.weight_l1_lesion",
    "pvc_l2_body_weight": "losses.pvc.weight_l2_body",
    "pvc_l2_other_weight": "losses.pvc.weight_l2_other",
    "pvc_l2_kidney_weight": "losses.pvc.weight_l2_kidney",
    "pvc_l2_lesion_weight": "losses.pvc.weight_l2_lesion",
    "pvc_boundary_rmse_weight": "losses.pvc.weight_boundary_rmse",
    "pvc_gradient_weight": "losses.pvc.weight_gradient",
    "pvc_gaussblurred_gradient_weight": "losses.pvc.weight_gaussblurred_gradient",
    "pvc_false_hotspot_weight": "losses.pvc.weight_false_hotspot",
    "pvc_masked_gradient_weight": "losses.pvc.weight_masked_gradient",
    "pvc_activity_conservation_weight": "losses.pvc.weight_activity_conservation",
    "pvc_metabolic_fidelity_weight": "losses.pvc.weight_metabolic_fidelity",
    "pvc_focal_frequency_weight": "losses.pvc.weight_focal_frequency",
    "rc_loss_weight": "losses.pvc.weight_rc",
}

# Architecture params (``model_<field>``) must target the model-specific
# sub-config (``model.<name>.<field>``) — the Hydra schema materializes the
# sub-config block, so the top-level shorthand would be ignored on retrain.
_MODEL_PARAM_FIELDS = {
    "model_num_filters": "num_filters",
    "model_num_blocks": "num_blocks",
    "model_num_layers": "num_layers",
    "model_num_heads": "num_heads",
    "model_window_size": "window_size",
    "model_expansion_factor": "expansion_factor",
    "model_state_dim": "state_dim",
    "model_use_batchnorm": "use_batchnorm",
    "model_activation": "activation",
}

#: Dotted keys (or key prefixes) a retrain template may set on top of the
#: search preset — what a full-length retrain changes and nothing that defines
#: the trained model or its schedule. Everything else comes from the search.
RETRAIN_TEMPLATE_KEYS: tuple[str, ...] = (
    "data.output_dir",
    "training.num_epochs",
    "training.early_stopping_patience",
    "training.num_workers",
    "tracking",
    "evaluation.val_after_training",
    "evaluation.final_test_after_training",
    "evaluation.use_shifted_window_inference",
    "evaluation.cpu_stage_base_prediction_for_shifted_inference",
    "evaluation.fast_validation",
)

#: Appended to the search preset's output dir when the template sets none, so
#: retrains of different studies never share (and overwrite) a directory.
RETRAIN_OUTPUT_SUFFIX = "-retrain"


def _config_key_for(param: str, model_name: str) -> str | None:
    """Resolve an Optuna param name to a dotted retrain-config key."""
    if param in _MODEL_PARAM_FIELDS:
        return f"model.{model_name}.{_MODEL_PARAM_FIELDS[param]}"
    return PARAM_TO_CONFIG_KEY.get(param)


def _set_dotted(root: dict[str, Any], dotted: str, value: object) -> None:
    node = root
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def _leaf_keys(node: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted paths of every leaf; a list (``defaults``) counts as one leaf."""
    keys: list[str] = []
    for key, value in node.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            keys.extend(_leaf_keys(value, f"{dotted}."))
        else:
            keys.append(dotted)
    return keys


def disallowed_template_keys(template: Mapping[str, Any]) -> list[str]:
    """Template keys that would change the recipe the trial was selected with."""
    return [
        key
        for key in _leaf_keys(template)
        if not any(
            key == allowed or key.startswith(f"{allowed}.")
            for allowed in RETRAIN_TEMPLATE_KEYS
        )
    ]


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_best_params(
    config: dict[str, Any],
    params: Mapping[str, object],
    model_name: str,
    default_num_epochs: int,
) -> list[str]:
    """Inject best-trial params into ``config`` in place; return unmapped names."""
    unmapped: list[str] = []
    for name, value in params.items():
        # Two params need translation rather than a 1:1 key mapping (mirrors
        # how the optimizer applies them to a trial config):
        if name == "warmup_fraction":
            # The search tunes warmup as a *fraction* of epochs; the retrain
            # runs at full length, so scale to the retrain's num_epochs.
            num_epochs = int(
                config.get("training", {}).get("num_epochs") or default_num_epochs
            )
            warmup_epochs = max(1, round(float(value) * num_epochs))
            _set_dotted(config, "training.lr_scheduler.warmup_epochs", warmup_epochs)
            print(
                f"  set training.lr_scheduler.warmup_epochs = {warmup_epochs} "
                f"(warmup_fraction={value} x {num_epochs} epochs)"
            )
            continue
        if name == "patch_size":
            sz = int(value)
            _set_dotted(config, "training.patch_size", sz)
            _set_dotted(config, "cropping.patch_size", [sz, sz, sz])
            print(
                f"  set training.patch_size = {sz}; cropping.patch_size = "
                f"[{sz}, {sz}, {sz}]"
            )
            continue
        key = _config_key_for(name, model_name)
        if key is None:
            unmapped.append(name)
            print(f"  WARNING: unmapped search param '{name}'={value} (skipped)")
            continue
        _set_dotted(config, key, value)
        print(f"  set {key} = {value}")
    return unmapped


def build_retrain_config(
    search_preset: Mapping[str, Any],
    template: Mapping[str, Any],
    params: Mapping[str, object],
    model_name: str,
    default_num_epochs: int,
) -> tuple[dict[str, Any], list[str]]:
    """The retrain preset: search preset, then template deltas, then best params.

    Returns the preset mapping and the best-trial params that have no config
    mapping. Raises ``ValueError`` when the template sets a key outside
    :data:`RETRAIN_TEMPLATE_KEYS`, or when no output directory can be derived.
    """
    disallowed = disallowed_template_keys(template)
    if disallowed:
        msg = (
            "The retrain template sets keys that define the trained model or its "
            f"schedule: {', '.join(disallowed)}. The retrain takes those from the "
            "search preset so the winning trial is retrained under the recipe it "
            "was selected with — remove them from the template (or, if the "
            "retrain must deliberately differ, add them to RETRAIN_TEMPLATE_KEYS)."
        )
        raise ValueError(msg)

    config = _deep_merge(search_preset, template)
    if "output_dir" not in (template.get("data") or {}):
        search_dir = (search_preset.get("data") or {}).get("output_dir")
        if not search_dir:
            msg = (
                "Neither the search preset nor the retrain template sets "
                "data.output_dir; set it in the template."
            )
            raise ValueError(msg)
        _set_dotted(config, "data.output_dir", f"{search_dir}{RETRAIN_OUTPUT_SUFFIX}")

    unmapped = apply_best_params(config, params, model_name, default_num_epochs)
    # The retrain is a single full-length run — optimization stays disabled.
    # Its objective weights and prune_metric stay: they are what best_model.pt
    # is selected on, exactly as in the search.
    config.setdefault("optimization", {})["enabled"] = False
    return config, unmapped


def _resolve_experiment(name_or_path: str) -> Path:
    """Resolve an experiment name (or path) to a YAML file under experiment/."""
    p = Path(name_or_path)
    if p.suffix == ".yaml" and p.exists():
        return p
    # Group-relative names ("archived/search_loss_v8b") keep their subfolder.
    candidate = _EXPERIMENT_DIR / f"{name_or_path.removesuffix('.yaml')}.yaml"
    if not candidate.exists():
        raise SystemExit(f"Experiment preset not found: {candidate}")
    return candidate


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-experiment", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--allow-unmapped",
        action="store_true",
        help="Write the config even when best-trial params cannot be mapped "
        "(the retrain then silently uses the search preset's values for those).",
    )
    return parser.parse_args()


def main() -> int:
    """Write the retrain preset for the study's best trial."""
    args = _parse_args()

    import optuna

    from spectro_nn.adapters.optuna_adapter import _resolve_storage
    from spectro_nn.cli.app import compose_config

    # Compose the search experiment to read its study name + storage.
    search_path = _resolve_experiment(args.search_experiment)
    search_cfg = compose_config([f"+experiment={search_path.stem}"])
    opt = search_cfg.optimization
    study = optuna.load_study(
        study_name=opt.study_name,
        storage=_resolve_storage(opt.storage),
    )

    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not completed:
        raise SystemExit(
            f"Study '{opt.study_name}' has no COMPLETE trials yet; "
            "cannot pick a best configuration."
        )

    best = study.best_trial
    print(
        f"Best trial #{best.number}  objective={best.value:.6f}  "
        f"({len(completed)}/{len(study.trials)} complete)"
    )

    template_path = _resolve_experiment(args.template)
    try:
        config_dict, unmapped = build_retrain_config(
            _load_yaml(search_path),
            _load_yaml(template_path),
            best.params,
            model_name=search_cfg.model.name.value,
            default_num_epochs=search_cfg.training.num_epochs,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if unmapped and not args.allow_unmapped:
        raise SystemExit(
            f"{len(unmapped)} best-trial param(s) have no config mapping "
            f"({', '.join(unmapped)}) — the retrain would NOT reproduce the "
            "best trial. Add them to PARAM_TO_CONFIG_KEY / _MODEL_PARAM_FIELDS, "
            "or pass --allow-unmapped to accept the search preset's values."
        )

    header = (
        "# @package _global_\n"
        "# AUTO-GENERATED by scripts/write_retrain_config.py — do not edit.\n"
        f"# Search preset: {search_path.stem} (every pinned value copied)\n"
        f"# Retrain template: {template_path.stem}\n"
        f"# Source study: {opt.study_name}\n"
        f"# Best trial: #{best.number}  objective={best.value:.6f}\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(config_dict, sort_keys=False, default_flow_style=False)
    args.out.write_text(header + body, encoding="utf-8")

    # Last line = path, for shell capture.
    print(str(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
