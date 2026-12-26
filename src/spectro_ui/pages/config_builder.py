"""Config builder: assemble a validated Hydra config by picking elements.

Group picks + model-aware leaf widgets are turned into Hydra
overrides, composed through the *real* CLI compose path (so what you see is
exactly what ``spectro`` would run), and validated live against the Pydantic
schema. Outputs a composed YAML, the equivalent ``spectro`` command, and a
save-to-``configs/hydra/experiment/`` button.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from spectro_nn.config.experiment import (
    MambaConfig,
    RestormerConfig,
    SwinFIRConfig,
    SwinIRConfig,
    SwinUNETRConfig,
    UnetConfig,
)
from spectro_nn.config.install_paths import (
    experiment_dirs,
    hydra_config_dir,
    user_config_dir,
    writable_experiment_dir,
)
from spectro_ui.components import log_view

_HYDRA_DIR = hydra_config_dir()

# Selected model name -> its architecture sub-config class.
_MODEL_SUBCONFIG = {
    "unet": UnetConfig,
    "swinir": SwinIRConfig,
    "swinfir": SwinFIRConfig,
    "restormer": RestormerConfig,
    "mamba": MambaConfig,
    "swinunetr": SwinUNETRConfig,
}


def _group_options(group: str) -> list[str]:
    """Available option stems for a Hydra group: shipped plus the user's own."""
    dirs = (_HYDRA_DIR / group, user_config_dir() / group)
    return sorted({p.stem for d in dirs if d.is_dir() for p in d.glob("*.yaml")})


def _find_preset(name: str) -> Path | None:
    """The preset file *name* in the shipped or the user's experiment dir."""
    candidates = (d / f"{name}.yaml" for d in experiment_dirs())
    return next((path for path in candidates if path.is_file()), None)


# Sentinel for "don't override this group — keep what the preset selects".
_KEEP = "(keep preset)"

# base.yaml default group picks — the fallback when no preset overrides a group.
_BASE_DEFAULTS = {
    "model": "unet",
    "training": "standard",
    "losses": "baseline",
    "cropping": "smart",
    "data": "auto",
    "optimization": "disabled",
}


def _preset_group_defaults(experiment: str) -> dict[str, str]:
    """Read an experiment preset's ``defaults`` (``override /group: opt``) picks.

    Returns ``{group: option}`` for groups the preset re-selects, so the builder
    knows what a "keep preset" choice actually resolves to.
    """
    import yaml

    path = _find_preset(experiment)
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    picks: dict[str, str] = {}
    for entry in data.get("defaults", []):
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            # key looks like "override /model"; value is the option stem.
            grp = str(key).replace("override", "").strip().lstrip("/")
            picks[grp] = str(value)
    return picks


def _compose(overrides: list[str]) -> tuple[object | None, str | None]:
    """Compose + validate via the CLI path; return (config, error_message)."""
    from spectro_nn.cli.app import compose_config

    try:
        # Validate-only: never create output_dir/run.log from the builder.
        return compose_config(overrides, attach_file_log=False), None
    except SystemExit:
        return None, "Composition failed — check the overrides below."
    except Exception as exc:  # noqa: BLE001 — surface any schema error inline
        return None, str(exc)


def _config_yaml(config: object) -> str:
    """Render a validated ExperimentConfig as YAML."""
    import yaml

    return yaml.safe_dump(
        config.model_dump(mode="json"), sort_keys=False, default_flow_style=False
    )


st.title(":material/build: Config builder")
st.caption(
    "Pick groups and tweak the fields that matter; everything is validated live "
    "against the real schema. Unedited fields keep their group defaults."
)

# ── Group picks ────────────────────────────────────────────────────────────
st.subheader("Groups")
exp_options = ["(none)", *_group_options("experiment")]
experiment = st.selectbox("experiment (base preset)", exp_options)
use_preset = experiment != "(none)"
preset_picks = _preset_group_defaults(experiment) if use_preset else {}
if use_preset:
    st.caption(
        "A preset is selected — groups left on **(keep preset)** are taken from "
        "the preset; change one only to override it."
    )


def _group_select(group: str, label: str) -> str:
    """Selectbox for a Hydra group; offers (keep preset) when a preset is active."""
    opts = _group_options(group)
    if use_preset:
        opts = [_KEEP, *opts]
    return st.selectbox(label, opts)


col_a, col_b, col_c = st.columns(3)
with col_a:
    model = _group_select("model", "model")
    data = _group_select("data", "data")
with col_b:
    training = _group_select("training", "training")
    losses = _group_select("losses", "losses")
with col_c:
    cropping = _group_select("cropping", "cropping")
    optimization = _group_select("optimization", "optimization")

group_values = {
    "model": model,
    "training": training,
    "losses": losses,
    "cropping": cropping,
    "data": data,
    "optimization": optimization,
}


def _concrete_group(group: str) -> str:
    """Resolve a group to a real option: explicit pick > preset > base default."""
    value = group_values[group]
    if value != _KEEP:
        return value
    return preset_picks.get(group, _BASE_DEFAULTS[group])


overrides: list[str] = []
if use_preset:
    overrides.append(f"+experiment={experiment}")
# Only emit a group override when the user explicitly picked one (not (keep
# preset)), so a preset's own group selections are never silently clobbered.
for group, value in group_values.items():
    if value != _KEEP:
        overrides.append(f"{group}={value}")

# ── Model-aware architecture fields ────────────────────────────────────────
concrete_model = _concrete_group("model")
with st.expander(f"Architecture · {concrete_model}", expanded=False):
    sub_cls = _MODEL_SUBCONFIG[concrete_model]
    cols = st.columns(2)
    for i, (fname, field) in enumerate(sub_cls.model_fields.items()):
        ann = field.annotation
        default = field.default
        key = f"arch_{concrete_model}_{fname}"
        with cols[i % 2]:
            if ann is bool:
                val = st.checkbox(fname, value=bool(default), key=key)
                if val != default:
                    overrides.append(
                        f"model.{concrete_model}.{fname}={str(val).lower()}"
                    )
            elif ann is int:
                val = st.number_input(fname, value=int(default), step=1, key=key)
                if int(val) != default:
                    overrides.append(f"model.{concrete_model}.{fname}={int(val)}")

# ── Common training / losses / data leaves ─────────────────────────────────
with st.expander("Training", expanded=False):
    c = st.columns(3)
    epochs = c[0].number_input("num_epochs", min_value=1, value=200, step=10)
    batch = c[1].number_input("batch_size", min_value=1, value=4, step=1)
    lr = c[2].number_input(
        "learning_rate", min_value=0.0, value=0.0001, step=0.0001, format="%.6f"
    )
    patch = st.number_input("patch_size (edge)", min_value=8, value=64, step=8)
    if st.checkbox("override num_epochs"):
        overrides.append(f"training.num_epochs={int(epochs)}")
    if st.checkbox("override batch_size"):
        overrides.append(f"training.batch_size={int(batch)}")
    if st.checkbox("override learning_rate"):
        overrides.append(f"training.learning_rate={lr}")
    if st.checkbox("override patch_size"):
        overrides.append(f"training.patch_size={int(patch)}")
    # Decoupled weight decay: AdamW only — Adam folds the L2 term into the
    # gradient, where the second-moment estimate rescales it per parameter.
    c = st.columns(2)
    wd = c[0].number_input(
        "weight_decay (AdamW)", min_value=0.0, value=0.01, step=0.001, format="%.6f"
    )
    if c[1].checkbox("override weight_decay (sets adamw)"):
        overrides.append("training.optimizer_type=adamw")
        overrides.append(f"training.weight_decay={wd}")

with st.expander("Losses", expanded=False):
    c = st.columns(2)
    pvc_w = c[0].number_input("pvc_weight", min_value=0.0, value=1.0, step=0.1)
    dice_w = c[1].number_input("dice_weight", min_value=0.0, value=0.0, step=0.1)
    if st.checkbox("override pvc_weight"):
        overrides.append(f"losses.pvc_weight={pvc_w}")
    if st.checkbox("override dice_weight"):
        overrides.append(f"losses.dice_weight={dice_w}")
    # 3D-PET SwinFIR terms (any model). Both default to 0 = off; see
    # configs/hydra/optimization/search_swinfir.yaml for their scale against
    # the body L1.
    c = st.columns(2)
    mf_w = c[0].number_input(
        "pvc.weight_metabolic_fidelity",
        min_value=0.0,
        value=0.05,
        step=0.01,
        format="%.4f",
        help="(1 - r) + |bias| / sd + |log sd ratio| over body voxels. "
        "~15x the body L1 at weight 1.",
    )
    ffl_w = c[1].number_input(
        "pvc.weight_focal_frequency",
        min_value=0.0,
        value=10.0,
        step=1.0,
        help="3D focal frequency loss. ~0.02x the body L1 at weight 1.",
    )
    if c[0].checkbox("override weight_metabolic_fidelity"):
        overrides.append(f"losses.pvc.weight_metabolic_fidelity={mf_w}")
    if c[1].checkbox("override weight_focal_frequency"):
        overrides.append(f"losses.pvc.weight_focal_frequency={ffl_w}")

with st.expander("Data", expanded=False):
    out_dir = st.text_input("output_dir (blank = group default)", value="")
    in_ch = st.number_input("model.in_channels", min_value=1, value=2, step=1)
    if out_dir.strip():
        overrides.append(f"data.output_dir={out_dir.strip()}")
    if st.checkbox("override in_channels"):
        overrides.append(f"model.in_channels={int(in_ch)}")

# ── Live validation + outputs ──────────────────────────────────────────────
st.subheader("Result")
config, error = _compose(overrides)
command = "spectro train " + " ".join(overrides)

if error is not None:
    st.error("Invalid configuration")
    log_view.box(error, height=240, newest_first=False)
else:
    st.success("Valid ✓")

st.markdown("**Equivalent command**")
st.code(command, language="bash")

if config is not None:
    yaml_text = _config_yaml(config)
    st.markdown("**Composed config (resolved)**")
    st.code(yaml_text, language="yaml")
    st.download_button(
        "Download composed.yaml",
        yaml_text,
        file_name="composed.yaml",
        icon=":material/download:",
    )

    st.markdown("**Save as experiment preset**")
    sc = st.columns([3, 1])
    preset_name = sc[0].text_input(
        "preset name", value="my_experiment", label_visibility="collapsed"
    )
    if sc[1].button("💾 Save", width="stretch"):
        name = preset_name.strip().replace(" ", "_")
        if not name:
            st.warning("Enter a preset name.")
        else:
            import yaml

            # Resolve every group to a concrete option (explicit pick, else the
            # preset's choice, else the base default) so the saved preset is
            # self-contained and reproduces exactly what was composed above.
            _groups = (
                "model",
                "training",
                "losses",
                "cropping",
                "data",
                "optimization",
            )
            group_defaults = "\n".join(
                f"  - override /{g}: {_concrete_group(g)}" for g in _groups
            )
            # Fold the leaf overrides (dotted key=value, minus group/experiment
            # picks) into a nested mapping so the saved preset is self-contained.
            leaves: dict = {}
            for ov in overrides:
                if ov.startswith("+") or "." not in ov.split("=", 1)[0]:
                    continue
                dotted, _, raw = ov.partition("=")
                node = leaves
                parts = dotted.split(".")
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                node[parts[-1]] = yaml.safe_load(raw)
            body = (
                "# @package _global_\n# Built with the Config builder.\n"
                f"defaults:\n{group_defaults}\n"
            )
            if leaves:
                body += "\n" + yaml.safe_dump(leaves, sort_keys=False)
            target = writable_experiment_dir() / f"{name}.yaml"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
            st.success(f"Saved {target}")
            st.caption(f"Use it with:  spectro train +experiment={name}")
