"""Auto-generated configuration manual.

Introspects the Pydantic ``ExperimentConfig`` (the single source of truth — the
Hydra schema is built from it) and renders a Markdown reference of every config
block, field, type, default, constraint and enum choice, plus the available
Hydra group options discovered on disk. Because it is derived from the code, it
cannot drift from it.

Used by ``spectro manual`` and the Streamlit Manual page.
"""

from __future__ import annotations

import enum
import typing
from types import UnionType
from typing import get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.config.install_paths import hydra_config_dir

# Hydra group directories worth listing, in compose order.
_GROUP_ORDER = (
    "model",
    "training",
    "losses",
    "cropping",
    "data",
    "optimization",
    "experiment",
)


def _model_class(annotation: object) -> type[BaseModel] | None:
    """Return the BaseModel class an annotation refers to (unwrapping Optional)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    if get_origin(annotation) in (typing.Union, UnionType):
        for arg in get_args(annotation):
            found = _model_class(arg)
            if found is not None:
                return found
    return None


def _enum_class(annotation: object) -> type[enum.Enum] | None:
    """Return the Enum class an annotation refers to (unwrapping Optional)."""
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return annotation
    if get_origin(annotation) in (typing.Union, UnionType):
        for arg in get_args(annotation):
            found = _enum_class(arg)
            if found is not None:
                return found
    return None


def _render_type(annotation: object) -> str:
    """Human-readable type label for a field annotation."""
    enum_cls = _enum_class(annotation)
    if enum_cls is not None:
        return "enum"
    model_cls = _model_class(annotation)
    if model_cls is not None:
        return model_cls.__name__

    origin = get_origin(annotation)
    if origin in (typing.Union, UnionType):
        parts = [_render_type(a) for a in get_args(annotation) if a is not type(None)]
        label = " | ".join(dict.fromkeys(parts))
        return f"{label} | null" if type(None) in get_args(annotation) else label
    if origin in (list, tuple, set):
        inner = ", ".join(_render_type(a) for a in get_args(annotation)) or "..."
        return f"{origin.__name__}[{inner}]"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def _render_default(field: FieldInfo) -> str:
    """Render a field's default (calling default_factory when present)."""
    from pydantic_core import PydanticUndefined

    default = field.default
    if default is PydanticUndefined or default is Ellipsis:
        if field.default_factory is not None:
            try:
                default = field.default_factory()  # type: ignore[call-arg]
            except TypeError:
                return "_required_"
        else:
            return "_required_"
    if isinstance(default, enum.Enum):
        return f"`{default.value}`"
    if isinstance(default, BaseModel):
        return "_(sub-config)_"
    return f"`{default!r}`"


def _render_constraints(field: FieldInfo) -> str:
    """Extract numeric/length constraints from a FieldInfo's metadata."""
    labels = {
        "Ge": "≥",
        "Gt": ">",
        "Le": "≤",
        "Lt": "<",
        "MinLen": "min_len",
        "MaxLen": "max_len",
    }
    parts: list[str] = []
    for meta in getattr(field, "metadata", []) or []:
        name = type(meta).__name__
        if name in labels:
            value = getattr(meta, name.lower(), None)
            for attr in ("ge", "gt", "le", "lt", "min_length", "max_length"):
                if hasattr(meta, attr) and getattr(meta, attr) is not None:
                    value = getattr(meta, attr)
                    break
            parts.append(f"{labels[name]} {value}")
    return ", ".join(parts)


def _collect_models(
    path: str, model_cls: type[BaseModel], out: list[tuple[str, type[BaseModel]]]
) -> None:
    """Depth-first collect (dotted-path, model) for every nested sub-model."""
    out.append((path, model_cls))
    for name, field in model_cls.model_fields.items():
        sub = _model_class(field.annotation)
        if sub is not None and sub is not model_cls:
            _collect_models(f"{path}.{name}", sub, out)


def _render_block(path: str, model_cls: type[BaseModel]) -> list[str]:
    """Render one config block as a heading + a field table."""
    lines = [f"### `{path}`", ""]
    doc = (model_cls.__doc__ or "").strip().split("\n")[0]
    if doc:
        lines += [doc, ""]
    lines += [
        "| field | type | default | constraints / choices | description |",
        "|---|---|---|---|---|",
    ]
    for name, field in model_cls.model_fields.items():
        enum_cls = _enum_class(field.annotation)
        choices = (
            ", ".join(f"`{m.value}`" for m in enum_cls) if enum_cls is not None else ""
        )
        extra = _render_constraints(field)
        cell = " / ".join(p for p in (extra, choices) if p)
        desc = (field.description or "").replace("\n", " ")
        lines.append(
            f"| `{name}` | {_render_type(field.annotation)} | "
            f"{_render_default(field)} | {cell} | {desc} |"
        )
    lines.append("")
    return lines


def _render_groups() -> list[str]:
    """List the available Hydra group options discovered on disk."""
    lines = ["## Hydra groups", "", "Pick one option per group on the CLI:", ""]
    for group in _GROUP_ORDER:
        gdir = hydra_config_dir() / group
        if not gdir.is_dir():
            continue
        opts = sorted(p.stem for p in gdir.glob("*.yaml"))
        if not opts:
            continue
        joined = ", ".join(f"`{o}`" for o in opts)
        flag = "+experiment=" if group == "experiment" else f"{group}="
        lines.append(f"- **{group}** (`{flag}<option>`): {joined}")
    lines.append("")
    return lines


def render_manual() -> str:
    """Render the full configuration manual as Markdown."""
    lines = [
        "# spectro-nn configuration manual",
        "",
        "Auto-generated from the Pydantic `ExperimentConfig` and the Hydra config",
        "groups in `configs/hydra/`. Compose a run from groups and override any",
        "leaf on the CLI:",
        "",
        "```bash",
        "spectro train model=swinunetr training=standard losses=l1 data=auto",
        "spectro train +experiment=exp1 losses=dice cropping=aimed",
        "spectro optimize +experiment=search_swinfir",
        "```",
        "",
    ]
    lines += _render_groups()

    lines += ["## Config reference", ""]
    collected: list[tuple[str, type[BaseModel]]] = []
    _collect_models("config", ExperimentConfig, collected)
    # Drop the synthetic root label so top-level blocks read `data`, `model`, …
    for path, model_cls in collected:
        display = path[len("config.") :] if path.startswith("config.") else path
        if display == "config":
            continue
        lines += _render_block(display, model_cls)
    return "\n".join(lines)
