"""The dependency rule, enforced.

``docs/architecture.md`` states that dependencies flow inward only. Until now
that was prose: ``ports`` imported ``application``, ``core`` imported
``config``, and ``cli`` imported ``frontend``, all without anything objecting.

This walks the AST of every module under ``src/`` and checks the imports each
layer is allowed to make. It reads source, so it costs no imports and cannot
be fooled by a lazy ``import`` inside a function body — those are checked too.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"

#: layer -> the layers it may import from (plus itself, always allowed).
#: The order below is the inward direction; each entry may reach anything to
#: its right.
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    # A port's signature has to name the vocabulary its callers speak, and
    # `config` is a torch-free schema with no behaviour (tests/
    # test_import_weight.py pins that). It stays out of `core` proper.
    "ports": {"core", "config"},
    "config": {"core"},
    "io": {"core"},
    "adapters": {"core", "ports", "config", "io"},
    "application": {"core", "ports", "config", "io"},
    # Composition roots: allowed to name concrete adapters, that is their job
    # (CLAUDE.md: "cli/orchestration are the only layers allowed to wire
    # adapters to ports").
    "orchestration": {
        "core",
        "ports",
        "config",
        "io",
        "adapters",
        "application",
    },
    "cli": {
        "core",
        "ports",
        "config",
        "io",
        "adapters",
        "application",
        "orchestration",
    },
}

_LAYERS = set(ALLOWED)


def _modules() -> list[Path]:
    return sorted(p for p in (_SRC / "spectro_nn").rglob("*.py"))


def _layer_of(path: Path) -> str | None:
    rel = path.relative_to(_SRC / "spectro_nn")
    return rel.parts[0] if rel.parts[0] in _LAYERS else None


def _imported_layers(tree: ast.AST) -> set[tuple[str, int]]:
    found: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if len(parts) >= 2 and parts[0] == "spectro_nn" and parts[1] in _LAYERS:
                found.add((parts[1], node.lineno))
    return found


@pytest.mark.parametrize(
    "module", _modules(), ids=lambda p: str(p.relative_to(_SRC / "spectro_nn"))
)
def test_module_only_imports_inward(module: Path) -> None:
    layer = _layer_of(module)
    if layer is None:
        pytest.skip("top-level module, not part of a layer")

    permitted = ALLOWED[layer] | {layer}
    tree = ast.parse(module.read_text(encoding="utf-8"))
    violations = [
        f"{module.name}:{lineno} imports spectro_nn.{target}"
        for target, lineno in sorted(_imported_layers(tree))
        if target not in permitted
    ]
    assert not violations, (
        f"{layer}/ may only import {sorted(permitted)}; found:\n  "
        + "\n  ".join(violations)
    )


def test_src_never_imports_the_frontend() -> None:
    """The Streamlit app shells out to the CLI; the CLI must not import it."""
    offenders = []
    backend = [
        *(_SRC / "spectro_nn").rglob("*.py"),
        *(_SRC / "spectro_db").rglob("*.py"),
    ]
    for module in backend:
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            if any(n == "spectro_ui" or n.startswith("spectro_ui.") for n in names):
                offenders.append(f"{module.relative_to(_SRC)}:{node.lineno}")
    assert not offenders, f"the backend imports spectro_ui: {offenders}"


def test_core_is_free_of_the_config_layer() -> None:
    """Called out separately: it is the rule most tempting to break."""
    offenders = [
        p.relative_to(_SRC).as_posix()
        for p in (_SRC / "spectro_nn" / "core").rglob("*.py")
        if "spectro_nn.config" in p.read_text(encoding="utf-8")
    ]
    assert not offenders, (
        "core/ must not reference config/; describe the shape it needs with a "
        f"Protocol instead (see core/networks/model_spec.py): {offenders}"
    )
