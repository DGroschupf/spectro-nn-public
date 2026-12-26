"""Every environment variable the code reads is in docs/reference/environment.md."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from .conftest import REPO_ROOT, backticked_names

_PYTHON_ROOTS = ("src", "scripts")
_SHELL_GLOBS = (
    "slurm/*.sh",
    "slurm/templates/*.tmpl",
    "scripts/*.sh",
)
# `${NAME:-default}` is a variable a user can set; plain `${NAME}` is internal.
_SHELL_OVERRIDABLE = re.compile(r"\$\{([A-Z][A-Z0-9_]+):-")


def _is_environ(node: ast.expr) -> bool:
    """``os.environ`` or a bare ``environ`` (``from os import environ``)."""
    if isinstance(node, ast.Attribute):
        return node.attr == "environ"
    return isinstance(node, ast.Name) and node.id == "environ"


def _string(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _read_name(node: ast.AST) -> str | None:
    """The variable name when ``node`` reads the environment, else None."""
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        is_environ_method = (
            isinstance(func, ast.Attribute)
            and func.attr in {"get", "setdefault", "pop"}
            and _is_environ(func.value)
        )
        is_getenv = (isinstance(func, ast.Attribute) and func.attr == "getenv") or (
            isinstance(func, ast.Name) and func.id == "getenv"
        )
        return _string(node.args[0]) if is_environ_method or is_getenv else None
    if isinstance(node, ast.Subscript) and _is_environ(node.value):
        return _string(node.slice)
    if isinstance(node, ast.Compare) and any(_is_environ(c) for c in node.comparators):
        return _string(node.left)
    return None


def _env_reads(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        name = _read_name(node)
        if name:
            yield name


def _python_variables() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in _PYTHON_ROOTS:
        for path in (REPO_ROOT / root).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            for name in _env_reads(ast.parse(path.read_text(encoding="utf-8"))):
                found.setdefault(name, path.relative_to(REPO_ROOT))
    return found


def _shell_variables() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for pattern in _SHELL_GLOBS:
        for path in REPO_ROOT.glob(pattern):
            for name in _SHELL_OVERRIDABLE.findall(path.read_text(encoding="utf-8")):
                found.setdefault(name, path.relative_to(REPO_ROOT))
    return found


def test_scanner_finds_known_reads() -> None:
    # Guards the guard: if the AST scan broke, the main test would pass vacuously.
    found = _python_variables()
    expected = {"SPECTRO_WORKSTATION", "SPECTRO_SHARING_STRATEGY", "SLURM_PROCID"}
    assert expected <= set(found)
    assert "SPECTRO_REPO_DIR" in _shell_variables()


def test_every_variable_is_documented(read_doc: Callable[[str], str]) -> None:
    documented = backticked_names(read_doc("reference/environment.md"))
    variables = {**_shell_variables(), **_python_variables()}
    missing = {
        name: str(path)
        for name, path in sorted(variables.items())
        if name not in documented
    }
    assert not missing, f"undocumented environment variables (first reader): {missing}"
