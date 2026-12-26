"""Executable import-weight invariants.

The config layer (and the root test conftest) must stay torch-free: ``spectro
manual`` / ``validate`` / ``db`` and the Streamlit frontend import
``spectro_nn.config`` and must not pay for torch + MONAI. Subprocess-based so
other tests' imports cannot pollute ``sys.modules``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def _torch_loaded_after(code: str) -> bool:
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys\n{code}\nprint('torch' in sys.modules)"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": f"{_REPO / 'src'}:{_REPO}"},
    )
    return proc.stdout.strip() == "True"


def test_config_layer_does_not_import_torch() -> None:
    assert _torch_loaded_after("import spectro_nn.config.experiment") is False


def test_root_conftest_does_not_import_torch() -> None:
    conftest = str(_REPO / "tests" / "conftest.py")
    code = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('conftest', {conftest!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['conftest'] = mod\n"
        "spec.loader.exec_module(mod)"
    )
    assert _torch_loaded_after(code) is False


def test_volume_roles_module_does_not_import_torch() -> None:
    """``core/__init__`` is lazy: a light core module stays light."""
    assert _torch_loaded_after("import spectro_nn.core.volume_roles") is False


def test_lazy_core_package_still_resolves_heavy_names() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectro_nn.core as c\n"
            "assert callable(c.build_model) and callable(c.compute_nmae_body)\n"
            "assert 'build_model' in dir(c)\n"
            "print('ok')",
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": f"{_REPO / 'src'}:{_REPO}"},
    )
    assert proc.stdout.strip() == "ok"
