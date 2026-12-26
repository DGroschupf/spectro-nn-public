"""Every helper script and every SLURM submit script is documented."""

from __future__ import annotations

from collections.abc import Callable

from .conftest import REPO_ROOT, backticked_names


def test_every_helper_script_is_listed(read_doc: Callable[[str], str]) -> None:
    documented = backticked_names(read_doc("reference/scripts.md"))
    scripts = sorted(
        p.name
        for p in (REPO_ROOT / "scripts").iterdir()
        if p.is_file() and p.suffix in {".py", ".sh"}
    )
    missing = [name for name in scripts if name not in documented]
    assert not missing, f"scripts/ missing from docs/reference/scripts.md: {missing}"


def test_every_slurm_script_is_listed(read_doc: Callable[[str], str]) -> None:
    documented = backticked_names(read_doc("slurm.md"))
    slurm = REPO_ROOT / "slurm"
    scripts = sorted(p.name for p in slurm.glob("*.sh") if p.name != "lib.sh")
    missing = [name for name in scripts if name not in documented]
    assert not missing, f"slurm/*.sh scripts missing from docs/slurm.md: {missing}"
