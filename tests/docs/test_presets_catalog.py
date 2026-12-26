"""Every active experiment and optimization preset is in the preset catalog."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from .conftest import REPO_ROOT, backticked_names

_GROUPS = REPO_ROOT / "configs" / "hydra"


@pytest.mark.parametrize("group", ["experiment", "optimization"])
def test_every_preset_is_catalogued(group: str, read_doc: Callable[[str], str]) -> None:
    documented = backticked_names(read_doc("reference/presets.md"))
    presets = sorted(p.stem for p in (_GROUPS / group).glob("*.yaml"))
    assert presets, f"no presets found under configs/hydra/{group}/"
    missing = [name for name in presets if name not in documented]
    assert not missing, (
        f"configs/hydra/{group}/ presets missing from docs/reference/presets.md: "
        f"{missing}"
    )
