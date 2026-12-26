"""Hatch build hook: bundle ``configs/hydra`` into regular wheels only.

The Hydra tree stays at ``configs/hydra`` in the repo (SLURM scripts, docs and
presets refer to it there). A built wheel carries a copy at
``spectro_nn/_hydra``, where :mod:`spectro_nn.config.install_paths` looks
first. An editable install (``uv sync``) must not get that copy: it would be a
stale snapshot beside the live ``src/`` tree, so the ``force-include`` is added
here, per build, instead of statically in ``pyproject.toml`` (a static one is
applied to editable wheels too).
"""

from __future__ import annotations

from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Adds the config tree to standard (non-editable) wheel builds."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Map ``configs/hydra`` into the wheel unless building editable."""
        if self.target_name == "wheel" and version == "standard":
            build_data["force_include"]["configs/hydra"] = "spectro_nn/_hydra"
