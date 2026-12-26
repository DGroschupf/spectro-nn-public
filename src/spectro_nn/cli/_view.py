"""`spectro view` helper: open exported inference NPZ files in napari.

Decoupled from the experiment config — it works directly on a NPZ file or a
directory of NPZ files, so visualising a result needs no compose step.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np


class _NapariViewer(Protocol):
    """Structural protocol for the subset of napari viewer methods used here."""

    def add_image(self, layer_data: np.ndarray, *, name: str) -> object:
        """Add an image layer to the viewer."""

    def add_labels(self, layer_data: np.ndarray, *, name: str) -> object:
        """Add a label layer to the viewer."""


def collect_npz_files(root: Path) -> list[Path]:
    """Collect NPZ files recursively below a root directory."""
    return sorted(path for path in root.rglob("*.npz") if path.is_file())


def _import_napari_module() -> ModuleType:
    """Import napari lazily so the CLI can run without viewer dependencies."""
    try:
        import napari
    except ModuleNotFoundError as exc:
        msg = "napari is not installed. Install dependencies before visualization."
        raise RuntimeError(msg) from exc
    return napari


def _resolve_viewer_keys(
    available_keys: list[str],
    requested_keys: list[str] | None,
) -> list[str]:
    """Resolve which NPZ keys to display, in a sensible default order."""
    if requested_keys is not None:
        return requested_keys

    key_order = ["inference", "input", "target", "seg", "body_mask"]
    selected_keys = [key for key in key_order if key in available_keys]
    selected_keys.extend(key for key in available_keys if key not in selected_keys)
    return selected_keys


def _add_layer_to_viewer(
    viewer: _NapariViewer,
    layer_name: str,
    layer_data: np.ndarray,
) -> None:
    """Add image or label data based on layer naming (seg/mask -> labels)."""
    if "seg" in layer_name.lower() or "mask" in layer_name.lower():
        viewer.add_labels(layer_data, name=layer_name)
        return
    viewer.add_image(layer_data, name=layer_name)


def _add_npz_layers(
    viewer: _NapariViewer,
    npz_path: Path,
    requested_keys: list[str] | None,
) -> None:
    """Load one NPZ file and add all selected layers to the viewer."""
    with np.load(npz_path) as payload:
        selected_keys = _resolve_viewer_keys(list(payload.files), requested_keys)
        for key in selected_keys:
            if key not in payload:
                continue
            layer_name = f"{npz_path.stem}:{key}"
            layer_data = np.squeeze(np.asarray(payload[key]))
            _add_layer_to_viewer(viewer, layer_name, layer_data)


def launch_napari_viewer(
    npz_files: list[Path], requested_keys: list[str] | None
) -> None:
    """Open the given NPZ files in a napari viewer (blocks until closed)."""
    napari = _import_napari_module()
    viewer = napari.Viewer()
    for npz_path in npz_files:
        _add_npz_layers(viewer, npz_path, requested_keys)
    napari.run()
