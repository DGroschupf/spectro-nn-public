"""Tests for the viewer's on-the-wire volume encoding and 3D quality knobs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from spectro_ui.components import niivue_viewer as nv  # noqa: E402
from spectro_ui.components.volume_viewer import RENDER_QUALITY  # noqa: E402
from spectro_ui.services.volume_service import (  # noqa: E402
    as_display_nifti,
    is_display_nifti,
)


def _roundtrip(a: np.ndarray, tmp_path: Path) -> np.ndarray:
    out = tmp_path / "v.nii.gz"
    nib.save(as_display_nifti(a), str(out))
    return nib.load(str(out)).get_fdata(dtype=np.float32)


def test_continuous_volume_survives_int16_quantization(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    a = (rng.random((12, 14, 16), dtype=np.float32) * 3.7e-4).astype(np.float32)
    back = _roundtrip(a, tmp_path)
    span = float(a.max() - a.min())
    assert float(np.abs(back - a).max()) < span / 32000.0


def test_label_volume_is_stored_exactly(tmp_path: Path) -> None:
    a = np.repeat(np.arange(8, dtype=np.float32), 8).reshape(4, 4, 4)
    assert np.array_equal(_roundtrip(a, tmp_path), a)


def test_stored_dtype_is_int16(tmp_path: Path) -> None:
    out = tmp_path / "v.nii.gz"
    nib.save(as_display_nifti(np.ones((3, 3, 3), np.float32) * 2.5), str(out))
    assert nib.load(str(out)).get_data_dtype() == np.int16
    assert is_display_nifti(out)


def test_float32_leftovers_are_not_mistaken_for_the_display_format(
    tmp_path: Path,
) -> None:
    """The salience writers cache on mtime; without this they would keep
    serving volumes written before the int16 switch."""
    out = tmp_path / "old.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.float32), np.eye(4)), str(out))
    assert not is_display_nifti(out)
    assert not is_display_nifti(tmp_path / "missing.nii.gz")


def test_non_finite_values_do_not_poison_the_scaling(tmp_path: Path) -> None:
    a = np.ones((4, 4, 4), np.float32)
    a[0, 0, 0] = np.nan
    a[0, 0, 1] = np.inf
    back = _roundtrip(a, tmp_path)
    assert np.isfinite(back).all()
    assert back[1, 1, 1] == pytest.approx(1.0, abs=1e-3)


def test_quality_presets_only_ever_lower_the_pixel_ratio() -> None:
    for idle, drag in RENDER_QUALITY.values():
        assert idle >= 0.0 and drag >= 0.0
        # 0 means "the browser's own DPR", i.e. the most expensive setting.
        if drag and idle:
            assert drag <= idle


def test_html_carries_the_pixel_ratio_config(tmp_path: Path) -> None:
    path = tmp_path / "v.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.int16), np.eye(4)), str(path))
    html = nv._build_html(
        [nv.VolumeSpec(path=path, name="v")],
        nv.ViewerOptions(
            render_mode="render",
            device_pixel_ratio=1.0,
            interaction_device_pixel_ratio=0.5,
        ),
    )
    assert '"dpr": 1.0' in html
    assert '"interactionDpr": 0.5' in html
    assert "forceDevicePixelRatio: cfg.dpr || 0" in html


def test_slice_mode_never_downscales_during_interaction(tmp_path: Path) -> None:
    """A canvas resize on every 2D click would be jitter for no gain."""
    path = tmp_path / "v.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.int16), np.eye(4)), str(path))
    html = nv._build_html(
        [nv.VolumeSpec(path=path, name="v")],
        nv.ViewerOptions(render_mode="slice", interaction_device_pixel_ratio=0.5),
    )
    assert '"interactionDpr": 0.0' in html


# ---------------------------------------------------------------------------
# Interaction tuning — driven headless through a stubbed NiiVue, because the
# part worth testing (what happens to the pixel ratio and the panel sync while
# the mouse is down) lives in the generated JavaScript.
# ---------------------------------------------------------------------------

_HARNESS = Path(__file__).parent / "js" / "niivue_harness.mjs"


def _drive(tmp_path: Path, **options: object) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    path = tmp_path / "v.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.int16), np.eye(4)), str(path))
    specs = [nv.VolumeSpec(path=path, name=f"v{i}") for i in range(6)]
    html = tmp_path / "viewer.html"
    html.write_text(
        nv._build_html(
            specs,
            nv.ViewerOptions(layout="side_by_side", max_side_by_side=6, **options),  # type: ignore[arg-type]
        ),
        encoding="utf-8",
    )
    out = subprocess.run(
        [node, str(_HARNESS), str(html)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(out.stdout)


def test_dragging_a_3d_panel_drops_the_pixel_ratio_and_the_cross_panel_sync(
    tmp_path: Path,
) -> None:
    result = _drive(tmp_path, render_mode="render", interaction_device_pixel_ratio=1.0)
    idle, dragging, released = result["states"]
    assert result["panels"] == 6

    # Idle: the browser's own DPR (0), every panel broadcasting to the other 5.
    assert idle["dpr"] == [0.0] * 6
    assert idle["syncTargets"] == [5] * 6

    # Dragging: capped DPR, and nobody redraws anybody else.
    assert dragging["dpr"] == [1.0] * 6
    assert dragging["syncTargets"] == [0] * 6
    assert dragging["syncCalls"] == [0] * 6

    # Released: both undone, and the moved camera propagated exactly once.
    assert released["dpr"] == [0.0] * 6
    assert released["syncTargets"] == [5] * 6
    assert released["syncCalls"] == [1] * 6


def test_dragging_a_2d_panel_changes_nothing(tmp_path: Path) -> None:
    """Slice views redraw cheaply; resizing their canvas on every click is
    jitter bought with nothing."""
    result = _drive(tmp_path, render_mode="slice", interaction_device_pixel_ratio=1.0)
    idle, dragging, released = result["states"]
    assert dragging["resizes"] == idle["resizes"] == [0] * 6
    assert dragging["syncTargets"] == released["syncTargets"] == [5] * 6


def test_deferred_sync_can_be_turned_off(tmp_path: Path) -> None:
    result = _drive(
        tmp_path,
        render_mode="render",
        interaction_device_pixel_ratio=1.0,
        defer_sync_while_dragging=False,
    )
    _, dragging, _ = result["states"]
    assert dragging["dpr"] == [1.0] * 6  # the DPR cap is independent
    assert dragging["syncTargets"] == [5] * 6
