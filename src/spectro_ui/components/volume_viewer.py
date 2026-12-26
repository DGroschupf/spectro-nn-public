"""NiiVue-based volume viewer for in-memory NPZ arrays.

NiiVue can only fetch volumes as files, so this materialises each squeezed
3D array to a NIfTI on disk (cached by content hash) and hands it to the
shared :mod:`spectro_ui.components.niivue_viewer` — the same WebGL viewer
used by ``spectro``'s data viewer. Supports 2D slice (triplanar / single /
side-by-side), alpha-composited 3D volume rendering, and MIP ("max pixel",
the standard nuc-med rotatable view).

All slicing / rotation / zoom happen client-side in WebGL — Streamlit only
reruns when the volume set or the controls below change. The controls are one
toolbar row plus two popovers (colour window, view options): what you change
per look stays visible, what you set once gets out of the way of the image.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

from spectro_ui.components import niivue_viewer as nv
from spectro_ui.services import volume_service

_CACHE_DIR = Path(tempfile.gettempdir()) / "spectro_nn_viewer_nifti"


@st.cache_data(show_spinner=False, max_entries=64)
def _materialize(arr: np.ndarray, name: str) -> str:
    """Write a 3D array to a NIfTI (identity affine) and return its path.

    Cached on array content so re-renders of the same volume reuse the file.
    Identity affine is fine: these are model in/out grids without spatial
    metadata, and slicing/rotation/MIP do not need a true patient affine.

    The model arrays are stored ``(Z, Y, X)`` (axial slice axis first — the
    same convention the old plotly slice viewer used). NiiVue, reading a
    NIfTI with an identity affine, maps voxel dim0→X (sagittal), dim1→Y
    (coronal), dim2→Z (axial). Writing the array as-is would therefore show
    the axial stack as sagittal and vice-versa. Reverse the axes to
    ``(X, Y, Z)`` so the planes match NiiVue's orientation — and match how
    ``spectro`` renders its on-disk NIfTI files (which are already axial-last).

    Written as int16 with a scaling header — see
    :func:`spectro_ui.services.volume_service.as_display_nifti`.
    """
    import nibabel as nib  # heavy — local import

    a = np.squeeze(np.asarray(arr)).astype(np.float32)
    if a.ndim == 3:
        a = np.ascontiguousarray(a.transpose(2, 1, 0))
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(a.tobytes()).hexdigest()[:16]
    out = _CACHE_DIR / f"{name}_{digest}.nii.gz"
    if not out.exists():
        nib.save(volume_service.as_display_nifti(a), str(out))
    return str(out)


def _apply_body_mask(
    vols: dict[str, np.ndarray], mask3d: np.ndarray
) -> dict[str, np.ndarray]:
    """Zero every voxel outside ``mask3d``; leave shape-mismatched vols as-is."""
    mismatch = False
    masked: dict[str, np.ndarray] = {}
    for label, vol in vols.items():
        if vol.shape == mask3d.shape:
            masked[label] = np.where(mask3d, vol, 0).astype(vol.dtype)
        else:
            masked[label] = vol
            mismatch = True
    if mismatch:
        st.warning(
            "Body mask shape does not match some volumes — those were left unmasked."
        )
    return masked


WINDOW_PERCENTILES: dict[str, float] = {
    "99.9 %": 99.9,
    "99 %": 99.0,
    "95 %": 95.0,
    "max": 100.0,
}
"""Presets for the shared colour window, as percentiles of the body voxels.

A single hard-coded 99.9th percentile is right for activity maps and wrong for
a segmentation or a nearly-empty salience map, and typing two numbers to find
that out is not a control anyone uses twice.
"""


RENDER_QUALITY: dict[str, tuple[float, float]] = {
    "sharp": (0.0, 0.0),
    "balanced": (0.0, 1.0),
    "fast": (1.0, 0.5),
}
"""``quality -> (idle DPR, interaction DPR)``; ``0`` means the browser's own.

NiiVue's 3D pass raycasts one sample per voxel per fragment with no quality
uniform, so cost is fragments x ray steps and the device-pixel ratio is the
only lever. On a Retina display "balanced" quarters the work while the mouse
is down and re-renders sharp on release; "fast" also caps the idle render for
machines where even a static 3D frame is slow.
"""


@dataclass(frozen=True)
class ViewSettings:
    """What the toolbar decided — everything except the colour windows."""

    layout: str
    render_mode: str
    colormap: str
    height: int
    show_colorbar: bool
    show_crosshair: bool
    show_orientation: bool
    sync_panels: bool
    body_only: bool
    quality: str


def _percentile_window(
    vols: dict[str, np.ndarray], mask3d: np.ndarray | None, pct: float
) -> tuple[float, float]:
    """``(0, pct-th percentile)`` over body voxels, pooled across volumes.

    Pooling keeps every panel on one comparable scale; without a mask the zero
    voxels are dropped instead, since a mostly-empty field of view would
    otherwise pull every percentile down to zero.
    """
    samples: list[np.ndarray] = []
    for vol in vols.values():
        sel = (
            vol[mask3d]
            if mask3d is not None and vol.shape == mask3d.shape
            else vol[vol != 0]
        )
        if sel.size:
            samples.append(np.asarray(sel).ravel())
    if not samples:
        return 0.0, 1.0
    pooled = np.concatenate(samples)
    hi = float(np.percentile(pooled, pct))
    if hi <= 0.0:
        hi = float(pooled.max()) or 1.0
    return 0.0, hi


def _default_window(
    vols: dict[str, np.ndarray], mask3d: np.ndarray | None
) -> tuple[float, float]:
    """The window a viewer opens on: 0 → 99.9th percentile of body voxels."""
    return _percentile_window(vols, mask3d, 99.9)


def _default_diff_window(diffs: dict[str, np.ndarray]) -> tuple[float, float]:
    """Symmetric ``(-p99.9, +p99.9)`` of |value|, pooled across every diff.

    Pooling across all diffs (not only the shown ones) keeps the scale stable
    as panels are toggled on and off.
    """
    samples = [np.asarray(v[v != 0]).ravel() for v in diffs.values() if (v != 0).any()]
    if not samples:
        return -1.0, 1.0
    hi = float(np.percentile(np.abs(np.concatenate(samples)), 99.9))
    if hi <= 0.0:
        hi = float(np.abs(np.concatenate(samples)).max()) or 1.0
    return -hi, hi


def _set_window(key: str, bounds: tuple[float, float], suffix: str = "") -> None:
    lo, hi = bounds
    st.session_state[f"{key}_min{suffix}"] = lo
    st.session_state[f"{key}_max{suffix}"] = hi


def _window_controls(
    vols: dict[str, np.ndarray], mask3d: np.ndarray | None, key: str
) -> tuple[float, float]:
    """Shared intensity window: percentile presets plus editable bounds."""
    if f"{key}_max" not in st.session_state:
        _set_window(key, _default_window(vols, mask3d))
    with st.popover("Window", icon=":material/exposure:"):
        st.caption("Shared colour window — every main panel uses it.")
        preset_cols = st.columns(len(WINDOW_PERCENTILES))
        for col, (label, pct) in zip(
            preset_cols, WINDOW_PERCENTILES.items(), strict=True
        ):
            if col.button(label, key=f"{key}_pct_{pct}", width="stretch"):
                _set_window(key, _percentile_window(vols, mask3d, pct))
                st.rerun()
        c1, c2 = st.columns(2)
        c1.number_input("Min", key=f"{key}_min", format="%.4g")
        c2.number_input("Max", key=f"{key}_max", format="%.4g")
        st.caption(
            "Presets are percentiles of the body voxels (non-zero voxels when "
            "no body mask is present)."
        )
    return float(st.session_state[f"{key}_min"]), float(st.session_state[f"{key}_max"])


def _diff_window_controls(
    diffs: dict[str, np.ndarray], key: str, mode: str
) -> tuple[float, float]:
    """Shared, symmetric window for the diff panels, per unit mode.

    ``mode`` ("absolute" | "percent") keys the state separately so switching
    units does not reuse the other one's scale.
    """
    suffix = f"_diff_{mode}"
    if f"{key}_max{suffix}" not in st.session_state:
        _set_window(key, _default_diff_window(diffs), suffix)
    unit = " (%)" if mode == "percent" else ""
    with st.popover("Diff window", icon=":material/exposure_neg_1:"):
        st.caption(f"Shared window for every diff panel{unit}.")
        if st.button("Reset to ±99.9 %", key=f"{key}_reset{suffix}", width="stretch"):
            _set_window(key, _default_diff_window(diffs), suffix)
            st.rerun()
        c1, c2 = st.columns(2)
        c1.number_input("Min", key=f"{key}_min{suffix}", format="%.4g")
        c2.number_input("Max", key=f"{key}_max{suffix}", format="%.4g")
    return (
        float(st.session_state[f"{key}_min{suffix}"]),
        float(st.session_state[f"{key}_max{suffix}"]),
    )


def _toolbar(key: str, has_mask: bool, height: int) -> ViewSettings:
    """One row of the controls that change what you look at.

    The rest (colorbar, crosshair, orientation labels, panel sync, height) sit
    behind a popover: they are set once and then never touched, and as a
    permanent four-column block they pushed the image itself below the fold.
    """
    with st.container(horizontal=True, vertical_alignment="bottom"):
        layout = st.segmented_control(
            "Layout",
            options=["side_by_side", "triplanar", "single"],
            format_func=lambda s: {
                "side_by_side": "Side by side",
                "triplanar": "Triplanar",
                "single": "Overlay",
            }[s],
            default="side_by_side",
            key=f"{key}_layout",
        )
        render_mode = st.segmented_control(
            "Display",
            options=["slice", "render", "mip"],
            format_func=lambda m: {
                "slice": "2D slice",
                "render": "3D render",
                "mip": "MIP",
            }[m],
            default="slice",
            key=f"{key}_mode",
            help="Slice = cross-sections. 3D render = alpha-composited volume "
            "rendering. MIP = additive-blend max-pixel projection, rotatable "
            "by dragging.",
        )
        body_only = (
            st.checkbox(
                "Body only",
                value=True,
                key=f"{key}_bodymask",
                help="Zero out voxels outside the segmentation_body mask before "
                "rendering — shows only activity inside the patient.",
            )
            if has_mask
            else False
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        default_cmap = "hot" if "hot" in nv.COLORMAPS else nv.COLORMAPS[0]
        colormap = st.selectbox(
            "Colormap",
            options=list(nv.COLORMAPS),
            index=list(nv.COLORMAPS).index(default_cmap),
            key=f"{key}_cmap",
            label_visibility="collapsed",
        )
        with st.popover("View options", icon=":material/tune:"):
            show_colorbar = st.checkbox("Colorbar", value=True, key=f"{key}_colorbar")
            show_crosshair = st.checkbox(
                "Crosshair", value=True, key=f"{key}_crosshair"
            )
            show_orientation = st.checkbox(
                "Orientation labels", value=True, key=f"{key}_orient"
            )
            sync_panels = st.checkbox(
                "Sync panels",
                value=True,
                key=f"{key}_sync",
                help="Side by side only: synchronise slice / zoom / rotation "
                "across canvases.",
            )
            quality = st.selectbox(
                "3D render quality",
                options=list(RENDER_QUALITY),
                index=list(RENDER_QUALITY).index("balanced"),
                format_func=lambda q: {
                    "sharp": "Sharp (full resolution)",
                    "balanced": "Balanced (sharp when idle)",
                    "fast": "Fast (half resolution)",
                }[q],
                key=f"{key}_quality",
                help="3D render / MIP only. The raycast costs one pass per "
                "screen pixel, so dropping the device-pixel ratio while you "
                "drag is what makes rotation fluid on a Retina display.",
            )
            view_h = st.slider(
                "Panel height (px)",
                min_value=360,
                max_value=1200,
                value=height,
                step=20,
                key=f"{key}_height",
            )
    return ViewSettings(
        layout=layout or "side_by_side",
        render_mode=render_mode or "slice",
        colormap=colormap,
        height=int(view_h),
        show_colorbar=bool(show_colorbar),
        show_crosshair=bool(show_crosshair),
        show_orientation=bool(show_orientation),
        sync_panels=bool(sync_panels),
        body_only=bool(body_only),
        quality=quality or "balanced",
    )


def _diff_volumes(
    diff_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Absolute and percent variants of every usable diff pair.

    Both are computed up front so the unit toggle is a dict swap rather than a
    recomputation of every voxel.
    """
    absolute: dict[str, np.ndarray] = {}
    percent: dict[str, np.ndarray] = {}
    for label, pair in (diff_pairs or {}).items():
        if not pair or len(pair) != 2 or pair[0] is None or pair[1] is None:
            continue
        a, b = np.squeeze(pair[0]), np.squeeze(pair[1])
        if a.ndim != 3 or b.ndim != 3 or a.shape != b.shape:
            continue
        absolute[label] = (a - b).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            percent[label] = np.where(a != 0, (a - b) / a * 100.0, 0.0).astype(
                np.float32
            )
    return absolute, percent


def _diff_controls(
    absolute: dict[str, np.ndarray], percent: dict[str, np.ndarray], key: str
) -> tuple[dict[str, np.ndarray], str, tuple[float, float]]:
    """Which diffs to show, in which unit, on which shared window."""
    keys = list(absolute)
    # Pred-vs-input is the diff people open this for; fall back to the first.
    default = [
        k for k in keys if "input" in k.lower() and "prediction" in k.lower()
    ] or keys[:1]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        selected = st.multiselect(
            "Diff panels",
            options=keys,
            default=default,
            key=f"{key}_diffsel",
            help="Difference maps shown as extra panels (diverging colormap).",
        )
        mode = st.segmented_control(
            "Diff unit",
            options=["absolute", "percent"],
            format_func=lambda m: "a − b" if m == "absolute" else "% of a",
            default="absolute",
            key=f"{key}_diffmode",
            help="% deviation = (a − b) / a × 100 for each pair's first "
            "operand a (e.g. Target in 'Target − Prediction').",
        )
        mode = mode or "absolute"
        source = percent if mode == "percent" else absolute
        window = _diff_window_controls(source, key, mode)
    return {k: source[k] for k in selected}, mode, window


def render(
    volumes: dict[str, np.ndarray],
    diff_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    *,
    key: str,
    height: int = 600,
    body_mask: np.ndarray | None = None,
) -> None:
    """Render named 3D volumes in the shared NiiVue viewer.

    ``diff_pairs`` maps a label (e.g. "A − B", "Target − Prediction") to its
    ``(a, b)`` operands; each becomes an extra panel with a diverging colormap
    on a shared symmetric window, switchable between absolute and percent.

    With ``body_mask`` (the ``segmentation_body`` volume) a "Body only" toggle
    zeroes every voxel outside the patient outline before the volumes are
    materialised.
    """
    vols = {k: np.squeeze(v) for k, v in volumes.items() if v is not None}
    vols = {k: v for k, v in vols.items() if v.ndim == 3}
    if not vols:
        st.caption("No 3D volumes to render.")
        return

    mask3d: np.ndarray | None = None
    if body_mask is not None:
        m = np.squeeze(np.asarray(body_mask))
        if m.ndim == 3:
            mask3d = m > 0

    view = _toolbar(key, mask3d is not None, height)
    if view.body_only and mask3d is not None:
        vols = _apply_body_mask(vols, mask3d)
    cal_min, cal_max = _window_controls(vols, mask3d, key)

    absolute, percent = _diff_volumes(diff_pairs)
    diffs: dict[str, np.ndarray] = {}
    diff_mode, (diff_cal_min, diff_cal_max) = "absolute", (-1.0, 1.0)
    if absolute:
        diffs, diff_mode, (diff_cal_min, diff_cal_max) = _diff_controls(
            absolute, percent, key
        )

    layout = view.layout
    cmap = view.colormap
    view_h = view.height
    with st.spinner("Preparing volumes…"):
        specs = [
            nv.VolumeSpec(
                path=Path(_materialize(vol, label.replace(" ", "_"))),
                name=label,
                colormap=cmap,
                opacity=1.0 if (layout != "single" or i == 0) else 0.5,
                cal_min=float(cal_min),
                cal_max=float(cal_max),
            )
            for i, (label, vol) in enumerate(vols.items())
        ]
        panel_titles = list(vols.keys())

        diff_title_suffix = " (%)" if diff_mode == "percent" else ""
        for label, dv in diffs.items():
            cache_name = f"diff_{diff_mode}_{label}".replace(" ", "_")
            specs.append(
                nv.VolumeSpec(
                    path=Path(_materialize(dv, cache_name)),
                    name=f"{label}{diff_title_suffix}",
                    # blue2red is already diverging around zero — a second
                    # colormap_negative layer used to draw its own legend
                    # with an independent auto-range, producing two
                    # mismatched colorbars instead of one shared one.
                    colormap="blue2red",
                    opacity=1.0 if layout != "single" else 0.6,
                    cal_min=float(diff_cal_min),
                    cal_max=float(diff_cal_max),
                )
            )
            panel_titles.append(f"{label}{diff_title_suffix}")

    # Only the raycast modes read these — the viewer ignores the interaction
    # ratio outside of them.
    idle_dpr, drag_dpr = RENDER_QUALITY.get(view.quality, (0.0, 1.0))
    opts = nv.ViewerOptions(
        layout=layout,  # type: ignore[arg-type]
        render_mode=view.render_mode,  # type: ignore[arg-type]
        height_px=view_h,
        show_crosshair=view.show_crosshair,
        show_orientation=view.show_orientation,
        show_colorbar=view.show_colorbar,
        sync_side_by_side=view.sync_panels,
        # One panel per volume (main + diffs) — the default cap of 4 was
        # silently dropping diff panels once main+diff volumes exceeded it.
        max_side_by_side=max(len(specs), 1),
        panel_titles=tuple(panel_titles),
        device_pixel_ratio=idle_dpr if view.render_mode != "slice" else 0.0,
        interaction_device_pixel_ratio=drag_dpr,
    )
    nv.render_viewer(specs, opts)
    st.caption(
        "Mouse wheel to scroll slices · left-drag to pan/rotate · right-drag to "
        "window/level · ctrl-drag to zoom · click a voxel to read its value "
        "per layer under the panel."
    )
