"""NiiVue-based volumetric viewer embedded in Streamlit.

Renders one or more NIfTI volumes in the user's browser using the NiiVue
WebGL viewer (loaded from CDN). Volumes are exposed to the browser via
Streamlit's static-file serving — a symlink in ``ui/static/`` points to
each NIfTI on disk so the browser fetches the raw bytes once, without
ever round-tripping through Python or being base64-inflated.

Supported layouts:

- ``single``        — one canvas, volumes overlaid with per-volume opacity.
- ``side_by_side``  — N synced canvases (one volume each).
- ``triplanar``     — single canvas, axial / coronal / sagittal at once.

For best UX every slice change happens entirely client-side (no Streamlit
rerun). Server only re-renders when the *file list* or *display options*
change.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import streamlit as st

# NiiVue UMD bundle. We prefer the self-hosted copy in ``ui/static/`` because
# many corporate networks block unpkg / jsdelivr from the user's browser even
# when the Streamlit server itself has internet access. The public CDNs are
# only used as fallbacks (and also seed the local copy on first run).
_NIIVUE_VERSION = "0.69.0"
_NIIVUE_FILENAME = f"niivue-{_NIIVUE_VERSION}.umd.js"
_NIIVUE_REMOTE_CDNS: tuple[str, ...] = (
    f"https://cdn.jsdelivr.net/npm/@niivue/niivue@{_NIIVUE_VERSION}/dist/niivue.umd.js",
    f"https://unpkg.com/@niivue/niivue@{_NIIVUE_VERSION}/dist/niivue.umd.js",
)

# Streamlit's static file serving rejects any file larger than 200 MiB (see
# ``streamlit.web.server.starlette.starlette_server_config.MAX_APP_STATIC_FILE_SIZE``)
# with a 404, so this cap is dictated by the framework. NiiVue itself can
# happily handle larger volumes — but they would need to be served via a
# different mechanism (e.g. a side-car HTTP server). Crop/resample upstream
# before exceeding this.
MAX_FILE_BYTES = 200 * 1024 * 1024  # 200 MiB — Streamlit's own limit

_STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
_STATIC_URL_PREFIX = "app/static"
_MAX_CACHED_FILES = 64  # max published volumes / HTML files kept on disk


# Once the server-side CDN fetch fails (firewalled host), every subsequent
# render would otherwise re-attempt it and stall ~30s on the urlopen timeouts.
# Latch the outcome so we try the network at most once per process.
_NIIVUE_NET_TRIED = False


def _ensure_local_niivue() -> str | None:
    """Return the iframe-relative URL of the self-hosted NiiVue bundle.

    If the bundle is missing from ``ui/static/`` we try to fetch it from one
    of the public CDNs (server-side, where outbound HTTPS is typically
    allowed even when the user's browser is firewalled). Returns ``None``
    if the bundle could not be made available — callers then have to fall
    back to loading directly from the remote CDNs in the browser.

    The network fetch is attempted at most once per process: on a firewalled
    host it would otherwise block every Streamlit rerun for ~30s on the
    per-CDN ``urlopen`` timeouts.
    """
    global _NIIVUE_NET_TRIED  # noqa: PLW0603 - process-wide one-shot latch: the CDN fetch must run at most once

    local = _STATIC_DIR / _NIIVUE_FILENAME
    if local.exists() and local.stat().st_size > 0:
        return f"/{_STATIC_URL_PREFIX}/{_NIIVUE_FILENAME}"

    if _NIIVUE_NET_TRIED:
        return None
    _NIIVUE_NET_TRIED = True

    import urllib.error
    import urllib.request

    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    for url in _NIIVUE_REMOTE_CDNS:
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                payload = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
        if payload and b"niivue" in payload[:4096].lower():
            local.write_bytes(payload)
            return f"/{_STATIC_URL_PREFIX}/{_NIIVUE_FILENAME}"
    return None


Layout = Literal["single", "side_by_side", "triplanar"]

RenderMode = Literal["slice", "render", "mip"]

# NiiVue's slice-type integer constants (kept in sync with niivue.SLICE_TYPE).
_SLICE_AXIAL = 0
_SLICE_MULTIPLANAR = 3
_SLICE_RENDER = 4

# Colormaps exposed by NiiVue out of the box that make sense for medical data.
COLORMAPS: tuple[str, ...] = (
    "gray",
    "hot",
    "jet",
    "viridis",
    "plasma",
    "magma",
    "inferno",
    "turbo",
    "bone",
    "cool",
    "winter",
    "red",
    "green",
    "blue",
    "redyell",
    "blue2red",
)

# Custom colormap matching the black->blue->green->yellow ramp used by the
# offline salience PNG montage (spectro_nn.application.salience._hot_rgb) —
# keeps the interactive 3D salience view visually identical to the static
# overlay. NiiVue's addColormap schema: R/G/B/A in 0-255, I = stop position
# (0-255) along the ramp.
SALIENCE_COLORMAP_NAME = "spectro_salience"
SALIENCE_COLORMAP: dict = {
    "R": [0, 0, 0, 255],
    "G": [0, 0, 255, 255],
    "B": [0, 255, 0, 0],
    "A": [255, 255, 255, 255],
    "I": [0, 84, 168, 255],
}

# Hard black/grey step colormap for binary-ish overlays (e.g. lesion maps):
# intended for data pre-thresholded to {0, 1} — 0 -> black, 1 -> grey.
LESION_COLORMAP_NAME = "spectro_lesion"
LESION_COLORMAP: dict = {
    "R": [0, 180],
    "G": [0, 180],
    "B": [0, 180],
    "A": [255, 255],
    "I": [0, 255],
}


@dataclass
class VolumeSpec:
    """A single volume layer in the viewer."""

    path: Path
    name: str
    colormap: str = "gray"
    opacity: float = 1.0
    cal_min: float | None = None
    cal_max: float | None = None
    # Negative-side cmap (used for diff / signed volumes); empty disables.
    colormap_negative: str = ""
    # Set False to hide this layer's colorbar (e.g. a grayscale base under a
    # colored overlay, where only the overlay's scale is worth showing).
    colorbar: bool = True


@dataclass
class ViewerOptions:
    """Global viewer-level options."""

    layout: Layout = "side_by_side"
    # ``slice`` keeps the chosen layout (triplanar / axial slice). ``render``
    # switches all canvases to NiiVue's volume-render mode (alpha-composited
    # 3D). ``mip`` uses the same render canvas but enables additive blending
    # for a maximum-intensity-projection look — the standard nuc-med view.
    render_mode: RenderMode = "slice"
    height_px: int = 720
    show_crosshair: bool = True
    show_orientation: bool = True
    show_colorbar: bool = True
    background: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    # When ``layout == "side_by_side"``, sync slice / zoom across canvases.
    sync_side_by_side: bool = True
    # Hold the sync back until the drag ends, in the raycast modes only.
    # NiiVue's ``sync()`` calls ``drawScene()`` on every other panel on every
    # mouse-move, so a synced 6-panel 3D view pays six raycasts per frame to
    # move one camera. Deferring costs the other panels a little lag while
    # the mouse is down and gets the moved panel its own frame rate back.
    defer_sync_while_dragging: bool = True
    initial_slice_type: Layout | None = None
    # Maximum number of canvases rendered for side_by_side layouts.
    max_side_by_side: int = 4
    # Device-pixel ratio the canvases render at (``0`` = the browser's own,
    # which is 2 on a Retina display and therefore 4x the fragments).
    # NiiVue's volume-render pass is a raycast over a RGBA8 3D texture with
    # one sample per voxel and no quality uniform, so its cost is purely
    # fragments x ray steps — this is the only knob that moves 3D frame rate.
    device_pixel_ratio: float = 0.0
    # DPR used *while* the user drags / scrolls / wheels, restored shortly
    # after they stop. ``0`` disables the downscale. Rotating a 3D render at
    # half resolution and re-rendering sharp on idle is the difference
    # between a slideshow and a fluid one, so this is on by default — but it
    # only ever applies to the raycast modes (see :func:`_build_html`), where
    # a canvas resize is worth it. In 2D it would just make every click
    # jitter the image for no gain.
    interaction_device_pixel_ratio: float = 1.0
    extra_class: str = ""
    panel_titles: tuple[str, ...] = field(default_factory=tuple)


class VolumeTooLargeError(ValueError):
    """Raised when a NIfTI exceeds the in-browser embed size budget."""


def _suffixes(p: Path) -> str:
    """Return the lower-cased compound suffix (handles .nii.gz vs .nii)."""
    name = p.name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    if name.endswith(".nii"):
        return ".nii"
    return p.suffix.lower() or ".bin"


def _content_hash(path: Path, stat: os.stat_result) -> str:
    raw = f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _prune_static(prefix: str, keep: int) -> None:
    """Keep the ``keep`` most-recently-touched files matching ``prefix``.

    Any entry whose target has gone missing (dangling symlink from an older
    code path, or a file unlinked under us) is dropped immediately rather
    than ranked — :func:`os.stat` would raise on it.
    """
    candidates: list[tuple[float, Path]] = []
    for entry in _STATIC_DIR.glob(f"{prefix}*"):
        try:
            candidates.append((entry.stat().st_mtime, entry))
        except OSError:
            # Dangling symlink or vanished file — purge.
            with contextlib.suppress(OSError):
                entry.unlink(missing_ok=True)

    candidates.sort(key=lambda t: t[0], reverse=True)
    for _, old in candidates[keep:]:
        with contextlib.suppress(OSError):
            old.unlink(missing_ok=True)


# Memo of volumes already materialised this process, keyed by content
# identity (path + mtime + size). A hit skips the stat/link/utime/prune
# syscalls entirely — the static file is content-hash-named, so an
# unchanged volume always maps to the same already-present file.
_PUBLISHED: dict[tuple[str, int, int], str] = {}


def _publish_volume(path: Path) -> str:
    """Make ``path`` reachable to the browser; return its iframe-relative URL.

    Streamlit's static serving runs every requested path through
    :func:`os.path.realpath` and rejects anything that escapes the static
    root, so plain symlinks pointing at the original NIfTI return ``400
    Bad Request``. We therefore materialise the file inside ``ui/static/``
    via a hardlink (zero-copy, single-filesystem), falling back to a real
    copy when a hardlink isn't possible (cross-filesystem, NFS, etc.).

    Results are memoised per ``(path, mtime, size)`` so repeat renders (every
    Streamlit rerun re-publishes each layer) don't re-issue filesystem
    syscalls or re-run the LRU prune for volumes already on disk.
    """
    stat = path.stat()
    if stat.st_size > MAX_FILE_BYTES:
        mb = stat.st_size / 1024 / 1024
        msg = (
            f"{path} is {mb:.0f} MiB — exceeds the Streamlit static-serving "
            f"limit of {MAX_FILE_BYTES // 1024 // 1024} MiB. Crop or resample "
            "before loading."
        )
        raise VolumeTooLargeError(msg)

    memo_key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _PUBLISHED.get(memo_key)
    if cached is not None and (_STATIC_DIR / cached).exists():
        return cached

    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    suffix = _suffixes(path)
    link_name = f"vol_{_content_hash(path, stat)}{suffix}"
    link_path = _STATIC_DIR / link_name

    # Stale symlinks from older versions (which Streamlit rejects) may still
    # be sitting in the dir — drop them so the new hardlink can take their
    # spot. ``lexists`` matches even dangling symlinks; ``is_symlink`` is the
    # tell-tale for the legacy entry format.
    if link_path.is_symlink() or (
        link_path.exists() and link_path.stat().st_size != stat.st_size
    ):
        link_path.unlink(missing_ok=True)

    if not link_path.exists():
        try:
            os.link(path, link_path)
        except OSError:
            # Different filesystems or unsupported (NFS, Windows w/o admin)
            # — fall back to a streamed copy (never loads the whole volume
            # into memory, unlike read_bytes/write_bytes).
            import shutil

            shutil.copyfile(path, link_path)

    # Bump mtime so the LRU prune treats this as recently used.
    with contextlib.suppress(OSError):
        os.utime(link_path, None)

    _prune_static("vol_", _MAX_CACHED_FILES)
    _PUBLISHED[memo_key] = link_name
    return link_name  # relative URL works because HTML lives in same dir


MAX_COLUMNS = 3
"""Widest a side-by-side grid gets before it wraps onto another row.

Six volumes squeezed into one row left each panel a few dozen pixels wide;
wrapping keeps every panel readable and grows the iframe to match.
"""


def panel_grid(n_panels: int, opts: ViewerOptions) -> tuple[int, int]:
    """``(columns, rows)`` the side-by-side grid uses for *n_panels*."""
    if opts.layout != "side_by_side":
        return 1, 1
    shown = max(1, min(n_panels, opts.max_side_by_side))
    columns = min(shown, MAX_COLUMNS)
    return columns, math.ceil(shown / columns)


def _slice_type_for(layout: Layout, render_mode: RenderMode) -> int:
    if render_mode in {"render", "mip"}:
        return _SLICE_RENDER
    if layout == "triplanar":
        return _SLICE_MULTIPLANAR
    return _SLICE_AXIAL


def _canvas_id(seed: str, suffix: str = "") -> str:
    digest = hashlib.md5(seed.encode("utf-8")).hexdigest()[:10]
    return f"nv_{digest}{suffix}"


def _volume_payload(spec: VolumeSpec) -> dict:
    payload: dict = {
        "url": _publish_volume(spec.path),
        "name": spec.path.name,
        "colormap": spec.colormap,
        "opacity": float(spec.opacity),
    }
    if spec.cal_min is not None:
        payload["cal_min"] = float(spec.cal_min)
    if spec.cal_max is not None:
        payload["cal_max"] = float(spec.cal_max)
    if spec.colormap_negative:
        payload["colormapNegative"] = spec.colormap_negative
    if not spec.colorbar:
        payload["colorbarVisible"] = False
    return payload


def _build_html(volumes: list[VolumeSpec], opts: ViewerOptions) -> str:
    layout = opts.layout
    seed = json.dumps(
        [
            (v.path.as_posix(), v.colormap, v.opacity, v.cal_min, v.cal_max)
            for v in volumes
        ]
        + [layout, opts.show_crosshair, opts.show_orientation, opts.show_colorbar],
    )

    if layout == "side_by_side":
        canvases = [
            (_canvas_id(seed, f"_{i}"), [v])
            for i, v in enumerate(volumes[: opts.max_side_by_side])
        ]
    else:
        canvases = [(_canvas_id(seed), list(volumes))]

    slice_type = _slice_type_for(layout, opts.render_mode)
    bg = list(opts.background)
    is_3d = opts.render_mode in {"render", "mip"}
    # Single-plane layouts (overlay / side-by-side) show ONE plane per canvas,
    # so the per-canvas Axis dropdown can switch that plane (axial / coronal /
    # sagittal). Triplanar shows all three at once and 3D has no plane, so the
    # dropdown only repositions the crosshair there.
    single_plane = layout in {"single", "side_by_side"} and not is_3d

    titles = list(opts.panel_titles)
    canvas_blocks = []
    for idx, (cid, vols) in enumerate(canvases):
        title = ""
        if layout == "side_by_side":
            if idx < len(titles):
                title = titles[idx]
            elif vols:
                title = vols[0].name
        layer_names = [v.name for v in vols]
        canvas_blocks.append(_canvas_html(cid, title, layer_names))

    columns, _rows = panel_grid(len(canvases), opts)
    grid_template = f"repeat({columns}, minmax(0, 1fr))"

    payloads = [
        {
            "canvasId": cid,
            "volumes": [_volume_payload(v) for v in vols],
            # Display names, so the voxel readout labels layers the way the
            # page does rather than by NIfTI filename.
            "layerNames": [v.name for v in vols],
        }
        for cid, vols in canvases
    ]
    config = {
        "panels": payloads,
        "sliceType": slice_type,
        "renderMode": opts.render_mode,
        "is3D": is_3d,
        "showCrosshair": opts.show_crosshair,
        "showOrientation": opts.show_orientation,
        "showColorbar": opts.show_colorbar,
        "background": bg,
        "sync": layout == "side_by_side" and opts.sync_side_by_side,
        "singlePlane": single_plane,
        "dpr": float(opts.device_pixel_ratio),
        "interactionDpr": (
            float(opts.interaction_device_pixel_ratio) if is_3d else 0.0
        ),
        "deferSync": bool(opts.defer_sync_while_dragging) and is_3d,
        "customColormaps": {
            SALIENCE_COLORMAP_NAME: SALIENCE_COLORMAP,
            LESION_COLORMAP_NAME: LESION_COLORMAP,
        },
    }

    # Embed JSON as a JS literal. Escape `</` so the JSON cannot prematurely
    # terminate the surrounding <script> tag (e.g. if a volume name ever
    # contained the substring "</script>").
    config_js = json.dumps(config).replace("</", "<\\/")
    cdn_list: list[str] = []
    local_url = _ensure_local_niivue()
    if local_url is not None:
        cdn_list.append(local_url)
    cdn_list.extend(_NIIVUE_REMOTE_CDNS)
    cdn_list_js = json.dumps(cdn_list)
    return _HTML_TEMPLATE.format(
        cdn_list_js=cdn_list_js,
        grid_template=grid_template,
        row_height=opts.height_px,
        canvases="\n".join(canvas_blocks),
        config_js=config_js,
        extra_class=opts.extra_class,
    )


def _canvas_html(canvas_id: str, title: str, layer_names: list[str]) -> str:
    safe_title = html.escape(title) if title else ""
    title_block = f'<div class="nv-title">{safe_title}</div>' if safe_title else ""
    # Per-layer show/hide toggles. Only useful when >1 volume is overlaid on
    # the same canvas (single / triplanar). Toggling flips layer opacity to 0
    # client-side so users can isolate one modality without a server rerun.
    layers_block = ""
    if len(layer_names) > 1:
        toggles = "".join(
            f'<label class="nv-layer">'
            f'<input type="checkbox" data-canvas="{canvas_id}" '
            f'data-layer="{i}" checked />'
            f"{html.escape(name)}</label>"
            for i, name in enumerate(layer_names)
        )
        layers_block = f'<div class="nv-layers" id="{canvas_id}_layers">{toggles}</div>'
    slider_block = (
        f'<div class="nv-slice" id="{canvas_id}_slice">'
        f'<label for="{canvas_id}_axis">Axis</label>'
        f'<select id="{canvas_id}_axis" data-canvas="{canvas_id}">'
        '<option value="2">Z (axial)</option>'
        '<option value="1">Y (coronal)</option>'
        '<option value="0">X (sagittal)</option>'
        "</select>"
        '<input type="range" min="0" max="100" value="50" step="1" '
        f'id="{canvas_id}_range" data-canvas="{canvas_id}" />'
        f'<span class="nv-slice-val" id="{canvas_id}_val">50</span>'
        "</div>"
    )
    # Voxel readout: which coordinate the crosshair sits on and what every
    # layer holds there. Comparing input / prediction / true by eye says a
    # difference exists; the numbers say how big it is, without exporting the
    # volume to read one voxel.
    readout_block = (
        f'<div class="nv-loc" id="{canvas_id}_loc">'
        "click in the image to read voxel values</div>"
    )
    return (
        f'<div class="nv-cell">{title_block}{layers_block}'
        f'<canvas id="{canvas_id}"></canvas>'
        f"{slider_block}{readout_block}</div>"
    )


def render_viewer(
    volumes: list[VolumeSpec],
    options: ViewerOptions | None = None,
) -> None:
    """Render the NiiVue viewer in the current Streamlit container.

    Writes the generated HTML to ``ui/static/`` and embeds it via
    :func:`streamlit.iframe`. Streamlit's static-serving must be enabled
    (set in ``ui/.streamlit/config.toml``).
    """
    if not volumes:
        st.caption("No volume selected — pick at least one file to render.")
        return
    opts = options or ViewerOptions()
    try:
        html_str = _build_html(volumes, opts)
    except VolumeTooLargeError as exc:
        st.error(str(exc))
        return

    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    html_hash = hashlib.sha1(html_str.encode("utf-8")).hexdigest()[:16]
    html_name = f"viewer_{html_hash}.html"
    html_path = _STATIC_DIR / html_name
    if not html_path.exists():
        html_path.write_text(html_str, encoding="utf-8")
    with contextlib.suppress(NotImplementedError, OSError):
        os.utime(html_path, None, follow_symlinks=False)
    _prune_static("viewer_", _MAX_CACHED_FILES)

    # Streamlit 1.58 deprecated both ``components.v1.html`` and
    # ``components.v1.iframe``; ``st.iframe`` is the supported replacement
    # for URL-based embeds.
    iframe_src = f"/{_STATIC_URL_PREFIX}/{html_name}"
    _, rows = panel_grid(len(volumes), opts)
    st.iframe(iframe_src, height=rows * (opts.height_px + 8) + 90, width="stretch")


_HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: #0b0b0d;
    color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }}
  .nv-grid {{
    display: grid;
    grid-template-columns: {grid_template};
    grid-auto-rows: {row_height}px;
    gap: 8px;
    padding: 6px;
    box-sizing: border-box;
  }}
  .nv-cell {{
    position: relative;
    background: #111114;
    border: 1px solid #1f2937;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .nv-cell canvas {{
    flex: 1 1 auto;
    width: 100% !important;
    height: 100% !important;
    display: block;
  }}
  .nv-title {{
    position: absolute;
    top: 6px;
    left: 8px;
    z-index: 10;
    background: rgba(0,0,0,0.55);
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    color: #d1d5db;
    pointer-events: none;
    max-width: calc(100% - 16px);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .nv-error {{
    color: #fca5a5;
    padding: 12px;
    font-size: 12px;
  }}
  .nv-layers {{
    position: absolute;
    top: 6px;
    right: 8px;
    z-index: 10;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 2px;
    background: rgba(0,0,0,0.55);
    padding: 4px 8px;
    border-radius: 4px;
    font-size: 11px;
    color: #d1d5db;
    max-width: calc(100% - 16px);
  }}
  .nv-layer {{
    display: flex;
    align-items: center;
    gap: 4px;
    cursor: pointer;
    white-space: nowrap;
  }}
  .nv-layer input[type="checkbox"] {{
    accent-color: #1D9E75;
    cursor: pointer;
  }}
  .nv-slice {{
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    background: #0f1115;
    border-top: 1px solid #1f2937;
    font-size: 11px;
    color: #9ca3af;
  }}
  .nv-slice select {{
    background: #1f2937;
    color: #e5e7eb;
    border: 1px solid #374151;
    border-radius: 3px;
    padding: 1px 4px;
    font-size: 11px;
  }}
  .nv-slice input[type="range"] {{
    flex: 1 1 auto;
    accent-color: #1D9E75;
  }}
  .nv-slice-val {{
    width: 32px;
    text-align: right;
    color: #d1d5db;
    font-variant-numeric: tabular-nums;
  }}
  .nv-loc {{
    padding: 3px 8px;
    background: #0f1115;
    border-top: 1px solid #1f2937;
    font-size: 11px;
    color: #9ca3af;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow-x: auto;
    min-height: 17px;
  }}
  .nv-loc b {{
    color: #d1d5db;
    font-weight: 600;
  }}
</style>
</head>
<body>
<div class="nv-grid {extra_class}">
{canvases}
</div>
<div id="nv-error" class="nv-error"></div>
<script>
(function() {{
  const cfg = {config_js};
  const cdns = {cdn_list_js};
  const errBox = document.getElementById('nv-error');
  function fail(msg) {{
    errBox.textContent = msg;
    console.error(msg);
  }}

  function loadScript(url) {{
    return new Promise(function(resolve, reject) {{
      const s = document.createElement('script');
      s.src = url;
      s.async = false;
      s.onload = function() {{ resolve(url); }};
      s.onerror = function() {{ reject(new Error('script load failed: ' + url)); }};
      document.head.appendChild(s);
    }});
  }}

  function loadWithFallback(urls) {{
    return urls.reduce(function(p, url) {{
      return p.catch(function() {{
        console.warn('Trying NiiVue CDN: ' + url);
        return loadScript(url);
      }});
    }}, Promise.reject(new Error('init')));
  }}

  loadWithFallback(cdns).then(function(usedUrl) {{
    if (typeof niivue === 'undefined' || !niivue.Niivue) {{
      fail('NiiVue global not exported by ' + usedUrl);
      return;
    }}
    console.info('NiiVue loaded from ' + usedUrl);
    initViewer();
  }}).catch(function(err) {{
    fail('All NiiVue CDNs failed (' + cdns.join(', ') + '). '
         + 'Check network / firewall. Last error: ' + err.message);
  }});

  function initViewer() {{
  const NV = niivue.Niivue;
  const instances = [];
  const panelByCanvas = {{}};
  Promise.all(cfg.panels.map(function(panel) {{
    const nv = new NV({{
      backColor: cfg.background,
      show3Dcrosshair: cfg.showCrosshair,
      crosshairColor: [1, 1, 0, 1],
      isOrientCube: false,
      isColorbar: cfg.showColorbar,
      // 0 = the browser's own DPR. Anything else caps the raycast's
      // fragment count, which is what 3D render cost scales with.
      forceDevicePixelRatio: cfg.dpr || 0,
      logLevel: 'warn',
    }});
    try {{
      nv.attachTo(panel.canvasId);
    }} catch (e) {{
      fail('attachTo failed: ' + e.message);
      throw e;
    }}
    Object.keys(cfg.customColormaps || {{}}).forEach(function(name) {{
      try {{ nv.addColormap(name, cfg.customColormaps[name]); }} catch (e) {{
        console.warn('addColormap failed: ' + e.message);
      }}
    }});
    nv.setSliceType(cfg.sliceType);
    nv.opts.isOrientationTextVisible = cfg.showOrientation;
    if (cfg.renderMode === 'mip') {{
      // Additive blend approximates a maximum-intensity-projection look in
      // NiiVue's default render shader (no dedicated MIP shader in core).
      nv.opts.isAdditiveBlend = true;
    }}
    instances.push(nv);
    panelByCanvas[panel.canvasId] = nv;
    return nv.loadVolumes(panel.volumes).then(function() {{
      if (cfg.is3D) {{
        hideSlider(panel.canvasId);
      }} else {{
        wireSlider(panel.canvasId, nv);
      }}
      wireToggles(panel.canvasId, nv);
      wireReadout(panel.canvasId, nv, panel.layerNames || []);
    }}).catch(function(err) {{
      fail('Volume load failed: ' + err.message);
    }});
  }})).then(function() {{
    if (cfg.sync && instances.length > 1) {{
      // Mutual sync: every panel broadcasts to all the others, so rotating /
      // zooming / slicing ANY canvas drives the rest. broadcastTo stores a
      // single target list per instance (it overwrites on each call), so we
      // must pass the full "others" array in one call per instance — looping
      // single targets would leave each panel synced to only the last one.
      instances.forEach(function(src) {{
        var others = instances.filter(function(nv) {{ return nv !== src; }});
        try {{
          src.broadcastTo(others, {{ '2d': true, '3d': true }});
        }} catch (e) {{
          console.warn('broadcastTo unavailable: ' + e.message);
        }}
      }});
    }}
    // After broadcastTo: the tuning below snapshots each panel's sync targets.
    wireInteractionTuning(instances);
  }});

  // Cut what a single dragged frame costs in the raycast modes, on two
  // fronts, and undo both the moment the mouse comes back up:
  //
  //   * render at a lower device-pixel ratio — the volume-render pass is a
  //     per-fragment raycast (one sample per voxel, no quality uniform in the
  //     shader), so halving the DPR quarters the work;
  //   * stop broadcasting to the other panels — NiiVue's ``sync()`` calls
  //     ``drawScene()`` on every other instance on every mouse-move, so a
  //     synced six-panel view raycasts six times to move one camera.
  //
  // The DPR switch happens on pointerdown, never mid-drag: NiiVue converts
  // mouse coordinates through ``uiData.dpr``, so changing it between two move
  // events would make the image jump under the cursor.
  function wireInteractionTuning(instances) {{
    const lowDpr = cfg.interactionDpr || 0;
    const deferSync = !!cfg.deferSync && instances.length > 1;
    if (!instances.length || (lowDpr <= 0 && !deferSync)) return;
    const fullDpr = cfg.dpr || 0;  // 0 = the browser's own DPR
    // Snapshot what broadcastTo() wired up, so it can be put back verbatim.
    const syncTargets = instances.map(function(nv) {{ return nv.otherNV || []; }});
    let tuned = false;
    let dragging = false;
    let timer = null;

    function setDpr(value) {{
      instances.forEach(function(nv) {{
        nv.opts.forceDevicePixelRatio = value;
        try {{ nv.resizeListener(); }} catch (e) {{}}
      }});
    }}

    function tuneDown() {{
      if (timer) {{ clearTimeout(timer); timer = null; }}
      if (tuned) return;
      tuned = true;
      if (lowDpr > 0) setDpr(lowDpr);
      // An empty target list makes NiiVue's sync() a no-op without touching
      // syncOpts, so the panels keep their configuration.
      if (deferSync) instances.forEach(function(nv) {{ nv.otherNV = []; }});
    }}

    function tuneUp() {{
      timer = null;
      if (dragging || !tuned) return;
      tuned = false;
      if (deferSync) {{
        instances.forEach(function(nv, i) {{ nv.otherNV = syncTargets[i]; }});
        // sync() bails unless its own canvas has focus, and NiiVue focuses
        // the canvas it is dragging — so this propagates exactly the panel
        // the user just moved, and the others stay no-ops.
        instances.forEach(function(nv) {{
          try {{ nv.sync(); }} catch (e) {{}}
        }});
      }}
      if (lowDpr > 0) setDpr(fullDpr);
    }}

    function endInteraction() {{
      dragging = false;
      tuneUp();
    }}

    window.addEventListener('pointerdown', function() {{
      dragging = true;
      tuneDown();
    }}, true);
    window.addEventListener('pointerup', endInteraction, true);
    window.addEventListener('pointercancel', endInteraction, true);
    // The wheel has no "released" event, so it needs an idle timeout.
    window.addEventListener('wheel', function() {{
      tuneDown();
      timer = setTimeout(tuneUp, 250);
    }}, {{ capture: true, passive: true }});
  }}

  function hideSlider(canvasId) {{
    const el = document.getElementById(canvasId + '_slice');
    if (el) el.style.display = 'none';
  }}

  // Per-layer show/hide. Deselecting a box drops that volume's opacity to 0
  // (remembering its original) so overlaid modalities can be compared one at
  // a time — fully client-side, no Streamlit rerun.
  function wireToggles(canvasId, nv) {{
    const box = document.getElementById(canvasId + '_layers');
    if (!box) return;
    const orig = nv.volumes.map(function(v) {{ return v.opacity; }});
    const boxes = box.querySelectorAll('input[type="checkbox"]');
    boxes.forEach(function(cb) {{
      cb.addEventListener('change', function() {{
        const idx = parseInt(cb.dataset.layer, 10);
        if (!nv.volumes[idx]) return;
        nv.setOpacity(idx, cb.checked ? orig[idx] : 0);
        nv.drawScene();
      }});
    }});
  }}

  // Voxel value readout under each canvas: NiiVue reports the crosshair
  // position and every loaded layer's value there on each location change.
  function fmt(x) {{
    if (x === undefined || x === null || isNaN(x)) return '—';
    const a = Math.abs(x);
    if (a !== 0 && (a >= 1e4 || a < 1e-3)) return x.toExponential(3);
    return x.toFixed(a >= 100 ? 1 : 4);
  }}

  function wireReadout(canvasId, nv, layerNames) {{
    const el = document.getElementById(canvasId + '_loc');
    if (!el) return;
    nv.onLocationChange = function(data) {{
      try {{
        const vox = (data && data.vox) ? data.vox : null;
        const ijk = vox
          ? vox.map(function(v) {{ return Math.round(v); }}).join(', ')
          : '';
        const where = ijk
          ? 'voxel [' + ijk + ']'
          : ((data && data.string) ? String(data.string) : '');
        const values = (data && data.values) ? data.values : [];
        const parts = values.map(function(v, i) {{
          const name = layerNames[i] || v.name || ('layer ' + i);
          return '<b>' + name + '</b> ' + fmt(v.value);
        }});
        el.innerHTML = [where].concat(parts).join(' &nbsp;·&nbsp; ');
      }} catch (e) {{
        // A readout is never worth breaking the viewer over.
      }}
    }};
  }}

  // Axis dropdown value (0=X sagittal, 1=Y coronal, 2=Z axial) → NiiVue
  // SLICE_TYPE (AXIAL=0, CORONAL=1, SAGITTAL=2).
  const AXIS_TO_SLICETYPE = {{ '2': 0, '1': 1, '0': 2 }};

  function wireSlider(canvasId, nv) {{
    const range = document.getElementById(canvasId + '_range');
    const axis = document.getElementById(canvasId + '_axis');
    const valBox = document.getElementById(canvasId + '_val');
    if (!range || !axis) return;

    function dims() {{
      if (!nv.volumes || !nv.volumes.length) return [1, 1, 1];
      const v = nv.volumes[0];
      const h = v.hdr || v;
      return [h.dims ? h.dims[1] : 1, h.dims ? h.dims[2] : 1,
              h.dims ? h.dims[3] : 1];
    }}

    function syncFromCrosshair() {{
      const ax = parseInt(axis.value, 10);
      const d = dims();
      const pos = nv.scene && nv.scene.crosshairPos
        ? nv.scene.crosshairPos : [0.5, 0.5, 0.5];
      const idx = Math.round(pos[ax] * (d[ax] - 1));
      range.max = String(d[ax] - 1);
      range.value = String(idx);
      valBox.textContent = String(idx);
    }}

    function applySlider() {{
      const ax = parseInt(axis.value, 10);
      const d = dims();
      const idx = parseInt(range.value, 10);
      valBox.textContent = String(idx);
      const frac = d[ax] > 1 ? idx / (d[ax] - 1) : 0.5;
      const pos = nv.scene && nv.scene.crosshairPos
        ? nv.scene.crosshairPos.slice() : [0.5, 0.5, 0.5];
      pos[ax] = frac;
      nv.scene.crosshairPos = pos;
      nv.createOnLocationChange && nv.createOnLocationChange();
      nv.drawScene();
    }}

    // On single-plane layouts (overlay / side-by-side) switching the axis
    // also switches the displayed cross-section; on triplanar it just moves
    // the crosshair along the chosen axis.
    axis.addEventListener('change', function() {{
      if (cfg.singlePlane) {{
        const st = AXIS_TO_SLICETYPE[axis.value];
        if (st !== undefined) {{
          try {{ nv.setSliceType(st); }} catch (e) {{}}
        }}
      }}
      syncFromCrosshair();
    }});
    range.addEventListener('input', applySlider);
    syncFromCrosshair();
  }}

  // Keep canvases sized to their cell on resize.
  function syncSize() {{
    instances.forEach(function(nv) {{
      try {{ nv.resizeListener(); }} catch (e) {{}}
    }});
  }}
  window.addEventListener('resize', syncSize);
  setTimeout(syncSize, 200);
  }}  // end initViewer
}})();
</script>
</body>
</html>
"""
