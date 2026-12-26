"""Gradient-based salience (saliency) mapping for trained spectro models.

Backs ``spectro salience``. Answers *which input voxels most influence the
predicted activity in a chosen region* by back-propagating a scalar target —
the summed model output over that region — onto the input voxels, then taking
the absolute gradient. This is vanilla saliency (Simonyan et al., 2013) with an
optional SmoothGrad average (Smilkov et al., 2017) to suppress gradient noise.

Model / config / stats loading is shared verbatim with pure inference
(:mod:`spectro_nn.application.inference`) so a checkpoint that works for
``spectro infer`` works here unchanged. For each input the tool writes:

* ``<stem>_salience.npz`` — the source arrays copied through plus a
  ``salience`` volume (channel-aggregated, same shape as the input), a
  ``salience_channels`` array ``(C, D, H, W)``, a ``salience_input_volume``
  (the anatomy the map was computed against, keyed stably so downstream
  viewers don't need the model's config-specific input key name), and —
  when ``also_infer`` — the model ``inference`` prediction.
* ``<stem>_salience.png`` — a montage of axial slices with the salience heatmap
  overlaid on the input, so the map is visualised *on* the anatomy directly.

Unlike inference, the forward pass here is a single whole-patch call (gradients
must flow, so MONAI's no-grad sliding window is bypassed). The saliency is
computed on a ``patch_size`` window centred on the target region — tractable in
memory and architecture-agnostic — and painted back into full-volume coordinates
so the overlay lines up with the input.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from spectro_nn.application.inference import (
    _build_model,
    _denorm_scale,
    _load_stats,
    _patch_size,
    _predict,
    _require_stats_for_method,
    _resolve_device,
    _stack_inputs,
    _to_3d,
    load_config,
)

if TYPE_CHECKING:
    import torch

    from spectro_nn.config.experiment import ExperimentConfig

logger = logging.getLogger(__name__)

Target = Literal["whole", "body", "kidney", "lesion"]


# ---------------------------------------------------------------------------
# Region weighting + patch cropping
# ---------------------------------------------------------------------------


def _region_weight(
    target: Target,
    payload: dict[str, np.ndarray],
    config: ExperimentConfig,
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Build the output-voxel weight mask the saliency target sums over.

    ``whole`` weights every voxel equally; ``body`` uses the body-mask array;
    ``kidney`` and ``lesion`` slice the multi-label ``lesion_map`` (labels 1/2 =
    kidneys, >= 3 = lesions). A missing or empty mask is a hard error — a silent
    fall-back to the whole volume would answer a different question than asked.
    """
    if target == "whole":
        return np.ones(shape, dtype=np.float32)

    if target == "body":
        key = config.data.body_mask_key
        if key not in payload:
            msg = f"target='body' needs the '{key}' array in the input npz."
            raise ValueError(msg)
        mask = _to_3d(payload[key], key) > 0.5
    else:  # kidney / lesion
        key = config.data.lesion_map_key or "lesion_map"
        if key not in payload:
            msg = (
                f"target='{target}' needs the lesion-map array '{key}' in the "
                "input npz (label 1/2 = kidney, >= 3 = lesion)."
            )
            raise ValueError(msg)
        lm = _to_3d(payload[key], key)
        mask = (
            np.isin(np.round(lm), (1, 2)) if target == "kidney" else np.round(lm) >= 3
        )

    if not mask.any():
        msg = f"target='{target}' selected an empty region (no matching voxels)."
        raise ValueError(msg)
    return mask.astype(np.float32)


def _centroid(mask: np.ndarray) -> tuple[int, int, int]:
    """Integer centroid of the nonzero voxels of ``mask`` (volume centre if empty)."""
    idx = np.argwhere(mask > 0)
    if idx.size == 0:
        return tuple(s // 2 for s in mask.shape)  # type: ignore[return-value]
    c = idx.mean(axis=0).round().astype(int)
    return int(c[0]), int(c[1]), int(c[2])


def _patch_bounds(center: int, size: int, extent: int) -> tuple[int, int]:
    """Clamp a centred window of ``size`` to ``[0, extent]`` along one axis.

    ``size < 0`` is MONAI's "this axis in full" sentinel, which
    ``CroppingConfig.resolved_patch_size`` returns on the in-plane axes of a
    ``patch_geometry: z_slider`` run -- ``(patch_size[0], -1, -1)``. Without
    this case the arithmetic below ran on -1 and produced an INVERTED slice:
    for centre 102 in a 204-voxel axis, lo = clip(102 - (-1)//2, 0, 205) = 103
    and hi = 103 + (-1) = 102, i.e. slice(103, 102). The crop came out
    (1, C, 160, 0, 0) and `spectro salience` then fed a zero-extent volume to
    the network, so the command was broken for every z_slider run. Taking the
    axis in full is also the geometry such a run actually trained with.
    """
    if size < 0 or size >= extent:
        return 0, extent
    lo = int(np.clip(center - size // 2, 0, extent - size))
    return lo, lo + size


def _crop_to_patch(
    x: torch.Tensor,
    weight: np.ndarray,
    center: tuple[int, int, int],
    patch: tuple[int, int, int],
) -> tuple[torch.Tensor, np.ndarray, tuple[slice, slice, slice]]:
    """Crop input tensor + weight to a ``patch`` window centred on ``center``.

    Returns the cropped ``(1, C, d, h, w)`` tensor, the cropped weight, and the
    spatial ``slices`` locating the crop in full-volume coordinates (used to
    paint the saliency back for the overlay).
    """
    dims = x.shape[2:]
    bounds = [_patch_bounds(center[i], patch[i], dims[i]) for i in range(3)]
    sl = tuple(slice(lo, hi) for lo, hi in bounds)
    x_crop = x[:, :, sl[0], sl[1], sl[2]]
    w_crop = weight[sl[0], sl[1], sl[2]]
    return x_crop, w_crop, sl  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Saliency
# ---------------------------------------------------------------------------


def _saliency_once(
    model: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """One gradient pass: |d(sum of weighted output) / d(input)|, shape (C,D,H,W)."""
    import torch

    x = x.clone().detach().requires_grad_(True)
    out = model(x)
    if out.shape[0] != 1:
        out = out[:1]
    # Sum the (single-channel) output over the weighted region -> scalar.
    scalar = (out.sum(dim=1) * weight).sum()
    grad = torch.autograd.grad(scalar, x)[0]
    return grad[0].abs()


def _compute_saliency(
    model: torch.nn.Module,
    x: torch.Tensor,
    weight: np.ndarray,
    *,
    method: str,
    samples: int,
    noise: float,
    device: torch.device,
) -> np.ndarray:
    """Vanilla or SmoothGrad saliency for a patch; returns ``(C, D, H, W)`` float32."""
    import torch

    x = x.to(device)
    w = torch.from_numpy(weight).to(device)

    if method == "vanilla":
        sal = _saliency_once(model, x, w)
    else:  # smoothgrad
        spread = float(x.max() - x.min()) or 1.0
        sigma = noise * spread
        acc = torch.zeros_like(x[0])
        for _ in range(max(1, samples)):
            noisy = x + torch.randn_like(x) * sigma
            acc += _saliency_once(model, noisy, w)
        sal = acc / max(1, samples)

    return sal.detach().cpu().numpy().astype(np.float32)


def _normalize01(vol: np.ndarray, pct: float = 99.0) -> np.ndarray:
    """Robustly scale a volume to [0, 1] by its ``pct`` percentile (0 if flat)."""
    hi = float(np.percentile(vol, pct)) if vol.size else 0.0
    if hi <= 0.0:
        return np.zeros_like(vol, dtype=np.float32)
    return np.clip(vol / hi, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Visualisation (PIL, no matplotlib dependency)
# ---------------------------------------------------------------------------


_SALIENCE_STOPS = np.array(
    [
        (0.00, 0.0, 0.0, 0.0),  # black
        (0.33, 0.0, 0.0, 1.0),  # blue
        (0.66, 0.0, 1.0, 0.0),  # green
        (1.00, 1.0, 1.0, 0.0),  # yellow
    ]
)


def _hot_rgb(s: np.ndarray) -> np.ndarray:
    """Map [0, 1] to a monotone-brightness black->blue->green->yellow colormap."""
    s = np.clip(s, 0.0, 1.0)
    pos = _SALIENCE_STOPS[:, 0]
    channels = (_SALIENCE_STOPS[:, 1], _SALIENCE_STOPS[:, 2], _SALIENCE_STOPS[:, 3])
    return np.stack([np.interp(s, pos, ch) for ch in channels], axis=-1)


def _overlay_slice(gray: np.ndarray, sal: np.ndarray) -> np.ndarray:
    """Blend a salience heatmap over a grayscale slice; returns (H, W, 3) uint8."""
    base = np.repeat(gray[..., None], 3, axis=-1)
    heat = _hot_rgb(sal)
    alpha = (sal[..., None]) ** 0.5  # emphasise where salience is non-trivial
    rgb = base * (1.0 - alpha) + heat * alpha
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def _pick_slices(sal: np.ndarray, count: int) -> list[int]:
    """Choose ``count`` axis-0 slice indices spanning the salient region."""
    per_slice = sal.reshape(sal.shape[0], -1).sum(axis=1)
    depth = sal.shape[0]
    if per_slice.sum() <= 0:
        return list(np.linspace(0, depth - 1, min(count, depth)).round().astype(int))
    nz = np.argwhere(per_slice > 0).ravel()
    lo, hi = int(nz.min()), int(nz.max())
    return list(np.linspace(lo, hi, min(count, hi - lo + 1)).round().astype(int))


def _render_montage(
    input_vol: np.ndarray,
    salience: np.ndarray,
    out_png: Path,
    n_slices: int,
) -> None:
    """Write a horizontal montage of overlaid axial slices to ``out_png``."""
    from PIL import Image

    gray = _normalize01(input_vol, pct=99.0)
    sal = _normalize01(salience, pct=99.0)
    indices = _pick_slices(sal, n_slices)
    tiles = [_overlay_slice(gray[i], sal[i]) for i in indices]
    if not tiles:
        return
    montage = np.concatenate(tiles, axis=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(montage).save(out_png)
    logger.info("wrote %s", out_png)


# ---------------------------------------------------------------------------
# Per-file driver
# ---------------------------------------------------------------------------


def _salience_npz(
    npz_path: Path,
    model: torch.nn.Module,
    config: ExperimentConfig,
    stats: dict[str, float],
    device: torch.device,
    out_dir: Path,
    *,
    target: Target,
    method: str,
    samples: int,
    noise: float,
    also_infer: bool,
    make_png: bool,
    n_slices: int,
) -> list[Path]:
    """Compute + save salience (and optional prediction) for one npz file."""
    with np.load(npz_path) as data:
        payload = {name: data[name] for name in data.files}

    if "recon_noisy_act_conc" not in payload and "recon_act_conc" in payload:
        payload["recon_noisy_act_conc"] = payload["recon_act_conc"]
    elif "recon_act_conc" not in payload and "recon_noisy_act_conc" in payload:
        payload["recon_act_conc"] = payload["recon_noisy_act_conc"]

    keys = list(config.data.model_input_keys)
    x = _stack_inputs(
        payload,
        keys,
        stats,
        config,
        body_mask=payload.get(config.data.body_mask_key),
    )
    vol_shape = tuple(x.shape[2:])

    weight = _region_weight(target, payload, config, vol_shape)  # type: ignore[arg-type]
    center = _centroid(weight)
    patch = _patch_size(config)
    x_crop, w_crop, sl = _crop_to_patch(x, weight, center, patch)

    sal_patch = _compute_saliency(
        model,
        x_crop,
        w_crop,
        method=method,
        samples=samples,
        noise=noise,
        device=device,
    )  # (C, d, h, w)

    # Paint the patch saliency back into full-volume coordinates.
    sal_channels = np.zeros((sal_patch.shape[0], *vol_shape), dtype=np.float32)
    sal_channels[:, sl[0], sl[1], sl[2]] = sal_patch
    salience = sal_channels.max(axis=0)  # channel-aggregated importance

    # Stable key so downstream viewers (e.g. the Streamlit 3D viewer) can find
    # the anatomy the salience was computed against without knowing the
    # model's config-specific input key name.
    primary = _to_3d(payload[keys[0]], keys[0])
    payload["salience"] = salience
    payload["salience_channels"] = sal_channels
    payload["salience_target"] = np.array(target)
    payload["salience_input_volume"] = primary

    if also_infer:
        pred_np = _predict(model, x, config)
        scale = _denorm_scale(config, stats)
        if scale is not None:
            pred_np = pred_np * scale
        payload["inference"] = np.squeeze(pred_np)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    out_npz = out_dir / f"{npz_path.stem}_salience.npz"
    np.savez_compressed(out_npz, **payload)
    logger.info("wrote %s", out_npz)
    written.append(out_npz)

    if make_png:
        out_png = out_dir / f"{npz_path.stem}_salience.png"
        _render_montage(primary, salience, out_png, n_slices)
        if out_png.exists():
            written.append(out_png)

    return written


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def run_salience(
    *,
    run_dir: Path | None = None,
    config_path: Path | None = None,
    checkpoint: Path | None = None,
    npz_input: Path | None = None,
    output: Path = Path("salience_out"),
    device: str = "auto",
    target: Target = "whole",
    method: str = "vanilla",
    samples: int = 16,
    noise: float = 0.15,
    also_infer: bool = True,
    make_png: bool = True,
    n_slices: int = 6,
) -> list[Path]:
    """Compute gradient saliency for one or more npz inputs; return written paths.

    ``npz_input`` is a single ``.npz`` or a folder of them (recursed). The model,
    config and normalization stats are loaded exactly as :func:`run_inference`.
    """
    if npz_input is None:
        msg = "Provide --input pointing at an .npz file or a folder of them."
        raise ValueError(msg)
    if method not in ("vanilla", "smoothgrad"):
        msg = f"Unknown method '{method}' (choose vanilla | smoothgrad)."
        raise ValueError(msg)

    config = load_config(run_dir, config_path)
    stats = _load_stats(run_dir)
    _require_stats_for_method(config, stats, run_dir)

    dev = _resolve_device(device)
    model = _build_model(config, run_dir, checkpoint, dev)

    if npz_input.is_dir():
        files = sorted(p for p in npz_input.rglob("*.npz") if p.is_file())
        if not files:
            msg = f"No .npz files found below {npz_input}"
            raise FileNotFoundError(msg)
    elif npz_input.is_file():
        files = [npz_input]
    else:
        msg = f"Input not found: {npz_input}"
        raise FileNotFoundError(msg)

    written: list[Path] = []
    total = len(files)
    for idx, f in enumerate(files, 1):
        logger.info("%d/%d salience for %s …", idx, total, f.name)
        written += _salience_npz(
            f,
            model,
            config,
            stats,
            dev,
            output,
            target=target,
            method=method,
            samples=samples,
            noise=noise,
            also_infer=also_infer,
            make_png=make_png,
            n_slices=n_slices,
        )
    logger.info("Done — %d file(s) written to %s", len(written), output)
    return written
