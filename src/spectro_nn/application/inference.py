"""Pure inference (prediction only) — no metrics, no ground truth required.

Backs ``spectro infer`` and the Streamlit Run-Inference page. Loads a trained
model + its normalization stats once, then predicts on one of three input forms:

1. a folder of ``.npz`` files (same layout as training) -> ``<stem>_pred.npz``
2. a single ``.npz`` file -> ``<stem>_pred.npz``
3. NIfTI files mapped onto the model's input channels -> a single ``.nii.gz``

For npz inputs the original arrays are copied through and an ``inference`` key
(plus ``inference_denormalized`` / ``inference_target_scale``) is appended,
matching the evaluator export layout so downstream tools (``spectro view``,
``spectro eval-preds``) work unchanged.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import yaml

if TYPE_CHECKING:
    import torch

    from spectro_nn.config.experiment import ExperimentConfig

from spectro_nn.core.preprocessing_version import (
    INFERENCE_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION_KEY,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config / stats / model loading
# ---------------------------------------------------------------------------


def load_config(run_dir: Path | None, config_path: Path | None) -> ExperimentConfig:
    """Load the experiment config from a run dir (config.json) or a YAML/JSON file."""
    from spectro_nn.config.experiment import ExperimentConfig

    if config_path is not None:
        text = config_path.read_text(encoding="utf-8")
        is_json = config_path.suffix == ".json"
        raw = json.loads(text) if is_json else yaml.safe_load(text)
        return ExperimentConfig.model_validate(raw)
    if run_dir is not None:
        cfg_path = run_dir / "checkpoints" / "config.json"
        if not cfg_path.exists():
            msg = (
                f"No config.json at {cfg_path}. With a catalog model alias the "
                "run dir is derived from where the checkpoint resolved, so a "
                "path on another machine means the model was not found under "
                "this workstation's base dir (see the preceding 'not local' "
                "warning). Download the run dir there, or pass --run/--config "
                "explicitly."
            )
            raise FileNotFoundError(msg)
        return ExperimentConfig.model_validate(json.loads(cfg_path.read_text()))
    msg = "Provide either --run (a training run dir) or --config (a config file)."
    raise ValueError(msg)


def _load_stats(run_dir: Path | None) -> dict[str, float]:
    """Load training-time normalization stats from a run dir, if present."""
    if run_dir is None:
        return {}
    for name in ("normalization_stats.yaml", "normalization_stats.json"):
        path = run_dir / name
        if path.exists():
            payload = (
                yaml.safe_load(path.read_text())
                if name.endswith(".yaml")
                else json.loads(path.read_text())
            )
            stats = payload.get("stats") if isinstance(payload, dict) else None
            if isinstance(stats, dict):
                return {k: float(v) for k, v in stats.items()}
    return {}


def _require_stats_for_method(
    config: ExperimentConfig,
    stats: dict[str, float],
    run_dir: Path | None,
) -> None:
    """Fail loudly when normalization is configured but no stats were loaded.

    The percentile scales (and the target denorm via ``stats['target']``) come
    only from this artifact. When ``method`` is not ``none`` but the stats dict
    is empty, every channel would pass through unnormalized — feeding a model
    trained on normalized input near-garbage and producing wrong predictions
    with no error. We refuse instead.
    """
    if config.input_normalization.method == "none" or stats:
        return

    stats_name = config.input_normalization.stats_filename
    if run_dir is not None:
        where = (
            f"Expected '{stats_name}' (or its .json form) in {run_dir}, "
            "next to the run's checkpoints/."
        )
    else:
        where = (
            "Normalization stats can only be loaded from a run dir; pass --run "
            "pointing at the training output instead of (or alongside) --config."
        )
    msg = (
        f"Input normalization method is "
        f"'{config.input_normalization.method}' but no normalization stats were "
        f"loaded — predictions would be computed on unnormalized input. {where}"
    )
    raise ValueError(msg)


def _patch_size(config: ExperimentConfig) -> tuple[int, int, int]:
    """Resolve the sliding-window ROI from cropping (preferred) or training."""
    cropping = config.cropping
    if cropping is not None and cropping.enabled:
        # resolved_patch_size, so a z_slider run tiles only along z. MONAI's
        # sliding_window_inference resolves the -1 axes to the volume extent
        # (fall_back_tuple), which is exactly "one window in-plane".
        ps = cropping.resolved_patch_size
        if isinstance(ps, (tuple, list)) and len(ps) == 3:
            return (int(ps[0]), int(ps[1]), int(ps[2]))
    edge = int(config.training.patch_size)
    return (edge, edge, edge)


def _build_model(
    config: ExperimentConfig,
    run_dir: Path | None,
    checkpoint: Path | None,
    device: torch.device,
) -> torch.nn.Module:
    """Build the architecture and load weights (explicit ckpt or run default)."""
    import torch

    from spectro_nn.core.networks.factory import build_model
    from spectro_nn.io.model_io import load_checkpoint

    patch = _patch_size(config)
    model = build_model(config.model, patch[0])

    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    elif run_dir is not None:
        load_checkpoint(model, run_dir / "checkpoints", "best_model")
    else:
        msg = "No checkpoint to load — pass --model or --run."
        raise ValueError(msg)

    model.eval()
    return model.to(device)


def _resolve_device(name: str) -> torch.device:
    """Resolve 'auto'|'cuda'|'mps'|'cpu' to a torch.device, falling back to CPU."""
    import torch

    from spectro_nn.core.devices import best_available_device

    if name == "auto":
        return torch.device(best_available_device())
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        logger.warning("cuda requested but unavailable; using cpu")
        return torch.device("cpu")
    return dev


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------


def _to_3d(arr: np.ndarray, key: str) -> np.ndarray:
    """Squeeze a leading channel/batch axis and require a 3D volume."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        msg = f"Expected a 3D volume for '{key}', got shape {arr.shape}"
        raise ValueError(msg)
    return arr


def _stack_inputs(
    arrays: dict[str, np.ndarray],
    model_input_keys: list[str],
    stats: dict[str, float],
    config: ExperimentConfig,
    body_mask: np.ndarray | None = None,
) -> torch.Tensor:
    """Normalize + stack the model input channels into a (1, C, D, H, W) tensor.

    The intensity stages are built by
    :func:`~spectro_nn.core.data.transforms.build_model_input_transforms`, the
    same helper chain training and evaluation use — so the CT clamp, the
    percentile scaling and the post-normalization body masking are applied here
    exactly as they were at training time. A hand-rolled copy used to live here
    and silently dropped the CT clamp, feeding raw Hounsfield units on that
    channel while the network expected ``(HU + 1000) / 3000``.

    Every normalization knob is read from *config* rather than passed in, so a
    caller cannot supply preprocessing that disagrees with the trained model.
    """
    import torch

    from spectro_nn.core.data.transforms import (
        BODY_MASK_KEY,
        INPUT_KEY,
        build_model_input_transforms,
    )

    norm = config.input_normalization
    zero_outside = norm.zero_outside_body
    if zero_outside and body_mask is None:
        msg = (
            "input_normalization.zero_outside_body is enabled but no body mask "
            f"is available under key '{config.data.body_mask_key}'. This model "
            "was trained on inputs blanked outside the body; feeding unmasked "
            "input would silently produce wrong predictions."
        )
        raise ValueError(msg)

    sample: dict[str, object] = {}
    for key in model_input_keys:
        if key not in arrays:
            msg = f"Input is missing model_input key '{key}'"
            raise KeyError(msg)
        sample[key] = torch.from_numpy(
            np.ascontiguousarray(_to_3d(arrays[key], key), dtype=np.float32)
        )[None]
    if body_mask is not None:
        sample[BODY_MASK_KEY] = torch.from_numpy(
            np.ascontiguousarray(_to_3d(body_mask, "body_mask"), dtype=np.float32)
        )[None]

    pipeline = build_model_input_transforms(
        model_input_keys=list(model_input_keys),
        normalization_method=str(norm.method),
        percentile_stats=stats or None,
        clip_to_unit_range=bool(norm.clip_to_unit_range),
        zero_outside_body=zero_outside,
        ct_normalization_key=norm.ct.key if norm.ct.enabled else None,
        ct_normalization_min=norm.ct.min_val,
        ct_normalization_max=norm.ct.max_val,
    )
    # Compose is untyped in its return; the chain ends in BuildModelInputd,
    # which writes the assembled (C, D, H, W) tensor under INPUT_KEY.
    normalized = cast("dict[str, object]", pipeline(sample))
    return torch.as_tensor(normalized[INPUT_KEY]).float()[None]


def _load_nifti(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI as RAS-oriented float32 data + affine."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32), np.array(img.affine)


def _parse_nifti_map(pairs: list[str]) -> dict[str, Path]:
    """Parse ``key=path`` strings into a mapping, validating the form."""
    mapping: dict[str, Path] = {}
    for item in pairs:
        if "=" not in item:
            msg = f"--map entries must be key=path, got {item!r}"
            raise ValueError(msg)
        key, _, raw = item.partition("=")
        key = key.strip()
        path = Path(raw.strip())
        if not key or not path:
            msg = f"--map entry has empty key or path: {item!r}"
            raise ValueError(msg)
        if not path.exists():
            msg = f"--map file not found: {path}"
            raise FileNotFoundError(msg)
        mapping[key] = path
    return mapping


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def _predict(
    model: torch.nn.Module,
    x: torch.Tensor,
    config: ExperimentConfig,
    body_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Run full-volume (or sliding-window fallback) inference; return an array.

    With ``body_mask`` the prediction is zero outside the body, as in the
    validation and the evaluation (``predict_volume``).
    """
    import warnings

    import torch

    from spectro_nn.core.networks.inference import (
        predict_volume,
    )

    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Using a non-tuple sequence for multidimensional indexing.*",
        )
        pred = predict_volume(
            model=model,
            model_input=x,
            roi_size=_patch_size(config),
            overlap=float(config.evaluation.inference_overlap),
            shifted_enabled=bool(config.evaluation.use_shifted_window_inference),
            full_volume=bool(config.evaluation.full_volume_inference),
            cpu_stage_base_prediction=False,
            body_mask=(
                torch.from_numpy(
                    np.ascontiguousarray(_to_3d(body_mask, "body_mask") > 0)
                )[None, None]
                if body_mask is not None
                else None
            ),
        )
    return pred.detach().cpu().numpy().astype(np.float32)


def _denorm_scale(config: ExperimentConfig, stats: dict[str, float]) -> float | None:
    """Target denormalization scale when global-percentile normalization was used.

    ``None`` only for ``method="none"``, where the prediction is already in
    physical units. Any other method than ``global_percentile`` is refused so a
    prediction is never emitted in a normalised space and labelled physical.
    """
    method = config.input_normalization.method
    if method == "none":
        return None
    if method != "global_percentile":
        msg = (
            f"input_normalization.method='{method}' is not supported by "
            "'spectro infer' / 'spectro salience': only 'global_percentile' "
            "(the configs/hydra/base.yaml default) and 'none' can be "
            "denormalized back to physical units."
        )
        raise ValueError(msg)
    scale = stats.get("target")
    return float(scale) if scale is not None else None


def _renorm_to_input_counts(
    pred: np.ndarray,
    reference: np.ndarray,
    body: np.ndarray | None,
    config: ExperimentConfig,
) -> np.ndarray:
    """Rescale ``pred`` so its summed counts match the input ``reference``.

    No-op unless ``evaluation.renormalize_to_input_counts`` is set. Delegates the
    factor + bounds + feather + masking logic to :mod:`spectro_nn.core.renorm`
    so inference and the evaluator apply an identical multiplier map.
    """
    ev = config.evaluation
    if not ev.renormalize_to_input_counts:
        return pred
    from spectro_nn.core.renorm import count_rescale_multiplier

    pred = np.asarray(pred, dtype=np.float32)
    multiplier = count_rescale_multiplier(
        pred,
        reference,
        body,
        scope=ev.renorm_count_scope,
        apply_in_scope=ev.renorm_apply_in_scope,
        feather_voxels=ev.renorm_feather_voxels,
        zero_outside=ev.renorm_zero_outside,
        factor_bounds=ev.renorm_factor_bounds,
        body_mask_key=config.data.body_mask_key,
    )
    return pred * multiplier


def _infer_npz(
    npz_path: Path,
    model: torch.nn.Module,
    config: ExperimentConfig,
    stats: dict[str, float],
    out_dir: Path,
) -> Path:
    """Predict on one NPZ; copy its arrays through and append the inference key."""
    with np.load(npz_path) as data:
        payload = {name: data[name] for name in data.files}

    # Support interchangeable 'recon_act_conc' and 'recon_noisy_act_conc'
    if "recon_noisy_act_conc" not in payload and "recon_act_conc" in payload:
        payload["recon_noisy_act_conc"] = payload["recon_act_conc"]
    elif "recon_act_conc" not in payload and "recon_noisy_act_conc" in payload:
        payload["recon_act_conc"] = payload["recon_noisy_act_conc"]

    x = _stack_inputs(
        payload,
        list(config.data.model_input_keys),
        stats,
        config,
        body_mask=payload.get(config.data.body_mask_key),
    )
    pred_np = _predict(model, x, config, payload.get(config.data.body_mask_key))

    scale = _denorm_scale(config, stats)
    if scale is not None:
        pred_np = pred_np * scale
        payload["inference_denormalized"] = np.array(True)
        payload["inference_target_scale"] = np.array(scale, dtype=np.float32)
    else:
        payload["inference_denormalized"] = np.array(False)

    pred_sq = np.squeeze(pred_np)
    primary_key = next(iter(config.data.model_input_keys))
    if primary_key in payload:
        body = payload.get(config.data.body_mask_key)
        pred_sq = _renorm_to_input_counts(pred_sq, payload[primary_key], body, config)
    payload["inference"] = pred_sq
    payload[PREPROCESSING_VERSION_KEY] = np.array(
        INFERENCE_PREPROCESSING_VERSION, dtype=np.int32
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{npz_path.stem}_pred.npz"
    np.savez_compressed(out_file, **payload)
    logger.info("wrote %s", out_file)
    return out_file


def _infer_nifti(
    nifti_map: dict[str, Path],
    model: torch.nn.Module,
    config: ExperimentConfig,
    stats: dict[str, float],
    output: Path,
) -> Path:
    """Predict from NIfTI inputs mapped onto model channels; write a NIfTI."""
    import nibabel as nib

    keys = list(config.data.model_input_keys)
    missing = [k for k in keys if k not in nifti_map]
    if missing:
        msg = (
            f"--map is missing channels {missing}; model_input_keys={keys}. "
            "Provide one --map key=path per channel."
        )
        raise ValueError(msg)

    arrays: dict[str, np.ndarray] = {}
    ref_affine: np.ndarray | None = None
    for key in keys:
        data, affine = _load_nifti(nifti_map[key])
        arrays[key] = data
        if ref_affine is None:
            ref_affine = affine

    # A body mask is only available when the caller mapped one explicitly; when
    # zero_outside_body is set and it is absent, _stack_inputs refuses rather
    # than serving the model an unmasked volume it never trained on.
    body_key = config.data.body_mask_key
    body_mask = _load_nifti(nifti_map[body_key])[0] if body_key in nifti_map else None

    x = _stack_inputs(
        arrays,
        keys,
        stats,
        config,
        body_mask=body_mask,
    )
    pred_np = _predict(model, x, config, body_mask)
    scale = _denorm_scale(config, stats)
    if scale is not None:
        pred_np = pred_np * scale

    # No body mask in NIfTI mode -> count renorm falls back to whole-volume.
    pred_sq = _renorm_to_input_counts(
        np.squeeze(pred_np), arrays[keys[0]], None, config
    )

    out_file = output if output.suffix in (".gz", ".nii") else output / "pred.nii.gz"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(pred_sq, affine=ref_affine), str(out_file))
    logger.info("wrote %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def _apply_inference_overrides(
    config: ExperimentConfig, overrides: dict[str, object]
) -> None:
    """Apply the CLI's inference knobs onto the loaded config.

    ``None`` means "not supplied" — the value persisted with the run wins.
    """
    for name, value in overrides.items():
        if value is not None:
            setattr(config.evaluation, name, value)


def _resolve_npz_inputs(npz_input: Path) -> list[Path]:
    """Every ``.npz`` the input names: a directory tree, or one file."""
    if npz_input.is_dir():
        files = sorted(p for p in npz_input.rglob("*.npz") if p.is_file())
        if not files:
            msg = f"No .npz files found below {npz_input}"
            raise FileNotFoundError(msg)
        return files
    if npz_input.is_file():
        return [npz_input]
    msg = f"Input not found: {npz_input}"
    raise FileNotFoundError(msg)


def run_inference(
    *,
    run_dir: Path | None = None,
    config_path: Path | None = None,
    checkpoint: Path | None = None,
    npz_input: Path | None = None,
    nifti_map: list[str] | None = None,
    output: Path = Path("inference_out"),
    device: str = "auto",
    overlap: float | None = None,
    shifted_window: bool | None = None,
    rescale_to_input: bool | None = None,
    rescale_scope: str | None = None,
    rescale_in_scope: bool | None = None,
    rescale_feather: float | None = None,
    rescale_zero_outside: bool | None = None,
) -> list[Path]:
    """Run prediction only and return the list of written output paths.

    Exactly one input form must be given: ``npz_input`` (a folder or a single
    ``.npz``) or ``nifti_map`` (``key=path`` strings mapped onto channels).
    """
    if (npz_input is None) == (not nifti_map):
        msg = "Provide exactly one of --input (npz) or --map (NIfTI channels)."
        raise ValueError(msg)

    config = load_config(run_dir, config_path)
    logger.info(
        "Loaded config head:\n%s\n...",
        "\n".join(config.model_dump_json(indent=2).splitlines()[:15]),
    )
    stats = _load_stats(run_dir)
    _require_stats_for_method(config, stats, run_dir)
    _apply_inference_overrides(
        config,
        {
            "inference_overlap": overlap,
            "use_shifted_window_inference": shifted_window,
            "renormalize_to_input_counts": rescale_to_input,
            "renorm_count_scope": rescale_scope,
            "renorm_apply_in_scope": rescale_in_scope,
            "renorm_feather_voxels": rescale_feather,
            "renorm_zero_outside": rescale_zero_outside,
        },
    )

    dev = _resolve_device(device)
    model = _build_model(config, run_dir, checkpoint, dev)

    if nifti_map:
        return [_infer_nifti(_parse_nifti_map(nifti_map), model, config, stats, output)]

    assert npz_input is not None
    files = _resolve_npz_inputs(npz_input)

    total = len(files)
    results: list[Path] = []
    for idx, f in enumerate(files, 1):
        logger.info("%d/%d predicting %s …", idx, total, f.name)
        out_path = _infer_npz(f, model, config, stats, output)
        results.append(out_path)
    logger.info("Done — %d prediction(s) written to %s", total, output)
    return results
