"""Inference helpers for memory-safe 3D volumetric prediction."""

from __future__ import annotations

import logging

import torch
from monai.inferers.utils import sliding_window_inference
from torch.nn import functional

logger = logging.getLogger(__name__)

# Sliding-window overlap used when full-volume inference OOMs and we fall back.
# Higher than the configured default so seam voxels get more window-centre
# weight; the fallback also disables the shifted second pass (single gaussian
# pass is cleaner than the half-step comb it would otherwise produce).
FALLBACK_INFERENCE_OVERLAP = 0.75

# Windows per forward pass when a fixed-size network (SwinIR/SwinFIR) has to
# tile a volume it cannot take whole. At 64^3 a 215x204x204 validation volume
# needs ~80 windows at overlap 0.25; one window per pass would make every
# validation of a 108-case split thousands of tiny forward calls.
FIXED_SIZE_SW_BATCH_SIZE = 8


def _is_out_of_memory_error(exc: BaseException) -> bool:
    """True for CUDA OOM, however the active torch build surfaces it."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _require_tensor_prediction(
    prediction: torch.Tensor | tuple[torch.Tensor, ...] | dict[object, torch.Tensor],
) -> torch.Tensor:
    """Narrow MONAI inference outputs to a single tensor prediction."""
    if isinstance(prediction, torch.Tensor):
        return prediction

    msg = "Expected sliding_window_inference to return torch.Tensor prediction"
    raise TypeError(msg)


def _fixed_input_resolution(model: torch.nn.Module) -> tuple[int, int, int] | None:
    """Spatial shape a network is built for, or ``None`` if it takes any size.

    SwinIR3D and SwinFIR3D size their window/attention grid from ``img_size``
    at construction and reject any other input. DDP (``module``) and
    ``torch.compile`` (``_orig_mod``) wrappers are looked through.
    """
    inner = getattr(model, "module", model)
    inner = getattr(inner, "_orig_mod", inner)
    resolution = getattr(inner, "input_resolution", None)
    if resolution is None:
        return None
    return (int(resolution[0]), int(resolution[1]), int(resolution[2]))


def predict_with_shifted_window(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    roi_size: tuple[int, int, int],
    overlap: float,
    enabled: bool,
    cpu_stage_base_prediction: bool = False,
    sw_batch_size: int = 1,
) -> torch.Tensor:
    """Predict with sliding-window inference and optional shifted second pass.

    ``model_input`` may reside on **any** device (including CPU).  This
    function creates short-lived GPU copies internally and frees each one
    before allocating the next, so peak GPU memory never exceeds the model
    weights plus *one* full-volume copy plus MONAI's internal sliding-window
    buffers.

    When ``cpu_stage_base_prediction`` is enabled and shifted inference is
    active, the base pass output is moved to CPU before the shifted pass
    starts, further reducing peak GPU memory at the cost of an additional
    host-device transfer.
    """
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = model_input.device

    # ── Base pass ──────────────────────────────────────────────────────
    # Move input to model device, run SWI, then immediately free the GPU
    # copy so only the output survives.
    model_input_gpu = model_input.to(device)
    base_prediction = sliding_window_inference(
        inputs=model_input_gpu,
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        predictor=model,
        overlap=overlap,
        mode="gaussian",
    )
    del model_input_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_tensor = _require_tensor_prediction(base_prediction)

    if not enabled:
        return base_tensor.clamp_min(0.0)

    # ── Prepare for shifted pass ───────────────────────────────────────
    base_for_average = base_tensor
    if cpu_stage_base_prediction:
        base_for_average = base_tensor.to("cpu", non_blocking=True)
        del base_tensor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Shifted pass ───────────────────────────────────────────────────
    # Pad on CPU (cheap), then transfer padded tensor to GPU.  The
    # original ``model_input`` is never placed on GPU during this pass,
    # so only the padded tensor + SWI output coexist on the device.
    #
    # To cancel the base pass's stitching seams we must offset the second
    # pass's window grid by *half the sliding-window step*, not half the
    # ROI.  MONAI's step is ``roi * (1 - overlap)`` and the seam pattern is
    # periodic with that step; shifting by half the ROI equals a *full*
    # step when ``overlap == 0.5`` (roi//2 == roi*(1-0.5)), which lands the
    # shifted grid back on the base grid and reinforces the seams instead
    # of cancelling them.  Half the step displaces the seams maximally.
    _, _, depth, height, width = model_input.shape
    step_d = max(int(roi_size[0] * (1.0 - overlap)), 1)
    step_h = max(int(roi_size[1] * (1.0 - overlap)), 1)
    step_w = max(int(roi_size[2] * (1.0 - overlap)), 1)
    shift_d = max(step_d // 2, 1)
    shift_h = max(step_h // 2, 1)
    shift_w = max(step_w // 2, 1)

    model_input_cpu = model_input.cpu() if model_input.is_cuda else model_input
    padded = functional.pad(
        model_input_cpu,
        (shift_w, shift_w, shift_h, shift_h, shift_d, shift_d),
        mode="constant",
        value=0.0,
    ).to(device)
    del model_input_cpu

    shifted_prediction = sliding_window_inference(
        inputs=padded,
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        predictor=model,
        overlap=overlap,
        mode="gaussian",
    )
    del padded
    if device.type == "cuda":
        torch.cuda.empty_cache()

    shifted_tensor = _require_tensor_prediction(shifted_prediction)
    cropped = shifted_tensor[
        :,
        :,
        shift_d : shift_d + depth,
        shift_h : shift_h + height,
        shift_w : shift_w + width,
    ]

    if cpu_stage_base_prediction:
        shifted_for_average = cropped.to("cpu", non_blocking=True)
        del cropped, shifted_tensor, shifted_prediction
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return (0.5 * (base_for_average + shifted_for_average)).clamp_min(0.0)

    return (0.5 * (base_for_average + cropped)).clamp_min(0.0)


def _predict_full_volume(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Single forward pass over the whole volume — no sliding window, no seams."""
    with torch.no_grad():
        prediction = model(model_input.to(device))
    return _require_tensor_prediction(prediction).clamp_min(0.0)


def mask_to_body(
    prediction: torch.Tensor, body_mask: torch.Tensor | None
) -> torch.Tensor:
    """Zero every voxel of ``prediction`` outside ``body_mask`` (> 0 = body).

    The source maps hold no activity outside the body, so anything a network
    puts there is false by construction; zeroing it makes every sum over the
    volume a sum over the body. ``body_mask`` may lack the channel axis of
    ``prediction`` (``(B, D, H, W)`` against ``(B, C, D, H, W)``); ``None``
    returns ``prediction`` unchanged.
    """
    if body_mask is None:
        return prediction
    mask = body_mask.to(prediction.device) > 0
    if mask.ndim == prediction.ndim - 1:
        mask = mask.unsqueeze(1)
    return prediction * mask.expand_as(prediction).to(prediction.dtype)


def predict_volume(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    roi_size: tuple[int, int, int],
    overlap: float,
    shifted_enabled: bool,
    full_volume: bool,
    cpu_stage_base_prediction: bool = False,
    body_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Predict one volume, preferring a seam-free full-volume forward pass.

    The prediction is non-negative and, when ``body_mask`` is given, zero
    outside the body (:func:`mask_to_body`) — on every path below, so the
    validation, the evaluation and ``spectro infer`` score and export the
    same image.

    When ``full_volume`` is set the whole volume is run in a single forward
    pass (no patch boundaries → no stitching stripes).  If that exhausts GPU
    memory the call transparently falls back to sliding-window inference with a
    higher overlap (:data:`FALLBACK_INFERENCE_OVERLAP`) and the shifted second
    pass disabled.  When ``full_volume`` is unset the configured sliding-window
    path is used directly.

    A network that only accepts one input size (SwinIR/SwinFIR) cannot run the
    whole volume at all, so ``full_volume`` tiles it at that size instead:
    the given overlap, no shifted pass — the same prediction in validation
    and in the final evaluation, which is what makes the two comparable.
    """
    prediction = _predict_unmasked(
        model,
        model_input,
        roi_size,
        overlap,
        shifted_enabled,
        full_volume,
        cpu_stage_base_prediction,
    )
    return mask_to_body(prediction, body_mask)


def _predict_unmasked(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    roi_size: tuple[int, int, int],
    overlap: float,
    shifted_enabled: bool,
    full_volume: bool,
    cpu_stage_base_prediction: bool,
) -> torch.Tensor:
    """:func:`predict_volume` without the body mask."""
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = model_input.device

    fixed_resolution = _fixed_input_resolution(model)
    if (
        full_volume
        and fixed_resolution is not None
        and tuple(model_input.shape[2:]) != fixed_resolution
    ):
        logger.debug(
            "Model accepts only %s inputs; tiling volume %s with overlap %.2f.",
            fixed_resolution,
            tuple(model_input.shape[2:]),
            overlap,
        )
        return predict_with_shifted_window(
            model=model,
            model_input=model_input,
            roi_size=fixed_resolution,
            overlap=overlap,
            enabled=False,
            sw_batch_size=FIXED_SIZE_SW_BATCH_SIZE,
        )

    if full_volume:
        try:
            return _predict_full_volume(model, model_input, device)
        except Exception as exc:
            if not _is_out_of_memory_error(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            fallback_overlap = max(overlap, FALLBACK_INFERENCE_OVERLAP)
            logger.warning(
                "Full-volume inference ran out of memory (input shape %s); "
                "falling back to sliding-window inference "
                "(overlap=%.2f, shifted pass disabled).",
                tuple(model_input.shape),
                fallback_overlap,
            )
            return predict_with_shifted_window(
                model=model,
                model_input=model_input,
                roi_size=roi_size,
                overlap=fallback_overlap,
                enabled=False,
                cpu_stage_base_prediction=cpu_stage_base_prediction,
            )

    return predict_with_shifted_window(
        model=model,
        model_input=model_input,
        roi_size=roi_size,
        overlap=overlap,
        enabled=shifted_enabled,
        cpu_stage_base_prediction=cpu_stage_base_prediction,
    )
