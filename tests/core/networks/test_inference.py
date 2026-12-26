import torch
from pytest_mock import MockerFixture

from spectro_nn.core.networks.inference import (
    FALLBACK_INFERENCE_OVERLAP,
    FIXED_SIZE_SW_BATCH_SIZE,
    mask_to_body,
    predict_volume,
    predict_with_shifted_window,
)


class _IdentityModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FixedSizeModel(torch.nn.Module):
    """Stand-in for SwinIR3D/SwinFIR3D: rejects every other input size."""

    def __init__(self, resolution: tuple[int, int, int]) -> None:
        super().__init__()
        self.input_resolution = resolution
        self.seen: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen.append(tuple(x.shape[2:]))
        if tuple(x.shape[2:]) != self.input_resolution:
            msg = f"expected {self.input_resolution}, got {tuple(x.shape[2:])}"
            raise ValueError(msg)
        return x + 1.0


def test_predict_with_shifted_window_without_shift_returns_base(
    mocker: MockerFixture,
) -> None:
    # Arrange
    model = _IdentityModel()
    model_input = torch.zeros(1, 1, 4, 4, 4)
    base_prediction = torch.ones_like(model_input)
    base_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
        return_value=base_prediction,
    )

    # Act
    prediction = predict_with_shifted_window(
        model=model,
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        enabled=False,
    )

    # Assert
    assert torch.equal(prediction, base_prediction)
    base_mock.assert_called_once()


def test_predict_with_shifted_window_cpu_staging_preserves_average(
    mocker: MockerFixture,
) -> None:
    # Arrange — shifted pass is now inlined, so mock SWI to return different
    # values on the base (first) and shifted (second) calls.
    model = _IdentityModel()
    model_input = torch.zeros(1, 1, 4, 4, 4)
    base_prediction = torch.ones(1, 1, 4, 4, 4)

    # The shifted SWI call receives a *padded* input.  shift = half the
    # sliding-window step: step = int(roi*(1-overlap)) = int(4*0.75) = 3,
    # shift = 3//2 = 1, so the padded volume is 4 + 2*1 = 6 per axis.
    # Return a padded-size tensor so the crop back to 4×4×4 works.
    padded_size = (1, 1, 6, 6, 6)  # 4 + 2*shift(1)
    shifted_prediction = torch.full(padded_size, 3.0)

    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
        side_effect=[base_prediction, shifted_prediction],
    )

    # Act
    prediction = predict_with_shifted_window(
        model=model,
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        enabled=True,
        cpu_stage_base_prediction=True,
    )

    # Assert
    assert prediction.device.type == "cpu"
    assert torch.equal(prediction, torch.full_like(model_input, 2.0))
    assert swi_mock.call_count == 2


def test_shifted_pass_offsets_grid_by_half_step_not_half_roi(
    mocker: MockerFixture,
) -> None:
    """Regression: at overlap=0.5, shift must be a *half* window step.

    ``roi // 2`` equals a full sliding-window step when overlap=0.5
    (step = roi*(1-0.5) = roi/2), which lands the shifted grid back on the
    base grid and fails to cancel stitching seams.  The shift/padding must
    therefore be half the step (roi/4), not half the roi.
    """
    # Arrange
    model = _IdentityModel()
    roi = 8
    overlap = 0.5
    model_input = torch.zeros(1, 1, roi, roi, roi)
    base_prediction = torch.ones(1, 1, roi, roi, roi)
    # step = int(8 * 0.5) = 4 → shift = 4 // 2 = 2 → padded = 8 + 2*2 = 12.
    expected_shift = 2
    padded_edge = roi + 2 * expected_shift
    shifted_prediction = torch.full((1, 1, padded_edge, padded_edge, padded_edge), 3.0)

    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
        side_effect=[base_prediction, shifted_prediction],
    )

    # Act
    predict_with_shifted_window(
        model=model,
        model_input=model_input,
        roi_size=(roi, roi, roi),
        overlap=overlap,
        enabled=True,
    )

    # Assert — the padded input fed to the shifted SWI call has the
    # half-step padding, not the old roi//2 (which would give edge 16).
    padded_input = swi_mock.call_args_list[1].kwargs["inputs"]
    assert tuple(padded_input.shape[2:]) == (padded_edge, padded_edge, padded_edge)


def test_predict_volume_full_volume_skips_sliding_window(
    mocker: MockerFixture,
) -> None:
    # Arrange — full-volume path must run a single forward pass, never SWI.
    model = _IdentityModel()
    model_input = torch.full((1, 1, 4, 4, 4), 5.0)
    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
    )

    # Act
    prediction = predict_volume(
        model=model,
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        shifted_enabled=True,
        full_volume=True,
    )

    # Assert — identity forward, clamped at zero, no sliding window.
    assert torch.equal(prediction, model_input)
    swi_mock.assert_not_called()


def test_predict_volume_falls_back_to_sliding_window_on_oom(
    mocker: MockerFixture,
) -> None:
    # Arrange — full-volume forward raises OOM; must retry via SWI with the
    # raised fallback overlap and the shifted pass disabled.
    model = _IdentityModel()
    model_input = torch.zeros(1, 1, 4, 4, 4)
    forward_mock = mocker.patch.object(
        _IdentityModel,
        "forward",
        side_effect=torch.cuda.OutOfMemoryError("out of memory"),
    )
    swi_result = torch.ones(1, 1, 4, 4, 4)
    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
        return_value=swi_result,
    )

    # Act
    prediction = predict_volume(
        model=model,
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        shifted_enabled=True,
        full_volume=True,
    )

    # Assert
    assert forward_mock.called
    swi_mock.assert_called_once()
    assert swi_mock.call_args.kwargs["overlap"] == FALLBACK_INFERENCE_OVERLAP
    assert torch.equal(prediction, swi_result)


def test_predict_volume_tiles_a_fixed_size_model_instead_of_one_full_pass() -> None:
    # Arrange — a volume larger than the only size the model accepts.
    model = _FixedSizeModel((4, 4, 4))
    model_input = torch.zeros(1, 1, 10, 9, 7)

    # Act
    prediction = predict_volume(
        model=model,
        model_input=model_input,
        roi_size=(8, 8, 8),  # the training ROI is ignored: the model decides
        overlap=0.25,
        shifted_enabled=True,
        full_volume=True,
    )

    # Assert — whole volume covered, every window at the model's own size.
    assert prediction.shape == model_input.shape
    assert torch.allclose(prediction, torch.ones_like(model_input))
    assert model.seen
    assert set(model.seen) == {(4, 4, 4)}


def test_fixed_size_tiling_batches_windows_and_skips_the_shifted_pass(
    mocker: MockerFixture,
) -> None:
    # Arrange
    model = _FixedSizeModel((4, 4, 4))
    model_input = torch.zeros(1, 1, 12, 12, 12)
    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
        return_value=torch.ones_like(model_input),
    )

    # Act
    predict_volume(
        model=model,
        model_input=model_input,
        roi_size=(8, 8, 8),
        overlap=0.25,
        shifted_enabled=True,
        full_volume=True,
    )

    # Assert — one base pass at the model's size, configured overlap.
    swi_mock.assert_called_once()
    kwargs = swi_mock.call_args.kwargs
    assert kwargs["roi_size"] == (4, 4, 4)
    assert kwargs["overlap"] == 0.25
    assert kwargs["sw_batch_size"] == FIXED_SIZE_SW_BATCH_SIZE


def test_fixed_size_model_at_its_own_size_still_runs_one_full_pass(
    mocker: MockerFixture,
) -> None:
    # Arrange — input already matches: no tiling needed.
    model = _FixedSizeModel((4, 4, 4))
    model_input = torch.zeros(1, 1, 4, 4, 4)
    swi_mock = mocker.patch(
        "spectro_nn.core.networks.inference.sliding_window_inference",
    )

    # Act
    prediction = predict_volume(
        model=model,
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        shifted_enabled=True,
        full_volume=True,
    )

    # Assert
    swi_mock.assert_not_called()
    assert torch.equal(prediction, torch.ones_like(model_input))


def test_predict_volume_zeroes_everything_outside_the_body() -> None:
    # Arrange
    model_input = torch.full((1, 1, 4, 4, 4), 2.0)
    body = torch.zeros(1, 4, 4, 4)
    body[:, 1:3, 1:3, 1:3] = 1

    # Act
    prediction = predict_volume(
        model=_IdentityModel(),
        model_input=model_input,
        roi_size=(4, 4, 4),
        overlap=0.25,
        shifted_enabled=False,
        full_volume=True,
        body_mask=body,
    )

    # Assert
    assert torch.equal(prediction[0, 0] > 0, body[0] > 0)
    assert float(prediction.sum()) == 2.0 * float(body.sum())


def test_mask_to_body_without_a_mask_is_the_identity() -> None:
    prediction = torch.rand(1, 1, 3, 3, 3)

    assert mask_to_body(prediction, None) is prediction
