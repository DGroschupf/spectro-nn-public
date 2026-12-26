"""Peak-sensitive RC metrics: voxelwise RC and hot-core RC.

These exist to catch the failure the mean-based RC is blind to — a prediction
whose peak is clipped (e.g. unit-range clamp / saturating output) keeps region
mean RC ~1 while the hot cores are destroyed.
"""

import math

import torch

from spectro_nn.core.metrics.metrics import (
    compute_hotcore_rc,
    compute_recovery_coefficient,
    compute_voxelwise_rc,
)


def _clipped_peak_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Target with a hot core (peak 15); prediction clipped at 1.0.

    99 bulk voxels at 1.0 (matched) + 1 hot voxel: target 15, pred clipped 1.0.
    Mirrors the observed data (normalized pred capped at ~1, target up to ~15).
    """
    mask = torch.ones(100, dtype=torch.bool)
    target = torch.ones(100, dtype=torch.float32)
    target[0] = 15.0
    pred = torch.ones(100, dtype=torch.float32)  # clipped: never exceeds 1.0
    return pred, target, mask


def test_mean_rc_is_blind_to_clipped_peak() -> None:
    pred, target, mask = _clipped_peak_case()
    # mean(pred)=1.0 ; mean(target)=(99*1+15)/100=1.14 -> RC ~0.877, still "okay".
    rc = compute_recovery_coefficient(pred, target, mask).item()
    assert rc > 0.85


def test_hotcore_rc_exposes_clipped_peak() -> None:
    pred, target, mask = _clipped_peak_case()
    # Hot core = top 1% = the single 15.0 voxel; pred there is 1.0 -> RC 1/15.
    rc_hot = compute_hotcore_rc(pred, target, mask, hot_quantile=0.99).item()
    assert rc_hot < 0.1
    assert math.isclose(rc_hot, 1.0 / 15.0, rel_tol=1e-3)


def test_voxelwise_rc_penalises_clipped_peak() -> None:
    pred, target, mask = _clipped_peak_case()
    # 99 voxels ratio 1.0 + 1 voxel ratio 1/15 -> mean ~0.994, below perfect,
    # and strictly less than the mean-based RC's blindness would suggest.
    rc_vox = compute_voxelwise_rc(pred, target, mask, floor_fraction=0.0).item()
    assert rc_vox < 1.0
    expected = (99 * 1.0 + 1.0 / 15.0) / 100.0
    assert math.isclose(rc_vox, expected, rel_tol=1e-3)


def test_perfect_prediction_all_ones() -> None:
    target = torch.tensor([1.0, 5.0, 15.0, 2.0], dtype=torch.float32)
    pred = target.clone()
    mask = torch.ones_like(target, dtype=torch.bool)
    assert math.isclose(
        compute_hotcore_rc(pred, target, mask).item(), 1.0, rel_tol=1e-4
    )
    assert math.isclose(
        compute_voxelwise_rc(pred, target, mask).item(), 1.0, rel_tol=1e-4
    )


def test_voxelwise_rc_floor_excludes_near_zero() -> None:
    # Near-zero target voxels (noise ratio) must not dominate.
    target = torch.tensor([0.001, 0.001, 10.0, 10.0], dtype=torch.float32)
    pred = torch.tensor([5.0, 5.0, 10.0, 10.0], dtype=torch.float32)
    mask = torch.ones_like(target, dtype=torch.bool)
    # floor_fraction 0.05 * max(10) = 0.5 -> the two 0.001 voxels are dropped,
    # leaving the two perfectly-matched hot voxels -> RC 1.0.
    rc = compute_voxelwise_rc(pred, target, mask, floor_fraction=0.05).item()
    assert math.isclose(rc, 1.0, rel_tol=1e-4)


def test_empty_mask_returns_nan() -> None:
    target = torch.ones(4, dtype=torch.float32)
    pred = torch.ones(4, dtype=torch.float32)
    empty = torch.zeros(4, dtype=torch.bool)
    assert math.isnan(compute_hotcore_rc(pred, target, empty).item())
    assert math.isnan(compute_voxelwise_rc(pred, target, empty).item())


def test_zero_target_returns_nan() -> None:
    target = torch.zeros(4, dtype=torch.float32)
    pred = torch.ones(4, dtype=torch.float32)
    mask = torch.ones(4, dtype=torch.bool)
    assert math.isnan(compute_hotcore_rc(pred, target, mask).item())
    assert math.isnan(compute_voxelwise_rc(pred, target, mask).item())
