"""Unit tests for the alternating-noise augmentation policy."""

import pytest
import torch

from spectro_nn.core.data.augmentation import (
    apply_alternating_noise,
    apply_alternating_noise_batch,
)


def _vol(shape: tuple[int, ...] = (1, 8, 8, 8)) -> torch.Tensor:
    """Return a deterministic volume of the given shape."""
    torch.manual_seed(99)
    return torch.rand(*shape).clamp(min=0.01)  # stay positive for Poisson branch


class TestApplyAlternatingNoise:
    def test_shape_preserved(self) -> None:
        """Output shape must match input shape."""
        x = _vol()
        out = apply_alternating_noise(x)
        assert out.shape == x.shape

    def test_values_change(self) -> None:
        """Noise must alter at least some voxel values."""
        x = _vol()
        # Run enough times that at least one changes
        changed = any(
            not torch.allclose(apply_alternating_noise(x), x) for _ in range(20)
        )
        assert changed

    def test_gaussian_branch_additive(self) -> None:
        """With p_gaussian=1.0 output must differ from input additively."""
        x = _vol()
        # Force Gaussian by setting p_gaussian very high and fixed seed
        torch.manual_seed(0)
        out = apply_alternating_noise(x, p_gaussian=1.0, gaussian_std=0.1)
        # Not identical to input
        assert not torch.allclose(out, x)

    def test_poisson_branch_nonnegative(self) -> None:
        """Poisson output values must be >= 0."""
        x = _vol()
        out = apply_alternating_noise(x, p_gaussian=0.0, poisson_scale=100.0)
        assert (out >= 0).all()

    def test_zero_std_gaussian_returns_original(self) -> None:
        """Gaussian with std=0 must return a tensor identical to input."""
        x = _vol()
        out = apply_alternating_noise(x, p_gaussian=1.0, gaussian_std=0.0)
        assert torch.allclose(out, x)


class TestApplyAlternatingNoiseBatch:
    def test_shape_preserved(self) -> None:
        """Batch output shape must match input shape."""
        batch = _vol((4, 1, 8, 8, 8))
        out = apply_alternating_noise_batch(batch)
        assert out.shape == batch.shape

    def test_values_change_in_batch(self) -> None:
        """At least one sample in the batch must be modified."""
        batch = _vol((4, 1, 8, 8, 8))
        out = apply_alternating_noise_batch(batch, p_gaussian=1.0, gaussian_std=0.1)
        assert not torch.allclose(out, batch)

    def test_all_gaussian_adds_noise_to_all_samples(self) -> None:
        """With p_gaussian=1 every sample must differ from its original."""
        batch = _vol((3, 1, 8, 8, 8))
        out = apply_alternating_noise_batch(batch, p_gaussian=1.0, gaussian_std=0.2)
        for i in range(batch.shape[0]):
            assert not torch.allclose(out[i], batch[i])

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_valid_for_all_probability_values(self, p: float) -> None:
        """apply_alternating_noise_batch must not raise for any p_gaussian."""
        batch = _vol((2, 1, 8, 8, 8))
        out = apply_alternating_noise_batch(batch, p_gaussian=p)
        assert out.shape == batch.shape
