"""Exact-value tests for the Gaussian filters in ``core.filters``.

This module is the shared implementation behind *two* reported numbers -- the
``gaussblurred_gradient`` PVC loss term and the metric of the same name -- so
without it both are only checked against each other. The expected values here
are derived from the Gaussian definition, not from a reference implementation.
"""

import math

import pytest
import torch

from spectro_nn.core.filters import (
    PERI_LESION_RING_STEPS,
    cross_dilate3d,
    gaussblurred_gradient_l1,
    gaussian_blur3d,
    gaussian_kernel1d,
    peri_lesion_neighbourhoods,
    peri_lesion_ring,
    separable_max_pool3d,
)

_CPU = torch.device("cpu")


class TestGaussianKernel1d:
    """Normalised 1D Gaussian of length ``2 * radius + 1``."""

    def test_exact_weights_for_sigma_one_radius_one(self) -> None:
        # Arrange: weights are exp(-0.5 * x^2 / sigma^2) at x = -1, 0, 1,
        # divided by their sum.
        tail = math.exp(-0.5)
        total = 1.0 + 2.0 * tail
        expected = [tail / total, 1.0 / total, tail / total]

        # Act
        kernel = gaussian_kernel1d(1.0, 1, _CPU, torch.float32)

        # Assert
        assert kernel.tolist() == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("radius", [1, 2, 5])
    @pytest.mark.parametrize("sigma", [0.5, 1.0, 3.0])
    def test_is_normalised_and_symmetric(self, sigma: float, radius: int) -> None:
        # Act
        kernel = gaussian_kernel1d(sigma, radius, _CPU, torch.float32)

        # Assert
        assert kernel.numel() == 2 * radius + 1
        assert kernel.sum().item() == pytest.approx(1.0, abs=1e-6)
        assert torch.allclose(kernel, kernel.flip(0), atol=1e-6)
        assert kernel.argmax().item() == radius

    def test_wider_sigma_spreads_the_weight_outwards(self) -> None:
        # Act
        narrow = gaussian_kernel1d(0.5, 3, _CPU, torch.float32)
        wide = gaussian_kernel1d(3.0, 3, _CPU, torch.float32)

        # Assert
        assert narrow[3].item() > wide[3].item()


class TestGaussianBlur3d:
    """Separable 3D blur with replicate padding."""

    def test_constant_volume_is_unchanged(self) -> None:
        """Normalised weights plus replicate padding leave no dark border."""
        # Arrange
        volume = torch.full((1, 1, 6, 6, 6), 2.5)

        # Act
        blurred = gaussian_blur3d(volume, sigma=1.5)

        # Assert
        assert torch.allclose(blurred, volume, atol=1e-5)

    def test_non_positive_sigma_disables_the_blur(self) -> None:
        # Arrange
        torch.manual_seed(0)
        volume = torch.rand(1, 1, 4, 4, 4)

        # Act / Assert
        assert torch.equal(gaussian_blur3d(volume, sigma=0.0), volume)
        assert torch.equal(gaussian_blur3d(volume, sigma=-1.0), volume)

    def test_blurred_delta_is_the_separable_outer_product(self) -> None:
        """The three depthwise passes must compose into one 3D Gaussian."""
        # Arrange: a unit impulse far enough from the border that the replicate
        # padding never enters the kernel's support.
        volume = torch.zeros(1, 1, 9, 9, 9)
        volume[0, 0, 4, 4, 4] = 1.0
        radius = 2  # round(truncate=2.0 * sigma=1.0)
        kernel = gaussian_kernel1d(1.0, radius, _CPU, torch.float32)
        expected = torch.einsum("i,j,k->ijk", kernel, kernel, kernel)

        # Act
        blurred = gaussian_blur3d(volume, sigma=1.0, truncate=2.0)

        # Assert
        window = blurred[0, 0, 2:7, 2:7, 2:7]
        assert torch.allclose(window, expected, atol=1e-6)

    def test_interior_impulse_conserves_total_mass(self) -> None:
        # Arrange
        volume = torch.zeros(1, 1, 9, 9, 9)
        volume[0, 0, 4, 4, 4] = 1.0

        # Act
        blurred = gaussian_blur3d(volume, sigma=1.0)

        # Assert
        assert blurred.sum().item() == pytest.approx(1.0, abs=1e-5)

    def test_preserves_shape_and_lowers_the_peak(self) -> None:
        # Arrange
        volume = torch.zeros(1, 2, 8, 8, 8)
        volume[:, :, 4, 4, 4] = 1.0

        # Act
        blurred = gaussian_blur3d(volume, sigma=1.0)

        # Assert
        assert blurred.shape == volume.shape
        assert blurred.max().item() < 1.0


class TestGaussianBlur3dZeroPadding:
    """``padding="zeros"``: the volume ends at its border, nothing lies beyond."""

    @pytest.mark.parametrize("sigma", [2.0, 4.0])
    def test_a_point_source_spreads_to_a_psf_of_width_sigma(self, sigma: float) -> None:
        # Arrange: a unit point source in the centre of a 41^3 volume.
        volume = torch.zeros(1, 1, 41, 41, 41)
        volume[0, 0, 20, 20, 20] = 1.0
        coords = torch.arange(41, dtype=torch.float32) - 20

        # Act
        psf = gaussian_blur3d(volume, sigma=sigma, truncate=3.0, padding="zeros")[0, 0]

        # Assert: unit mass, centred, with variance sigma^2 along every axis
        # (3 % lower: the kernel ends at 3 sigma).
        assert psf.sum().item() == pytest.approx(1.0, abs=1e-5)
        for axis in range(3):
            profile = psf.sum(dim=tuple(a for a in range(3) if a != axis))
            assert (coords * profile).sum().item() == pytest.approx(0.0, abs=1e-5)
            variance = (coords**2 * profile).sum().item()
            assert variance == pytest.approx(sigma**2, rel=0.04)

    def test_agrees_with_replicate_padding_away_from_the_border(self) -> None:
        # Arrange
        torch.manual_seed(0)
        volume = torch.rand(1, 1, 24, 24, 24)

        # Act
        zeros = gaussian_blur3d(volume, sigma=1.0, truncate=3.0, padding="zeros")
        replicate = gaussian_blur3d(volume, sigma=1.0, truncate=3.0)

        # Assert: the kernel radius is 3, so the two differ only within 3
        # voxels of the border.
        inner = (slice(None), slice(None), *(slice(3, -3),) * 3)
        assert torch.allclose(zeros[inner], replicate[inner], atol=1e-6)

    def test_a_source_at_the_border_loses_mass_and_never_gains_any(self) -> None:
        # Arrange: a unit point source in a corner.
        volume = torch.zeros(1, 1, 12, 12, 12)
        volume[0, 0, 0, 0, 0] = 1.0

        # Act
        zeros = gaussian_blur3d(volume, sigma=2.0, truncate=3.0, padding="zeros")
        replicate = gaussian_blur3d(volume, sigma=2.0, truncate=3.0)

        # Assert: what spreads beyond the corner is gone; replicating the
        # corner voxel outward would instead add mass that was never there.
        assert 0.0 < zeros.sum().item() < 1.0
        assert replicate.sum().item() > 1.0

    def test_the_blur_never_increases_the_l1_mass_of_a_signed_field(self) -> None:
        # Arrange: a signed field touching every border.
        torch.manual_seed(1)
        field = torch.randn(1, 1, 16, 16, 16)

        # Act
        blurred = gaussian_blur3d(field, sigma=2.0, truncate=3.0, padding="zeros")

        # Assert: Young's inequality, ||G * d||_1 <= ||G||_1 ||d||_1 = ||d||_1.
        assert blurred.abs().sum().item() <= field.abs().sum().item()

    def test_truncate_sets_the_kernel_radius(self) -> None:
        """A wider truncation spreads the impulse further from its centre."""
        # Arrange: radius = round(truncate * sigma), so truncate 1 -> 1 voxel and
        # truncate 3 -> 3 voxels of support either side.
        volume = torch.zeros(1, 1, 11, 11, 11)
        volume[0, 0, 5, 5, 5] = 1.0

        # Act
        tight = gaussian_blur3d(volume, sigma=1.0, truncate=1.0)
        loose = gaussian_blur3d(volume, sigma=1.0, truncate=3.0)

        # Assert: three voxels out along x is outside the tight support.
        assert tight[0, 0, 5, 5, 8].item() == pytest.approx(0.0, abs=1e-9)
        assert loose[0, 0, 5, 5, 8].item() > 0.0


class TestGaussblurredGradientL1:
    """Mean L1 distance between the volumes' gradients after smoothing."""

    def test_unblurred_case_is_the_mean_of_three_axis_gradients(self) -> None:
        # Arrange: the target steps 0 -> 1 along x only, the prediction is flat.
        target = torch.zeros(1, 1, 2, 2, 2)
        target[..., 1] = 1.0
        prediction = torch.zeros(1, 1, 2, 2, 2)

        # Act
        result = gaussblurred_gradient_l1(prediction, target, sigma=0.0)

        # Assert: (0 + 0 + 1) / 3.
        assert result.item() == pytest.approx(1.0 / 3.0, abs=1e-6)

    def test_identical_volumes_are_zero(self) -> None:
        torch.manual_seed(0)
        volume = torch.rand(1, 1, 8, 8, 8)

        assert gaussblurred_gradient_l1(volume, volume).item() == pytest.approx(
            0.0, abs=1e-7
        )

    def test_blurring_suppresses_a_noise_only_mismatch(self) -> None:
        """The point of the term: match structure, not the noise texture."""
        # Arrange: the same structure in both volumes, one carrying fine noise.
        torch.manual_seed(0)
        target = torch.zeros(1, 1, 12, 12, 12)
        target[:, :, 4:8, 4:8, 4:8] = 1.0
        prediction = target + 0.05 * torch.randn_like(target)

        # Act
        raw = gaussblurred_gradient_l1(prediction, target, sigma=0.0)
        blurred = gaussblurred_gradient_l1(prediction, target, sigma=1.5)

        # Assert
        assert blurred.item() < 0.5 * raw.item()


class TestSeparableMaxPool3d:
    """Three 1D passes must equal the dense cubic max-pool they replace."""

    @pytest.mark.parametrize("radius", [1, 2, 3, 8])
    def test_matches_the_dense_cubic_max_pool(self, radius: int) -> None:
        """The whole point of the rewrite: same window, ~100x fewer taps."""
        # Arrange: a sparse binary mask, the shape the Dice window dilates.
        torch.manual_seed(0)
        volume = (torch.rand(1, 1, 21, 19, 17) > 0.97).float()

        # Act
        separable = separable_max_pool3d(volume, radius)
        dense = torch.nn.functional.max_pool3d(
            volume, kernel_size=2 * radius + 1, stride=1, padding=radius
        )

        # Assert
        assert torch.equal(separable, dense)

    def test_matches_the_dense_pool_on_continuous_values(self) -> None:
        # Arrange: a max over a box is separable for any values, not just 0/1.
        torch.manual_seed(1)
        volume = torch.rand(2, 1, 9, 9, 9)

        # Act
        separable = separable_max_pool3d(volume, radius=2)
        dense = torch.nn.functional.max_pool3d(
            volume, kernel_size=5, stride=1, padding=2
        )

        # Assert
        assert torch.equal(separable, dense)

    def test_non_positive_radius_returns_the_input_unchanged(self) -> None:
        volume = torch.rand(1, 1, 4, 4, 4)

        assert separable_max_pool3d(volume, 0) is volume


class TestCrossDilate3d:
    """6-connected dilation: the voxels of the dosimetry's marrow ring."""

    @pytest.mark.parametrize("steps", [1, 2, 3])
    def test_matches_the_dosimetry_dilation(self, steps: int) -> None:
        import numpy as np

        from spectro_nn.core.dosimetry.rois import _dilate_mask

        # Arrange: a sparse random mask, seeds near the edges included.
        generator = np.random.default_rng(steps)
        mask = generator.random((9, 11, 10)) > 0.97

        # Act
        grown = cross_dilate3d(torch.from_numpy(mask).float()[None, None], steps)

        # Assert
        assert np.array_equal(grown[0, 0].numpy() > 0, _dilate_mask(mask, steps))

    def test_reaches_city_block_distance_not_the_cube_corner(self) -> None:
        # Arrange: one seed in the centre of a 7^3 grid.
        mask = torch.zeros(1, 1, 7, 7, 7)
        mask[0, 0, 3, 3, 3] = 1.0

        # Act
        grown = cross_dilate3d(mask, 2)[0, 0]

        # Assert: |dz| + |dy| + |dx| <= 2 is inside, the (1, 1, 1) corner not.
        assert grown[3, 3, 5] == 1.0
        assert grown[3, 4, 4] == 1.0
        assert grown[4, 4, 4] == 0.0
        assert int(grown.sum().item()) == 25

    def test_ring_width_is_the_dosimetry_margin(self) -> None:
        from spectro_nn.core.dosimetry.rois import LESION_MARGIN_ITERS

        assert PERI_LESION_RING_STEPS == LESION_MARGIN_ITERS


class TestPeriLesionRing:
    """Body tissue just outside the lesions; lesions and kidneys left out."""

    def test_selects_tissue_outside_lesions_only(self) -> None:
        # Arrange: a 1 x 1 x 9 line, lesion (label 3) at 4, kidney (label 1)
        # at 2, voxel 6 outside the body.
        lesion_map = torch.tensor([0, 0, 1, 0, 3, 0, 0, 0, 0.0]).reshape(1, 1, 1, 1, 9)
        body = torch.tensor([1, 1, 1, 1, 1, 1, 0, 1, 1.0]).reshape(1, 1, 1, 1, 9)

        # Act
        ring = peri_lesion_ring(lesion_map, body, steps=3)

        # Assert: within 3 steps of voxel 4 are 1..7; minus the lesion (4), the
        # kidney (2) and the voxel outside the body (6).
        assert ring[0, 0, 0, 0].nonzero().flatten().tolist() == [1, 3, 5, 7]

    def test_is_empty_without_lesions(self) -> None:
        lesion_map = torch.tensor([0, 1, 2, 0.0]).reshape(1, 1, 1, 1, 4)
        body = torch.ones(1, 1, 1, 1, 4)

        assert not peri_lesion_ring(lesion_map, body).any()


class TestPeriLesionNeighbourhoods:
    """Nearest-lesion labels over the lesions and their rings."""

    @staticmethod
    def _line(values: list[float]) -> torch.Tensor:
        return torch.tensor(values).reshape(1, 1, 1, 1, -1)

    def test_lesion_plus_ring_equals_the_ring_helper_plus_the_lesions(self) -> None:
        # Arrange: two lesions, a kidney, a voxel outside the body.
        lesion_map = self._line([0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0.0])
        body = torch.ones(1, 1, 1, 1, 16)
        body[..., 6] = 0.0

        # Act
        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=3)

        # Assert: every ring voxel and every lesion voxel carries a label,
        # nothing else does.
        expected = peri_lesion_ring(lesion_map, body, 3) | (lesion_map >= 3)
        assert torch.equal(labels > 0, expected)

    def test_a_voxel_takes_the_label_of_the_nearer_lesion(self) -> None:
        # Arrange: lesions 3 at voxel 2 and 4 at voxel 9. Voxel 5 is 3 from the
        # first and 4 from the second, voxel 6 is 4 from the first (out of
        # reach) and 3 from the second.
        lesion_map = self._line([0, 0, 3, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0.0])
        body = torch.ones(1, 1, 1, 1, 13)

        # Act
        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=3)

        # Assert
        assert labels[0, 0, 0, 0].tolist() == [
            3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4,
        ]  # fmt: skip

    def test_a_farther_higher_label_does_not_overwrite_a_nearer_lower_one(
        self,
    ) -> None:
        # Arrange: lesion 3 at voxel 0, lesion 4 at voxel 7, reach of 4 steps.
        # Voxel 3 is 3 from the first and 4 from the second: both reach it, the
        # nearer one (the lower label) keeps it.
        lesion_map = self._line([3, 0, 0, 0, 0, 0, 0, 4.0])
        body = torch.ones(1, 1, 1, 1, 8)

        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=4)

        assert labels[0, 0, 0, 0].tolist() == [3, 3, 3, 3, 4, 4, 4, 4]

    def test_a_tie_goes_to_the_higher_label(self) -> None:
        # Arrange: voxel 4 is 4 steps from both lesions.
        lesion_map = self._line([3, 0, 0, 0, 0, 0, 0, 0, 4.0])
        body = torch.ones(1, 1, 1, 1, 9)

        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=4)

        assert labels[0, 0, 0, 0, 4].item() == 4.0

    def test_kidneys_and_voxels_outside_the_body_stay_unlabelled(self) -> None:
        # The kidney (voxel 1) and the voxel outside the body (3) carry no
        # label, but the dilation reaches across them as in peri_lesion_ring:
        # voxel 4 is two steps from the lesion at 2.
        lesion_map = self._line([0, 1, 3, 0, 0.0])
        body = self._line([1, 1, 1, 0, 1.0])

        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=2)

        assert labels[0, 0, 0, 0].tolist() == [3.0, 0.0, 3.0, 0.0, 3.0]

    def test_zero_steps_leave_only_the_lesions(self) -> None:
        lesion_map = self._line([0, 3, 0, 4, 0.0])
        body = torch.ones(1, 1, 1, 1, 5)

        labels = peri_lesion_neighbourhoods(lesion_map, body, steps=0)

        assert labels[0, 0, 0, 0].tolist() == [0.0, 3.0, 0.0, 4.0, 0.0]

    def test_no_lesion_labels_nothing(self) -> None:
        lesion_map = self._line([0, 1, 2, 0.0])

        labels = peri_lesion_neighbourhoods(lesion_map, torch.ones(1, 1, 1, 1, 4))

        assert not labels.any()
