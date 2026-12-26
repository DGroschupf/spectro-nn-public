"""The analytic forward model behaves like the physics it stands in for.

Everything downstream of this module — the pretraining corpus, and therefore
any statement about whether a network groks the partial-volume inversion —
inherits whatever this operator actually does. So the properties asserted here
are the ones a reader would otherwise have to take on trust: that the blur is
specified in millimetres and not in voxels, that it conserves activity, that it
produces a partial-volume effect of the right sign and ordering, that the
noise-free path is bit-exact and the noisy one is reproducible, and that the
recovery knob only ever moves things back toward the truth.

Expected values are derived from the definitions (Gaussian moments, the FWHM
conversion), never read back from a previous run of the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from spectro_nn.core.pvc_forward import (
    DEFAULT_VOXEL_MM,
    FWHM_PER_SIGMA,
    ForwardSpec,
    forward_project,
    gaussian_sigma_voxels,
    recovery_coefficient,
    richardson_lucy_pvc,
)

_ISO: tuple[float, float, float] = DEFAULT_VOXEL_MM


def _sphere(
    shape: tuple[int, int, int],
    radius_mm: float,
    voxel_mm: tuple[float, float, float] = _ISO,
    amplitude: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A hot sphere on a cold background, centred in the volume.

    Returns ``(activity, mask)`` — activity in kBq/ml, mask the sphere's own
    voxels, which is the ROI a recovery coefficient is measured over.
    """
    axes = [
        (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) * v
        for n, v in zip(shape, voxel_mm, strict=True)
    ]
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    mask = (zz**2 + yy**2 + xx**2) <= radius_mm**2
    return np.where(mask, amplitude, 0.0), mask


class TestGaussianSigmaVoxels:
    """FWHM in mm -> sigma in voxels, per axis."""

    def test_uses_the_sibling_repos_conversion(self) -> None:
        """sigma = FWHM / 2.3548 (docs/methods.md:633), on a 1 mm grid."""
        # Act
        sigma = gaussian_sigma_voxels(10.0, (1.0, 1.0, 1.0))

        # Assert
        assert sigma == pytest.approx((10.0 / 2.3548,) * 3, rel=1e-4)
        assert abs(FWHM_PER_SIGMA - 2.3548) < 1e-4

    def test_each_axis_uses_its_own_voxel_size(self) -> None:
        """The same physical width is a different voxel count per axis."""
        # Act: 10 mm FWHM on a 2 / 4 / 5 mm grid.
        sigma_z, sigma_y, sigma_x = gaussian_sigma_voxels(10.0, (2.0, 4.0, 5.0))

        # Assert
        expected_mm = 10.0 / FWHM_PER_SIGMA
        assert sigma_z == pytest.approx(expected_mm / 2.0)
        assert sigma_y == pytest.approx(expected_mm / 4.0)
        assert sigma_x == pytest.approx(expected_mm / 5.0)

    def test_zero_fwhm_is_zero_sigma(self) -> None:
        assert gaussian_sigma_voxels(0.0, _ISO) == (0.0, 0.0, 0.0)

    @pytest.mark.parametrize(
        ("fwhm_mm", "voxel_mm"),
        [
            (-1.0, (4.0, 4.0, 4.0)),
            (math.nan, (4.0, 4.0, 4.0)),
            (10.0, (4.0, 0.0, 4.0)),
            (10.0, (4.0, -4.0, 4.0)),
        ],
    )
    def test_rejects_unphysical_arguments(
        self, fwhm_mm: float, voxel_mm: tuple[float, float, float]
    ) -> None:
        with pytest.raises(ValueError, match=r"fwhm_mm|voxel_mm"):
            gaussian_sigma_voxels(fwhm_mm, voxel_mm)


class TestBoundaryConvention:
    """Replicate ('nearest') padding: no dark border, activity conserved inside."""

    def test_uniform_volume_is_unchanged_everywhere_including_the_border(self) -> None:
        """A constant region must have RC 1 by construction, edges included."""
        # Arrange
        activity = np.full((12, 12, 12), 37.0)

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec())

        # Assert: exact to float32, at every voxel — a zero-padded blur would
        # lose ~50% at the corner.
        assert recon == pytest.approx(activity, rel=1e-5)

    def test_total_activity_is_conserved_for_an_interior_object(self) -> None:
        """The kernel is normalised, so the blur moves counts but does not make
        or destroy them — as long as nothing spills out of the field of view."""
        # Arrange: a sphere far from every face.
        activity, _ = _sphere((32, 32, 32), radius_mm=16.0)

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec())

        # Assert
        assert float(recon.sum()) == pytest.approx(float(activity.sum()), rel=1e-4)

    def test_activity_is_not_conserved_when_the_object_touches_the_edge(self) -> None:
        """The documented price of replicate padding, pinned so it stays known."""
        # Arrange: hot everywhere in the last slab, cold elsewhere.
        activity = np.zeros((16, 16, 16))
        activity[-3:] = 100.0

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec())

        # Assert: replicate padding re-injects the edge value, so counts grow.
        assert float(recon.sum()) > float(activity.sum())


class TestAnisotropicVoxels:
    """The blur is physical: the same mm on every axis, whatever the grid."""

    def test_blur_is_isotropic_in_mm_and_anisotropic_in_voxels(self) -> None:
        # Arrange: one hot voxel at the centre of a deliberately anisotropic
        # grid — 2 mm along z, 8 mm along x, a factor of four apart.
        voxel_mm = (2.0, 4.0, 8.0)
        activity = np.zeros((41, 21, 11))
        activity[20, 10, 5] = 1000.0

        # Act
        recon = forward_project(activity, voxel_mm, ForwardSpec(fwhm_mm=10.0))

        # Assert: the second moment of the response, per axis. In voxels it
        # scales as 1/voxel_size; in mm it is the same sigma on all three.
        sigma_mm = 10.0 / FWHM_PER_SIGMA
        for axis, size_mm in enumerate(voxel_mm):
            profile = recon.sum(axis=tuple(a for a in range(3) if a != axis))
            offset = np.arange(profile.size) - profile.argmax()
            variance = float((profile * offset**2).sum() / profile.sum())
            assert math.sqrt(variance) == pytest.approx(sigma_mm / size_mm, rel=0.05), (
                f"axis {axis} blurred by the wrong number of voxels"
            )
            assert math.sqrt(variance) * size_mm == pytest.approx(sigma_mm, rel=0.05)


class TestPartialVolumeEffect:
    """The effect the project exists to undo, with the right sign and ordering."""

    def test_a_hot_sphere_loses_peak_and_gains_extent(self) -> None:
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=12.0)

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec())

        # Assert: amplitude down inside the sphere, signal appearing outside it.
        assert float(recon.max()) < float(activity.max())
        assert float(recon[~mask].max()) > 0.0
        assert recovery_coefficient(recon, activity, mask) < 1.0

    def test_recovery_coefficient_falls_further_for_a_smaller_sphere(self) -> None:
        """Spill-out scales with surface-to-volume: the smaller lesion loses more."""
        # Arrange
        shape = (40, 40, 40)
        big_activity, big_mask = _sphere(shape, radius_mm=20.0)
        small_activity, small_mask = _sphere(shape, radius_mm=6.0)

        # Act
        big = forward_project(big_activity, _ISO, ForwardSpec())
        small = forward_project(small_activity, _ISO, ForwardSpec())

        # Assert
        rc_big = recovery_coefficient(big, big_activity, big_mask)
        rc_small = recovery_coefficient(small, small_activity, small_mask)
        assert rc_small < rc_big < 1.0

    def test_a_wider_psf_costs_more_recovery(self) -> None:
        """8-12 mm is the quoted system range; 12 must hurt more than 8."""
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=10.0)

        # Act
        sharp = forward_project(activity, _ISO, ForwardSpec(fwhm_mm=8.0))
        blunt = forward_project(activity, _ISO, ForwardSpec(fwhm_mm=12.0))

        # Assert
        assert recovery_coefficient(blunt, activity, mask) < recovery_coefficient(
            sharp, activity, mask
        )


class TestDistanceDependentResolution:
    """``fwhm_mm_far`` ramps the PSF along the depth axis (index 1)."""

    def test_equal_near_and_far_reproduces_the_shift_invariant_path(self) -> None:
        """The blend is a partition of unity, so an unramped ramp changes nothing."""
        # Arrange
        activity, _ = _sphere((24, 24, 24), radius_mm=10.0)

        # Act
        flat = forward_project(activity, _ISO, ForwardSpec(fwhm_mm=10.0))
        ramped = forward_project(
            activity, _ISO, ForwardSpec(fwhm_mm=10.0, fwhm_mm_far=10.0)
        )

        # Assert
        assert np.array_equal(flat, ramped)

    def test_deeper_sources_are_blurred_more(self) -> None:
        # Arrange: two identical point sources, one at each end of the depth
        # axis (y, index 1), far enough from the faces to avoid the boundary.
        activity = np.zeros((24, 24, 24))
        activity[12, 4, 12] = 1000.0  # near the detector
        activity[12, 19, 12] = 1000.0  # far from it

        # Act
        recon = forward_project(
            activity, _ISO, ForwardSpec(fwhm_mm=8.0, fwhm_mm_far=20.0)
        )

        # Assert: the far source is spread wider, so its peak is lower.
        assert float(recon[12, 19, 12]) < float(recon[12, 4, 12])

    def test_the_blend_still_leaves_a_uniform_volume_uniform(self) -> None:
        # Arrange
        activity = np.full((16, 16, 16), 12.0)

        # Act
        recon = forward_project(
            activity, _ISO, ForwardSpec(fwhm_mm=8.0, fwhm_mm_far=16.0)
        )

        # Assert
        assert recon == pytest.approx(activity, rel=1e-5)


class TestNoise:
    """``counts_per_ml=None`` is the exactly invertible case, and must stay it."""

    def test_none_is_bit_identical_to_the_noise_free_path(self) -> None:
        """Not 'close to': a probe for exact inversion cannot tolerate a stray
        sample being drawn when noise is switched off."""
        # Arrange
        activity, _ = _sphere((20, 20, 20), radius_mm=8.0)

        # Act
        without = forward_project(activity, _ISO, ForwardSpec(counts_per_ml=None))
        # A seed set while noise is off must also change nothing.
        seeded = forward_project(
            activity, _ISO, ForwardSpec(counts_per_ml=None, seed=7)
        )

        # Assert
        assert np.array_equal(without, seeded)

    def test_the_same_seed_reproduces_the_same_noise(self) -> None:
        # Arrange
        activity, _ = _sphere((20, 20, 20), radius_mm=8.0)
        spec = ForwardSpec(counts_per_ml=50.0, seed=1234)

        # Act
        first = forward_project(activity, _ISO, spec)
        second = forward_project(activity, _ISO, spec)

        # Assert
        assert np.array_equal(first, second)

    def test_different_seeds_give_different_noise(self) -> None:
        # Arrange
        activity, _ = _sphere((20, 20, 20), radius_mm=8.0)

        # Act
        first = forward_project(activity, _ISO, ForwardSpec(counts_per_ml=50.0, seed=1))
        second = forward_project(
            activity, _ISO, ForwardSpec(counts_per_ml=50.0, seed=2)
        )

        # Assert
        assert not np.array_equal(first, second)

    def test_noise_does_not_use_or_disturb_the_global_numpy_state(self) -> None:
        """A corpus generator that seeded numpy globally would make every
        caller's next random draw depend on how many volumes were simulated."""
        # Arrange
        activity, _ = _sphere((16, 16, 16), radius_mm=6.0)
        # The legacy global generator on purpose: it is the state a careless
        # implementation would reach for and disturb.
        np.random.seed(0)
        before = np.random.rand()
        np.random.seed(0)

        # Act
        forward_project(activity, _ISO, ForwardSpec(counts_per_ml=20.0, seed=99))

        # Assert
        assert np.random.rand() == before

    def test_noise_is_unbiased_and_shrinks_with_counts(self) -> None:
        """Poisson is mean-preserving; more counts per kBq/ml means less scatter."""
        # Arrange
        activity = np.full((24, 24, 24), 100.0)

        # Act
        noisy = forward_project(activity, _ISO, ForwardSpec(counts_per_ml=10.0, seed=0))
        cleaner = forward_project(
            activity, _ISO, ForwardSpec(counts_per_ml=1000.0, seed=0)
        )

        # Assert
        assert float(noisy.mean()) == pytest.approx(100.0, rel=0.01)
        assert float(noisy.std()) > float(cleaner.std())

    def test_rejects_a_non_positive_count_rate(self) -> None:
        with pytest.raises(ValueError, match="counts_per_ml"):
            forward_project(np.zeros((4, 4, 4)), _ISO, ForwardSpec(counts_per_ml=0.0))


class TestResolutionRecovery:
    """The one knob that moves the analytic input toward the real one."""

    def test_zero_iterations_is_an_exact_no_op(self) -> None:
        # Arrange
        activity, _ = _sphere((24, 24, 24), radius_mm=8.0)

        # Act
        raw = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=0))
        default = forward_project(activity, _ISO, ForwardSpec())

        # Assert
        assert np.array_equal(raw, default)

    def test_iterations_move_the_recovery_coefficient_back_toward_one(self) -> None:
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=10.0)

        # Act
        raw = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=0))
        recovered = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=8))

        # Assert
        rc_raw = recovery_coefficient(raw, activity, mask)
        rc_recovered = recovery_coefficient(recovered, activity, mask)
        assert rc_raw < rc_recovered <= 1.0

    def test_more_iterations_recover_more(self) -> None:
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=10.0)

        # Act
        few = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=2))
        many = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=12))

        # Assert
        assert recovery_coefficient(few, activity, mask) < recovery_coefficient(
            many, activity, mask
        )

    def test_recovery_stays_non_negative_and_finite(self) -> None:
        """The multiplicative update divides by a blurred estimate; a cold
        background must not produce a nan or a negative concentration."""
        # Arrange: mostly zeros, which is where the division is dangerous.
        activity = np.zeros((20, 20, 20))
        activity[10, 10, 10] = 500.0

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=10))

        # Assert
        assert np.all(np.isfinite(recon))
        assert float(recon.min()) >= 0.0

    def test_an_all_zero_volume_survives_recovery(self) -> None:
        # Act
        recon = forward_project(
            np.zeros((8, 8, 8)), _ISO, ForwardSpec(recovery_iterations=5)
        )

        # Assert
        assert np.array_equal(recon, np.zeros((8, 8, 8), dtype=np.float32))

    def test_rejects_negative_iterations(self) -> None:
        with pytest.raises(ValueError, match="recovery_iterations"):
            forward_project(
                np.zeros((4, 4, 4)), _ISO, ForwardSpec(recovery_iterations=-1)
            )


class TestRichardsonLucyPVC:
    """The recovery stage, run as a baseline correction of a given image."""

    def test_zero_iterations_is_the_image_itself(self) -> None:
        # Arrange
        image = np.random.default_rng(0).random((8, 8, 8)).astype(np.float32)

        # Act
        ((count, estimate),) = richardson_lucy_pvc(image, _ISO, 10.0, [0])

        # Assert
        assert count == 0
        assert estimate is image

    def test_is_the_forward_models_recovery_stage(self) -> None:
        """k steps on the blurred image = forward_project with k recovery
        steps, up to the float32 the image is stored in."""
        # Arrange
        activity, _ = _sphere((24, 24, 24), radius_mm=10.0)
        blurred = forward_project(activity, _ISO, ForwardSpec())

        # Act
        ((_, estimate),) = richardson_lucy_pvc(blurred, _ISO, 10.0, [6])

        # Assert
        expected = forward_project(activity, _ISO, ForwardSpec(recovery_iterations=6))
        np.testing.assert_allclose(estimate, expected, rtol=1e-4, atol=1e-3)

    def test_recovery_rises_toward_one_with_the_count(self) -> None:
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=10.0)
        blurred = forward_project(activity, _ISO, ForwardSpec())

        # Act
        rcs = [
            recovery_coefficient(estimate, activity, mask)
            for _, estimate in richardson_lucy_pvc(blurred, _ISO, 10.0, [0, 2, 8, 20])
        ]

        # Assert
        assert rcs == sorted(rcs)
        assert rcs[0] < rcs[-1] <= 1.0

    def test_counts_come_back_sorted_and_distinct(self) -> None:
        # Act
        counts = [
            k
            for k, _ in richardson_lucy_pvc(np.ones((6, 6, 6)), _ISO, 8.0, [3, 0, 3, 1])
        ]

        # Assert
        assert counts == [0, 1, 3]

    def test_keeps_float32(self) -> None:
        # Arrange
        image = np.ones((6, 6, 6), dtype=np.float32)

        # Act
        ((_, estimate),) = richardson_lucy_pvc(image, _ISO, 8.0, [2])

        # Assert
        assert estimate.dtype == np.float32

    @pytest.mark.parametrize(
        ("shape", "fwhm_mm", "iterations", "match"),
        [
            ((4, 4, 4), 8.0, [], "iterations"),
            ((4, 4, 4), 8.0, [-1, 2], "iterations"),
            ((4, 4, 4), 0.0, [1], "fwhm_mm"),
            ((4, 4), 8.0, [1], "3-D"),
        ],
    )
    def test_rejects_bad_arguments_at_the_call(
        self,
        shape: tuple[int, ...],
        fwhm_mm: float,
        iterations: list[int],
        match: str,
    ) -> None:
        """Before any iteration: a bad sweep fails when it is set up."""
        with pytest.raises(ValueError, match=match):
            richardson_lucy_pvc(np.ones(shape), _ISO, fwhm_mm, iterations)


class TestPostFilter:
    """The penalty term's stand-in smooths, and it smooths last."""

    def test_post_filtering_costs_further_recovery(self) -> None:
        # Arrange
        activity, mask = _sphere((32, 32, 32), radius_mm=8.0)

        # Act
        plain = forward_project(activity, _ISO, ForwardSpec())
        filtered = forward_project(activity, _ISO, ForwardSpec(post_filter_fwhm_mm=6.0))

        # Assert
        assert recovery_coefficient(filtered, activity, mask) < recovery_coefficient(
            plain, activity, mask
        )

    def test_zero_width_post_filter_is_an_exact_no_op(self) -> None:
        # Arrange
        activity, _ = _sphere((20, 20, 20), radius_mm=8.0)

        # Act
        off = forward_project(activity, _ISO, ForwardSpec(post_filter_fwhm_mm=0.0))
        default = forward_project(activity, _ISO, ForwardSpec())

        # Assert
        assert np.array_equal(off, default)


class TestDeterminismAndContract:
    """Same input and spec, same bytes — and the output type the corpus expects."""

    @pytest.mark.parametrize(
        "spec",
        [
            ForwardSpec(),
            ForwardSpec(fwhm_mm=12.0, fwhm_mm_far=18.0),
            ForwardSpec(counts_per_ml=25.0, seed=3),
            ForwardSpec(recovery_iterations=4, post_filter_fwhm_mm=5.0),
            ForwardSpec(
                fwhm_mm=8.0,
                fwhm_mm_far=14.0,
                counts_per_ml=25.0,
                post_filter_fwhm_mm=4.0,
                recovery_iterations=3,
                seed=11,
            ),
        ],
    )
    def test_repeated_calls_are_bit_identical(self, spec: ForwardSpec) -> None:
        # Arrange
        activity, _ = _sphere((20, 20, 20), radius_mm=8.0)

        # Act / Assert
        assert np.array_equal(
            forward_project(activity, _ISO, spec),
            forward_project(activity, _ISO, spec),
        )

    def test_output_is_float32_same_shape_and_non_negative(self) -> None:
        # Arrange
        activity, _ = _sphere((10, 14, 12), radius_mm=8.0)

        # Act
        recon = forward_project(activity, (4.0, 4.0, 4.0), ForwardSpec())

        # Assert
        assert recon.dtype == np.float32
        assert recon.shape == activity.shape
        assert float(recon.min()) >= 0.0

    def test_integer_input_is_accepted(self) -> None:
        """The sibling stores activity as int16 kBq/ml; a corpus generator
        reading those volumes must not have to cast first."""
        # Arrange
        activity = np.zeros((12, 12, 12), dtype=np.int16)
        activity[6, 6, 6] = 400

        # Act
        recon = forward_project(activity, _ISO, ForwardSpec())

        # Assert
        assert recon.dtype == np.float32
        assert float(recon.sum()) == pytest.approx(400.0, rel=1e-3)

    @pytest.mark.parametrize(
        "activity",
        [np.zeros((4, 4)), np.zeros((2, 4, 4, 4))],
    )
    def test_rejects_non_3d_input(self, activity: np.ndarray) -> None:
        with pytest.raises(ValueError, match="3-D"):
            forward_project(activity, _ISO, ForwardSpec())

    def test_rejects_non_finite_input(self) -> None:
        # Arrange
        activity = np.zeros((4, 4, 4))
        activity[0, 0, 0] = np.nan

        # Act / Assert
        with pytest.raises(ValueError, match="finite"):
            forward_project(activity, _ISO, ForwardSpec())


class TestRecoveryCoefficient:
    """mean(recon[mask]) / mean(truth[mask]), and nan where there is no ratio."""

    def test_is_the_ratio_of_masked_means(self) -> None:
        # Arrange
        truth = np.full((4, 4, 4), 10.0)
        recon = np.full((4, 4, 4), 6.0)
        mask = np.zeros((4, 4, 4), dtype=bool)
        mask[1:3, 1:3, 1:3] = True

        # Act / Assert
        assert recovery_coefficient(recon, truth, mask) == pytest.approx(0.6)

    def test_ignores_everything_outside_the_mask(self) -> None:
        # Arrange
        truth = np.full((4, 4, 4), 10.0)
        recon = np.full((4, 4, 4), 6.0)
        recon[0] = 1e6
        mask = np.zeros((4, 4, 4), dtype=bool)
        mask[2] = True

        # Act / Assert
        assert recovery_coefficient(recon, truth, mask) == pytest.approx(0.6)

    def test_empty_mask_is_nan(self) -> None:
        """A silently empty ROI must not look like a measurement of 0 or 1."""
        # Arrange
        zeros = np.zeros((4, 4, 4))

        # Act / Assert
        assert math.isnan(recovery_coefficient(zeros, zeros, np.zeros((4, 4, 4), bool)))

    def test_zero_true_activity_is_nan(self) -> None:
        # Arrange
        mask = np.ones((4, 4, 4), dtype=bool)

        # Act / Assert
        assert math.isnan(
            recovery_coefficient(np.ones((4, 4, 4)), np.zeros((4, 4, 4)), mask)
        )

    def test_identical_volumes_give_one(self) -> None:
        # Arrange
        truth, mask = _sphere((12, 12, 12), radius_mm=8.0)

        # Act / Assert
        assert recovery_coefficient(truth, truth, mask) == pytest.approx(1.0)

    def test_rejects_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="share a shape"):
            recovery_coefficient(
                np.ones((4, 4, 4)), np.ones((4, 4, 5)), np.ones((4, 4, 4), bool)
            )
