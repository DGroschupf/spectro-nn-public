"""Analytic forward model, activity map to blurred (optionally noisy) reconstruction.

Replaces the SIMIND + OSEM chain (hours per case) with a Gaussian PSF of the
system FWHM, optionally distance-dependent, followed by optional Poisson-like
counting noise, post-filter and partial resolution recovery (``ForwardSpec``).
A pretraining corpus then takes seconds on a laptop. It reproduces the
partial-volume effect, not the residual of a resolution-recovered OSEM
reconstruction, so weights trained on it are a starting point for fine-tuning,
never a substitute. With ``counts_per_ml=None`` (the default) the operator is
noise-free and exactly invertible. Units: kBq/ml on a 4 mm grid. Rationale and
the provenance of every constant: docs/synthetic_pretraining.md, section 5.

The same blur, run backwards, is the classical baseline the networks are
compared with: :func:`richardson_lucy_pvc` deconvolves a real reconstruction
with the recovery stage's update.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

#: Voxel size of the co-registered target grid, mm (z, y, x). Sibling repo's
#: ``co_registration_default.yaml``, ``target_isotropic_spacing_mm: 4.0``.
DEFAULT_VOXEL_MM: tuple[float, float, float] = (4.0, 4.0, 4.0)

#: ``sigma = FWHM / 2.3548`` — the sibling's own conversion
#: (``docs/methods.md:633``); written out so it is visibly 2*sqrt(2*ln 2) and
#: not a magic constant that drifted.
FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

#: Kernel truncation, in sigmas. ``core.filters.gaussian_blur3d`` truncates at
#: 2.0 because there the blur only has to suppress high frequencies before a
#: gradient comparison, and a clipped tail costs nothing. Here the blur *is*
#: the physical model and its integral is the conserved activity, so the tail
#: is kept to scipy's default 4.0 (>99.99% of the Gaussian mass): truncating at
#: 2 sigma discards ~5% and would bias every recovery coefficient this module
#: is used to measure.
TRUNCATE_SIGMAS: float = 4.0

#: Number of fixed-sigma blurs blended to fake a depth-dependent PSF. Five
#: levels keep the sigma error below ~1/8 of the near-to-far FWHM span, which
#: for a 10 -> 14 mm ramp is half a millimetre — well inside the 8-12 mm
#: uncertainty on the system resolution itself.
_DEPTH_BLUR_LEVELS: int = 5

#: Depth axis for the distance-dependent blur: index 1 of (z, y, x), i.e. the
#: anterior-posterior direction. See :func:`_blur_depth_dependent`.
_DEPTH_AXIS: int = 1

_Blur = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class ForwardSpec:
    """Everything the forward operator needs, already resolved to numbers.

    Defaults describe the *exactly invertible* case: one shift-invariant
    Gaussian of 10 mm FWHM, no noise, no post-filter, no recovery. Every field
    below that is left at its default is one fewer way the analytic input can
    differ from the real one — and one fewer reason for a network that fails to
    grok here to have failed for a reason other than the question being asked.
    """

    fwhm_mm: float = 10.0
    # Distance-dependent resolution: the real collimator's FWHM grows with the
    # source-to-collimator distance. None = shift-invariant, the default, and
    # an approximation this module owns rather than hides.
    fwhm_mm_far: float | None = None
    # Counts-driven Poisson-like noise. None = NOISE-FREE, which is the exactly
    # invertible case the grokking probe needs.
    counts_per_ml: float | None = None
    # Post-reconstruction smoothing the real pipeline's penalty term (PQUAD,
    # beta 0.05) stands in for.
    post_filter_fwhm_mm: float = 0.0
    # Iterations of a Richardson-Lucy style partial resolution recovery applied
    # AFTER the blur, standing in for the reconstruction's own resolution
    # modelling. 0 = raw blur. This is the single knob that moves the analytic
    # input toward the real one, because the real input is already partially
    # recovered.
    recovery_iterations: int = 0
    seed: int | None = None


def gaussian_sigma_voxels(
    fwhm_mm: float,
    voxel_mm: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Convert a physical FWHM to a per-axis sigma in voxels.

    The blur is specified in millimetres because the scanner's resolution is;
    it becomes a different number of voxels on each axis as soon as the grid is
    anisotropic. Doing this conversion once, here, is what keeps a resampled
    volume from being blurred by the wrong physical width along z.

    Args:
        fwhm_mm:  Full width at half maximum in mm, ``>= 0``.
        voxel_mm: Voxel size (z, y, x) in mm, all ``> 0``.

    Returns:
        ``(sigma_z, sigma_y, sigma_x)`` in voxels.

    Raises:
        ValueError: On a negative FWHM or a non-positive voxel size.
    """
    if not math.isfinite(fwhm_mm) or fwhm_mm < 0.0:
        raise ValueError(f"fwhm_mm must be finite and >= 0, got {fwhm_mm!r}")
    if len(voxel_mm) != 3 or any(not (v > 0.0) for v in voxel_mm):
        raise ValueError(f"voxel_mm must be three positive sizes, got {voxel_mm!r}")
    sigma_mm = fwhm_mm / FWHM_PER_SIGMA
    return (sigma_mm / voxel_mm[0], sigma_mm / voxel_mm[1], sigma_mm / voxel_mm[2])


def _blur_fixed_fwhm(
    volume: np.ndarray,
    fwhm_mm: float,
    voxel_mm: tuple[float, float, float],
) -> np.ndarray:
    """Separable Gaussian blur of one fixed physical width.

    Three 1-D passes, one per axis, each with its own sigma in voxels — the
    same separable construction as ``core.filters.gaussian_blur3d`` and the
    same boundary convention (``mode="nearest"`` is scipy's name for torch's
    ``replicate`` padding). Keeping that convention matters for a reason beyond
    consistency: replicate padding is the only cheap choice under which a
    uniform volume comes back *exactly* uniform, so a constant region has a
    recovery coefficient of 1 by construction and any departure from 1 that
    this module reports is partial-volume effect rather than a dark border.
    The price is that activity is conserved only for objects that do not touch
    the edge of the field of view; zero padding would trade that the other way
    round, and an object at the FOV edge is already outside what the real
    acquisition measures.
    """
    sigmas = gaussian_sigma_voxels(fwhm_mm, voxel_mm)
    out = volume
    for axis, sigma in enumerate(sigmas):
        if sigma <= 0.0:
            continue
        out = gaussian_filter1d(
            out, sigma=sigma, axis=axis, mode="nearest", truncate=TRUNCATE_SIGMAS
        )
    return out


def _depth_blend_weights(depth: int, levels: int) -> np.ndarray:
    """Weight of each blur level per depth slice; shape ``(levels, depth)``.

    Triangular hats centred on the levels: each slice draws from the two levels
    bracketing its own depth, with weights that sum to 1 (so a constant volume
    stays constant under the blend, whatever the ramp does).
    """
    # Depth runs 0 (nearest the detector) -> 1 (furthest). A single slice
    # cannot define a ramp, so it sits at the near end.
    fraction = (
        np.linspace(0.0, 1.0, depth) if depth > 1 else np.zeros(1, dtype=np.float64)
    )
    position = (fraction * (levels - 1)).reshape(1, -1)
    centres = np.arange(levels, dtype=np.float64).reshape(-1, 1)
    return np.clip(1.0 - np.abs(position - centres), 0.0, None)


def _blur_depth_dependent(
    volume: np.ndarray,
    fwhm_near_mm: float,
    fwhm_far_mm: float,
    voxel_mm: tuple[float, float, float],
) -> np.ndarray:
    """Blur with an FWHM that ramps linearly along one axis.

    What this approximates: a parallel-hole collimator's resolution degrades
    roughly linearly with the source-to-collimator distance, so a deep source
    is imaged with a wider PSF than a shallow one.

    What is actually done: the volume is blurred :data:`_DEPTH_BLUR_LEVELS`
    times, with FWHMs evenly spaced from ``fwhm_near_mm`` to ``fwhm_far_mm``,
    and each slice along axis :data:`_DEPTH_AXIS` is a linear blend of the two
    levels bracketing its own depth. This is the standard blur-stack
    approximation, and it approximates twice over: blending two
    Gaussian-blurred volumes is not the same as convolving with the
    intermediate Gaussian (the blend is a mixture of two kernels, slightly
    heavier-tailed than the one it stands for), and the operator is no longer
    shift-invariant, so it is no longer exactly invertible.

    What it is NOT: the truth. In the real acquisition the detector *rotates*,
    so a voxel's distance to the collimator changes with the projection angle
    and the effective PSF is the angular average of many distance-dependent
    ones — roughly isotropic in the transaxial plane and centre-weighted, not a
    ramp along a fixed body axis. The ramp here stands in for a single fixed
    planar detector viewing the volume along +y (anterior-posterior). Use it to
    ask "does shift-variance hurt the network", not to predict a number.
    """
    fwhms = np.linspace(fwhm_near_mm, fwhm_far_mm, _DEPTH_BLUR_LEVELS)
    weights = _depth_blend_weights(volume.shape[_DEPTH_AXIS], _DEPTH_BLUR_LEVELS)
    # Broadcast a per-slice weight along the depth axis: shape (1, n_depth, 1).
    shape = [1, 1, 1]
    shape[_DEPTH_AXIS] = -1

    blended = np.zeros_like(volume)
    for fwhm_mm, weight in zip(fwhms, weights, strict=True):
        if not weight.any():
            continue
        blended += weight.reshape(shape) * _blur_fixed_fwhm(volume, fwhm_mm, voxel_mm)
    return blended


def _make_blur(
    voxel_mm: tuple[float, float, float],
    spec: ForwardSpec,
) -> _Blur:
    """The system blur as one callable, so recovery can reuse the same operator."""
    far = spec.fwhm_mm_far
    if far is None or far == spec.fwhm_mm:
        # Equal near/far is the shift-invariant path exactly, not a blend of
        # five identical levels: same answer, a fifth of the work.
        return lambda volume: _blur_fixed_fwhm(volume, spec.fwhm_mm, voxel_mm)
    return lambda volume: _blur_depth_dependent(volume, spec.fwhm_mm, far, voxel_mm)


def _apply_poisson_noise(
    volume: np.ndarray,
    counts_per_ml: float,
    seed: int | None,
) -> np.ndarray:
    """Poisson counting noise at ``counts_per_ml`` counts per kBq/ml.

    The volume is scaled to counts, sampled, and scaled back, so the noise is
    signal-dependent the way photon counting is: relative noise goes as
    ``1 / sqrt(counts)``, and a hot voxel is *absolutely* noisier but
    *relatively* cleaner than a cold one. ``counts_per_ml`` is therefore the
    acquisition's count statistics expressed per unit concentration — the
    knob that says how long the scan was.

    The generator is local (``np.random.default_rng(seed)``): a corpus
    generator that seeded numpy's global state would make every caller's
    subsequent random draw a function of how many volumes were simulated.
    """
    if not (counts_per_ml > 0.0) or not math.isfinite(counts_per_ml):
        raise ValueError(f"counts_per_ml must be finite and > 0, got {counts_per_ml!r}")
    rng = np.random.default_rng(seed)
    counts = np.clip(volume, 0.0, None) * counts_per_ml
    return np.asarray(rng.poisson(counts), dtype=np.float64) / counts_per_ml


def _richardson_lucy(data: np.ndarray, blur: _Blur, iterations: int) -> np.ndarray:
    """Multiplicative ML-EM/Richardson-Lucy deconvolution with the system blur.

    Stands in for the reconstruction's own resolution modelling. The update is
    the standard one, ``x <- x * H^T(d / H x)``, started from the data itself;
    it is the same fixed point OSEM iterates toward, which is why a handful of
    iterations here produce the same *kind* of partially-recovered input the
    real pipeline hands the network: recovery coefficients pushed back toward 1
    from below, and edge overshoot appearing as they go.

    ``H`` is used for its own adjoint. The Gaussian kernel is symmetric, so
    this is exact in the interior; replicate padding makes the true adjoint
    differ within one kernel radius of the FOV edge, and the depth-blended blur
    is only approximately self-adjoint. Both are accepted: this is a data
    generator, not a reconstruction, and it does not have to converge to
    anything in particular.
    """
    estimate = data
    steps = _richardson_lucy_steps(data, blur)
    for _ in range(iterations):
        estimate = next(steps)
    return estimate


def _richardson_lucy_steps(data: np.ndarray, blur: _Blur) -> Iterator[np.ndarray]:
    """Successive Richardson-Lucy estimates, one per iteration, without end.

    Each estimate is a new array, so a caller may keep several.
    """
    # Scale-relative floor on the denominator. An absolute epsilon would be
    # meaningless: activity in kBq/ml spans orders of magnitude between a
    # background voxel and a lesion.
    peak = float(np.max(data)) if data.size else 0.0
    if peak <= 0.0:
        # All-zero (or all-negative) data has nothing to recover and would make
        # every ratio 0/0.
        while True:
            yield data
    floor = 1e-8 * peak
    estimate = np.clip(data, 0.0, None)
    while True:
        expected = blur(estimate)
        ratio = data / np.maximum(expected, floor)
        estimate = np.clip(estimate * blur(ratio), 0.0, None)
        yield estimate


def richardson_lucy_pvc(
    image: np.ndarray,
    voxel_mm: tuple[float, float, float],
    fwhm_mm: float,
    iterations: Iterable[int],
) -> Iterator[tuple[int, np.ndarray]]:
    """Richardson-Lucy partial-volume correction of a reconstructed image.

    The classical post-reconstruction baseline: the image is taken to be the
    true activity blurred by a shift-invariant Gaussian of ``fwhm_mm`` and is
    deconvolved with the multiplicative update of the recovery stage above.
    It sharpens and roughly conserves the counts, so it cannot correct a count
    level the reconstruction got wrong. It has no stopping rule: the iteration
    count is the regulariser, trading recovery against amplified noise and
    edge overshoot, so a caller asks for several and picks one on held-out
    cases. The Gaussian is the right model only for a reconstruction without
    resolution modelling, whose remaining blur is the system PSF.

    Args:
        image: Reconstructed volume (z, y, x), e.g. kBq/ml. A float32 input is
            deconvolved in float32, half the memory and time of float64.
        voxel_mm: Voxel size (z, y, x) in mm.
        fwhm_mm: FWHM of the blur to undo, in mm, ``> 0``.
        iterations: Iteration counts to return, each ``>= 0``; 0 is the image
            itself.

    Returns:
        An iterator of ``(count, estimate)`` for each distinct count, in
        increasing order. One run serves every count. The estimates are new
        arrays, except the image itself for 0.

    Raises:
        ValueError: On a non-3-D or non-finite image, a bad voxel size, a
            non-positive FWHM, or no or a negative iteration count.
    """
    counts = sorted({int(k) for k in iterations})
    if not counts or counts[0] < 0:
        raise ValueError(f"iterations must be counts >= 0, got {counts!r}")
    if not math.isfinite(fwhm_mm) or fwhm_mm <= 0.0:
        raise ValueError(f"fwhm_mm must be finite and > 0, got {fwhm_mm!r}")
    image = np.asarray(image)
    volume = image.astype(np.result_type(image.dtype, np.float32), copy=False)
    if volume.ndim != 3:
        raise ValueError(f"image must be a 3-D (z, y, x) array, got {volume.shape}")
    if not np.all(np.isfinite(volume)):
        raise ValueError("image must be finite")
    gaussian_sigma_voxels(fwhm_mm, voxel_mm)  # validates the voxel size
    blur = _make_blur(voxel_mm, ForwardSpec(fwhm_mm=fwhm_mm))
    # Validation above runs at the call, not at the first next().
    return _snapshots(volume, _richardson_lucy_steps(volume, blur), counts)


def _snapshots(
    start: np.ndarray, steps: Iterator[np.ndarray], counts: list[int]
) -> Iterator[tuple[int, np.ndarray]]:
    """``(count, estimate)`` at each of the sorted ``counts``."""
    done, estimate = 0, start
    for count in counts:
        while done < count:
            estimate = next(steps)
            done += 1
        yield count, estimate


def _validated_activity(activity: np.ndarray) -> np.ndarray:
    """Return the input as a finite float64 (z, y, x) array."""
    volume = np.asarray(activity, dtype=np.float64)
    if volume.ndim != 3:
        raise ValueError(f"activity must be a 3-D (z, y, x) array, got {volume.shape}")
    if not np.all(np.isfinite(volume)):
        raise ValueError("activity must be finite; NaN/inf cannot be forward-projected")
    return volume


def forward_project(
    activity: np.ndarray,
    voxel_mm: tuple[float, float, float],
    spec: ForwardSpec,
) -> np.ndarray:
    """Simulate the reconstruction that the real pipeline would produce.

    The stages run in the order the physical chain does, which is not the order
    the fields are declared in:

    1. **Blur** — the collimator/detector PSF, applied to the activity map.
       This is the acquisition, and the only stage present by default.
    2. **Noise** — Poisson counting statistics on the blurred (i.e. detected)
       signal, because counts are what is counted, not activity.
    3. **Recovery** — Richardson-Lucy iterations standing in for the
       reconstruction's resolution modelling, which necessarily acts on noisy
       data and amplifies it. Running recovery *before* noise would model a
       machine that denoises for free and would hide exactly the
       noise-amplification trade-off that makes the real input hard.
    4. **Post-filter** — the smoothing the reconstruction's penalty term
       applies last.

    Args:
        activity: Activity map (z, y, x) in kBq/ml. Non-negative in practice;
            negative values are not rejected but are clipped before the noise
            stage, since a negative count rate has no meaning.
        voxel_mm: Voxel size (z, y, x) in mm — see :data:`DEFAULT_VOXEL_MM`.
        spec:     The operator's parameters.

    Returns:
        The simulated reconstruction: same shape, ``float32``, non-negative.
        Deterministic given ``(activity, voxel_mm, spec)``.

    Raises:
        ValueError: On a non-3-D or non-finite input, a bad voxel size, a
            negative FWHM, a non-positive ``counts_per_ml`` or a negative
            ``recovery_iterations``.
    """
    if spec.recovery_iterations < 0:
        raise ValueError(
            f"recovery_iterations must be >= 0, got {spec.recovery_iterations!r}"
        )
    volume = _validated_activity(activity)
    blur = _make_blur(voxel_mm, spec)

    simulated = blur(volume)
    if spec.counts_per_ml is not None:
        simulated = _apply_poisson_noise(simulated, spec.counts_per_ml, spec.seed)
    simulated = _richardson_lucy(simulated, blur, spec.recovery_iterations)
    if spec.post_filter_fwhm_mm > 0.0:
        simulated = _blur_fixed_fwhm(simulated, spec.post_filter_fwhm_mm, voxel_mm)

    # Non-negativity is a property of the physical quantity, not of the
    # arithmetic: the blur's truncated tail can leave values around -1e-17.
    return np.clip(simulated, 0.0, None).astype(np.float32)


def recovery_coefficient(
    recon: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Mean measured concentration over mean true concentration inside a mask.

    The quantity the whole project is built around: RC < 1 is the
    partial-volume effect in one number, and it falls the smaller the structure
    is relative to the PSF. Reported on the *mean* over the mask rather than
    the peak, because the peak of a noisy volume is an extreme-value statistic
    and moves with the noise level alone.

    Args:
        recon: Measured/simulated volume.
        truth: Ground-truth activity map, same shape.
        mask:  Boolean (or truthy) region of interest, same shape.

    Returns:
        ``mean(recon[mask]) / mean(truth[mask])``, or ``nan`` when the mask is
        empty or the true activity inside it is zero — neither has a recovery
        coefficient, and returning one would let a silently empty ROI look like
        a measurement.

    Raises:
        ValueError: If the three arrays do not share a shape.
    """
    recon_a = np.asarray(recon, dtype=np.float64)
    truth_a = np.asarray(truth, dtype=np.float64)
    mask_a = np.asarray(mask, dtype=bool)
    if recon_a.shape != truth_a.shape or recon_a.shape != mask_a.shape:
        raise ValueError(
            "recon, truth and mask must share a shape; got "
            f"{recon_a.shape}, {truth_a.shape}, {mask_a.shape}"
        )
    if not mask_a.any():
        return float("nan")
    denominator = float(np.mean(truth_a[mask_a]))
    if denominator == 0.0:
        return float("nan")
    return float(np.mean(recon_a[mask_a])) / denominator
