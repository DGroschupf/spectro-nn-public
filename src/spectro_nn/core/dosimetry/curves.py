"""Time-activity-curve fitting, cumulated activity and absorbed dose.

Pure numerics over ``(hours, activity)`` series — no file I/O, no ROI geometry,
no CLI. Two integrals are offered because they fail differently:

``fit_tac`` + ``TacFit.cumulated_activity_bq_s``
    Mono-exponential ``A(t) = A0 * exp(-ln2 * t / T_eff)`` integrated
    analytically from injection to infinity. Exact when the model holds, and
    withheld entirely when it does not: least squares answers a flat or rising
    series by driving the decay constant toward zero, which sends the integral
    to infinity. See :func:`_fit_reliability`.

``hybrid_auc``
    Trapezoid over the measured points, a constant plateau back to ``t=0`` and
    a tail whose half-life is capped at the physical one. Never diverges, so a
    flagged ROI still carries a number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from spectro_nn.core.dosimetry.grid import TISSUE_DENSITY_G_ML, VOXEL_VOLUME_ML

SECONDS_PER_HOUR = 3600.0


# 177Lu physical half-life. An *effective* half-life combines physical decay
# with biological clearance, so it can never exceed this: T_eff > T_phys means
# the measured activity did not decay, and the mono-exponential model does not
# describe the data.
LU177_HALFLIFE_HOURS = 159.5


# Mono-exponential fit seed. The fit runs in hours (not seconds) and seeds A0
# from the first measured point: seeding a fixed 1e7 Bq against ROI activities
# of 1e2-1e4 Bq left the least-squares problem badly scaled, and on some
# timepoint grids curve_fit stopped on ftol far from the optimum — a noiseless
# A0=1000 Bq, T_eff=53 h series fitted as A0=4.6e4 Bq, T_eff=0.72 h.
FIT_INITIAL_HALFLIFE_HOURS = 48.0


# Strictly positive: T_eff = 0 divides by zero inside ``exponential_func``.
FIT_MIN_HALFLIFE_HOURS = 1e-3


# A fit whose R^2 falls below this is reported but its integral is suppressed:
# extrapolating 0 -> infinity through a curve that does not describe the data
# produces a number with no physical meaning.
FIT_MIN_R_SQUARED = 0.5


# --- Absorbed dose (opt-in) -------------------------------------------------
# ICRP reference red bone marrow: S-value at the reference marrow mass. The
# patient S-value is rescaled as S = S_ref * (m_ref / m_roi).
S_VALUE_RED_BONE_MARROW_MGY_MBQ_S = 1.15e-5  # mGy/MBq/s


REF_MASS_RED_BONE_MARROW_G = 1170.0  # g


# mGy/MBq/s * Bq*s -> Gy: 1e-3 (mGy->Gy) * 1e-6 (Bq->MBq).
S_VALUE_UNIT_SCALE = 1e-9


# A two-parameter fit needs three points before R^2 says anything.
_MIN_TIMEPOINTS = 3


# ---------------------------------------------------------------------------
# Hybrid (trapezoid + capped tail) cumulated activity
# ---------------------------------------------------------------------------

TAIL_FITTED = "fitted"


TAIL_PHYSICAL = "physical"


def exponential_func(x: np.ndarray, a0: float, eff_half_life: float) -> np.ndarray:
    """Mono-exponential decay with an effective half-life (same units as ``x``)."""
    return a0 * np.exp(-np.log(2) * x / eff_half_life)


@dataclass(frozen=True)
class TacFit:
    """Result of one mono-exponential time-activity fit.

    ``cumulated_activity_bq_s`` is ``None`` when the fit is *unreliable* — the
    parameters are still reported so the failure is inspectable, but the
    0 -> infinity integral they imply is not.
    """

    a0_bq: float
    eff_half_life_hours: float
    r_squared: float | None
    cumulated_activity_bq_s: float | None
    unreliable_reason: str | None = None

    @property
    def is_reliable(self) -> bool:
        """Whether ``cumulated_activity_bq_s`` may be trusted."""
        return self.unreliable_reason is None


def _fit_reliability(t_eff_h: float, r_squared: float | None) -> str | None:
    """Why this fit's integral must not be trusted, or ``None`` if it can be.

    Two independent failure modes, both seen on real prediction curves that are
    flat or rising in time:

    - A fit that does not describe the data at all (low ``R^2``), where the
      extrapolation back to t=0 and forward to infinity is unconstrained.
    - ``T_eff`` above the physical half-life. Least squares answers a
      non-decaying series by driving the decay constant to zero, which sends the
      analytic integral ``A0 * T_eff / ln2`` to infinity — one marrow ROI
      produced ``T_eff = 1.7e10 h`` and ``AUC = 8e16 Bq*s``.

    ``R^2`` is checked first because a flat series trips both, and "the model
    does not describe this curve" is the diagnosis worth reporting: a marrow ROI
    with ``R^2 = -6e-7`` was labelled ``half_life_exceeds_physical``, which reads
    as a merely slow decay rather than as a fit to a constant.

    Clamping ``T_eff`` instead of flagging it would be worse: it replaces an
    obviously broken number with a plausible-looking one. ``hybrid_auc`` gives
    the usable alternative — it never extrapolates a broken decay constant.
    """
    if not np.isfinite(t_eff_h) or t_eff_h <= 0:
        return "non_finite_half_life"
    if r_squared is not None and r_squared < FIT_MIN_R_SQUARED:
        return "poor_fit"
    if t_eff_h > LU177_HALFLIFE_HOURS:
        return "half_life_exceeds_physical"
    return None


def fit_tac(timepoints_hours: list[float], activities_bq: list[float]) -> TacFit | None:
    """Fit ``A0 * exp(-ln2 * t / T_eff)`` and integrate it from 0 to infinity.

    The fit runs in hours; only the cumulated activity is converted to Bq*s.
    Returns ``None`` when ``curve_fit`` cannot produce parameters at all; a fit
    that converges to a physically impossible answer comes back with
    ``cumulated_activity_bq_s=None`` and an ``unreliable_reason`` instead.
    """
    t_h = np.asarray(timepoints_hours, dtype=np.float64)
    acts = np.asarray(activities_bq, dtype=np.float64)

    if not (np.isfinite(t_h).all() and np.isfinite(acts).all()):
        return None

    seed_a0 = (
        float(acts[0])
        if acts.size and acts[0] > 0
        else float(np.max(acts, initial=1.0))
    )
    try:
        popt, _ = curve_fit(
            exponential_func,
            t_h,
            acts,
            p0=[max(seed_a0, 1e-9), FIT_INITIAL_HALFLIFE_HOURS],
            bounds=([0.0, FIT_MIN_HALFLIFE_HOURS], [np.inf, np.inf]),
        )
    except (RuntimeError, ValueError):
        return None

    a0, eff_half_life_h = (float(v) for v in popt)

    predicted = exponential_func(t_h, a0, eff_half_life_h)
    ss_res = float(np.sum((acts - predicted) ** 2))
    ss_tot = float(np.sum((acts - acts.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else None

    reason = _fit_reliability(eff_half_life_h, r_squared)
    cumulated = (
        None
        if reason is not None
        else a0 * (eff_half_life_h * SECONDS_PER_HOUR) / np.log(2)
    )

    return TacFit(
        a0_bq=a0,
        eff_half_life_hours=eff_half_life_h,
        r_squared=r_squared,
        cumulated_activity_bq_s=cumulated,
        unreliable_reason=reason,
    )


@dataclass(frozen=True)
class HybridAuc:
    """Cumulated activity that uses the measurements instead of extrapolating.

    ``tail_source`` is ``"fitted"`` when the mono-exponential fit produced a
    physically admissible half-life for the post-last-scan tail, and
    ``"physical"`` when it did not and the 177Lu physical half-life was used —
    the slowest decay a real curve can have, so the tail is an upper bound.
    """

    cumulated_activity_bq_s: float
    tail_half_life_hours: float
    tail_source: str


def _tail_half_life_hours(fit: TacFit | None) -> tuple[float, str]:
    """Half-life for the post-last-scan tail, and where it came from."""
    if fit is not None:
        t_eff = fit.eff_half_life_hours
        if np.isfinite(t_eff) and 0 < t_eff <= LU177_HALFLIFE_HOURS:
            return t_eff, TAIL_FITTED
    return LU177_HALFLIFE_HOURS, TAIL_PHYSICAL


def hybrid_auc(
    timepoints_hours: list[float],
    activities_bq: list[float],
    fit: TacFit | None = None,
) -> HybridAuc | None:
    """Cumulated activity by trapezoid over the data plus a capped tail.

    Three pieces, the standard MIRD construction for curves too noisy or too
    flat to fit:

    - ``0 -> t_1``: the first measurement held constant (no scan covers the
      uptake phase, and back-extrapolating a fitted exponential through it is
      exactly what blows up on a non-decaying series)
    - ``t_1 -> t_N``: trapezoid over the measured points
    - ``t_N -> infinity``: ``A(t_N) * T_tail / ln2``, with ``T_tail`` the fitted
      half-life when it is admissible and the *physical* half-life otherwise

    The result is therefore finite for any input, including the flat prediction
    curves whose analytic integral is suppressed by :func:`_fit_reliability`.
    Negative activities are clipped to zero. Returns ``None`` only for
    non-finite or empty input.
    """
    t_h = np.asarray(timepoints_hours, dtype=np.float64)
    acts = np.asarray(activities_bq, dtype=np.float64)
    if t_h.size == 0 or not (np.isfinite(t_h).all() and np.isfinite(acts).all()):
        return None

    order = np.argsort(t_h)
    t_h, acts = t_h[order], np.clip(acts[order], 0.0, None)

    head = float(acts[0]) * float(max(t_h[0], 0.0))
    body = float(np.trapezoid(acts, t_h)) if t_h.size > 1 else 0.0
    tail_half_life, tail_source = _tail_half_life_hours(fit)
    tail = float(acts[-1]) * tail_half_life / np.log(2)

    return HybridAuc(
        cumulated_activity_bq_s=(head + body + tail) * SECONDS_PER_HOUR,
        tail_half_life_hours=tail_half_life,
        tail_source=tail_source,
    )


def roi_mass_g(n_voxels: float, voxel_volume_ml: float = VOXEL_VOLUME_ML) -> float:
    """ROI mass from its voxel count, at soft-tissue density."""
    return n_voxels * voxel_volume_ml * TISSUE_DENSITY_G_ML


def s_value_gy_per_bq_s(
    mass_g: float,
    s_value_ref: float = S_VALUE_RED_BONE_MARROW_MGY_MBQ_S,
    ref_mass_g: float = REF_MASS_RED_BONE_MARROW_G,
) -> float | None:
    """Red-bone-marrow S-value rescaled to this ROI's mass.

    ``None`` for an empty ROI. The reference S-value assumes the whole
    reference red marrow (``ref_mass_g``); a single lesion-bearing vertebra is
    far lighter, so the rescaled value — and the absolute dose it produces —
    is only meaningful relative to another source on the same ROI.
    """
    if mass_g <= 0:
        return None
    return S_VALUE_UNIT_SCALE * s_value_ref * (ref_mass_g / mass_g)


def dose_gy(cumulated_activity_bq_s: float, s_value: float | None) -> float | None:
    """Absorbed dose [Gy] from cumulated activity [Bq*s] and an S-value."""
    if s_value is None:
        return None
    return cumulated_activity_bq_s * s_value
