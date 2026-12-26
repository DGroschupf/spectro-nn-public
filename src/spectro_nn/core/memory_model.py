"""Closed-form model of UNet3D peak training memory.

Peak allocation of one forward + backward + Adam step at block depth ``L``::

    peak_gb(f, L, s, b) = p_L * f**2 + b * s**3 * (a1_L * f + a0_L)

The first term is parameters plus Adam state, the second per-sample
activations (``f`` filters, ``s`` patch edge, ``b`` batch). Every depth is
fitted on its own from probes (``scripts/probe_local_memory.py --mode model``),
so a depth that breaks the form is reported and excluded without disturbing
the others. Derivation and validation: docs/methods.md, section 11.3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Each extra UNet level roughly quadruples the parameter count (the deepest
# level dominates and its channel count doubles) and adds a quarter of the
# previous level's activation increment. Used only to extrapolate to a depth
# that was never calibrated; a calibrated depth always uses its own fit.
_PARAM_GROWTH_PER_LEVEL = 4.0
_ACT_TAIL_RATIO = 0.25


@dataclass(frozen=True)
class LevelFit:
    """One block depth's three coefficients and how well they reproduce it."""

    param_coef: float
    """GB per filter**2 — parameters and Adam state."""

    act_coef: float
    """GB per (filter * voxel * sample) — filter-scaled activations."""

    act_base: float
    """GB per (voxel * sample) — the filter-independent activation remainder."""

    n_points: int
    max_abs_error_gb: float
    max_rel_error: float

    def peak_gb(self, *, filters: int, patch: int, batch: int) -> float:
        """Predicted peak allocation in GB at this depth."""
        params = self.param_coef * float(filters) ** 2
        per_sample = self.act_coef * float(filters) + self.act_base
        return params + float(batch) * float(patch) ** 3 * per_sample


@dataclass(frozen=True)
class MemoryFit:
    """Per-depth fits plus the residuals that justify trusting them."""

    levels: dict[int, LevelFit]

    dropped_levels: tuple[int, ...] = ()
    """Depths with too few probes to identify, so they are extrapolated."""

    @property
    def n_points(self) -> int:
        """Probes used across all fitted depths."""
        return sum(level.n_points for level in self.levels.values())

    @property
    def max_abs_error_gb(self) -> float:
        """Worst absolute residual over all depths, in GB."""
        return max((f.max_abs_error_gb for f in self.levels.values()), default=0.0)

    @property
    def max_rel_error(self) -> float:
        """Worst relative residual over all depths."""
        return max((f.max_rel_error for f in self.levels.values()), default=0.0)

    @property
    def param_coef(self) -> dict[int, float]:
        """``p_L`` per depth."""
        return {level: fit.param_coef for level, fit in self.levels.items()}

    @property
    def act_coef(self) -> dict[int, float]:
        """``a1_L`` per depth."""
        return {level: fit.act_coef for level, fit in self.levels.items()}

    def suspect_levels(self, tolerance: float, abs_gb: float = 0.25) -> tuple[int, ...]:
        """Depths the closed form fails to reproduce, i.e. not to be trusted.

        A depth whose own measurements it cannot fit will not predict that
        depth's frontier either, and — unlike under a shared-coefficient fit —
        excluding it costs the other depths nothing. The absolute threshold
        matters as much as the relative one: a depth whose calibration probes
        are all large can hide a 1 GB systematic inside 2%, and 1 GB of
        systematic error extrapolates into tens at the frontier.
        """
        return tuple(
            level
            for level, fit in sorted(self.levels.items())
            if fit.max_rel_error > tolerance or fit.max_abs_error_gb > abs_gb
        )

    def peak_gb(self, *, filters: int, blocks: int, patch: int, batch: int) -> float:
        """Predicted peak allocation in GB for one training step."""
        return self._level(blocks).peak_gb(filters=filters, patch=patch, batch=batch)

    def _level(self, blocks: int) -> LevelFit:
        if blocks in self.levels:
            return self.levels[blocks]
        near = min(self.levels, key=lambda level: abs(level - blocks))
        return LevelFit(
            param_coef=self.levels[near].param_coef
            * _PARAM_GROWTH_PER_LEVEL ** (blocks - near),
            act_coef=self._extrapolated_act_coef(blocks, near),
            act_base=self.levels[near].act_base,
            n_points=0,
            max_abs_error_gb=float("nan"),
            max_rel_error=float("nan"),
        )

    def _extrapolated_act_coef(self, blocks: int, near: int) -> float:
        """Follow the activation coefficient's geometric tail to a new depth.

        Adding level ``n`` contributes a quarter of what level ``n-1`` did, so
        the coefficient converges with depth and the last measured increment
        determines every later one. Extrapolating shallower reverses it.
        """
        known = sorted(self.levels)
        if len(known) < 2:
            return self.levels[near].act_coef
        if blocks > known[-1]:
            deepest, previous = known[-1], known[-2]
            step = (self.levels[deepest].act_coef - self.levels[previous].act_coef) / (
                deepest - previous
            )
            tail = sum(
                step * _ACT_TAIL_RATIO**k for k in range(1, blocks - deepest + 1)
            )
            return self.levels[deepest].act_coef + tail
        shallowest, following = known[0], known[1]
        step = (self.levels[following].act_coef - self.levels[shallowest].act_coef) / (
            following - shallowest
        )
        tail = sum(step / _ACT_TAIL_RATIO**k for k in range(shallowest - blocks))
        return self.levels[shallowest].act_coef - tail


Observation = tuple[int, int, int, int, float]
"""(blocks, patch, filters, batch, peak_gb) for one successful probe."""


def _fit_one_level(rows: list[Observation]) -> LevelFit | None:
    """Solve one depth's three coefficients, or ``None`` if underdetermined.

    Three distinct filter counts at a single (patch, batch) already identify
    all three: the columns are quadratic, linear and constant in ``filters``,
    which is a Vandermonde system. Extra points at other patch/batch values are
    what *test* the volume scaling rather than what identifies it.
    """
    matrix = np.array(
        [
            [
                float(filters) ** 2,
                float(batch) * float(patch) ** 3 * float(filters),
                float(batch) * float(patch) ** 3,
            ]
            for _, patch, filters, batch, _ in rows
        ],
        dtype=np.float64,
    )
    targets = np.array([peak for *_, peak in rows], dtype=np.float64)
    if len(rows) < 3 or np.linalg.matrix_rank(matrix) < 3:
        return None
    coefficients, *_ = np.linalg.lstsq(matrix, targets, rcond=None)
    residual = matrix @ coefficients - targets
    return LevelFit(
        param_coef=float(coefficients[0]),
        act_coef=float(coefficients[1]),
        act_base=float(coefficients[2]),
        n_points=len(rows),
        max_abs_error_gb=float(np.abs(residual).max()),
        max_rel_error=float(np.abs(residual / targets).max()),
    )


def fit_memory_model(observations: list[Observation]) -> MemoryFit:
    """Fit the peak-memory form independently at each block depth.

    Depths that cannot be identified are dropped and reported in
    ``dropped_levels``; predictions for them come from the geometric
    recursions instead. Raises ``ValueError`` only when no depth at all is
    identifiable — a silently rank-deficient fit would produce confident
    nonsense at exactly the frontier the caller is about to trust it on.
    """
    if not observations:
        raise ValueError("no successful probes to fit")
    fits: dict[int, LevelFit] = {}
    dropped: list[int] = []
    for level in sorted({blocks for blocks, *_ in observations}):
        rows = [obs for obs in observations if obs[0] == level]
        fit = _fit_one_level(rows)
        if fit is None:
            dropped.append(level)
        else:
            fits[level] = fit
    if not fits:
        raise ValueError(
            f"no depth among {sorted({b for b, *_ in observations})} was probed "
            "at three independent (filters, patch, batch) points — nothing to fit"
        )
    return MemoryFit(levels=fits, dropped_levels=tuple(dropped))
