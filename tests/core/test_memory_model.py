"""The peak-memory closed form must reproduce measurement, not merely correlate.

Every bound this project writes into an Optuna search space is derived from
these predictions, so the bar here is agreement with real hardware to a few MB,
including at a depth the fit never saw.
"""

from __future__ import annotations

import pytest

from spectro_nn.core.memory_model import MemoryFit, Observation, fit_memory_model

# Real B200 measurements (autocast bf16), a subset of logs/probe_b200_4209192.csv.
# Depth 5 is present exactly once on purpose: it is the held-out point, and it
# is also what makes the depth-dropping path fire.
_B200: list[Observation] = [
    (2, 192, 64, 1, 14.875032901763916),
    (2, 192, 96, 1, 22.30887460708618),
    (2, 192, 64, 2, 29.719770908355713),
    (2, 192, 256, 1, 59.704993724823),
    (2, 224, 64, 1, 23.603182315826416),
    (2, 256, 64, 4, 140.7803463935852),
    (2, 224, 224, 2, 164.9622917175293),
    (3, 192, 64, 1, 15.372016429901123),
    (3, 192, 96, 1, 23.125486373901367),
    (3, 192, 64, 2, 30.618871212005615),
    (3, 256, 160, 1, 90.94618463516235),
    (3, 192, 192, 2, 92.39630556106567),
    (4, 192, 64, 1, 15.852006435394287),
    (4, 192, 96, 1, 24.130017280578613),
    (4, 192, 64, 2, 31.19942045211792),
    (4, 224, 96, 1, 37.650025367736816),
    (4, 192, 160, 1, 41.442790508270264),
    (5, 192, 64, 1, 17.394856929779053),
]
_HELD_OUT = (5, 192, 64, 1, 17.394856929779053)


def _peak(fit: MemoryFit, observation: Observation) -> float:
    blocks, patch, filters, batch, _ = observation
    return fit.peak_gb(filters=filters, blocks=blocks, patch=patch, batch=batch)


class TestFitAgainstRealHardware:
    def test_reproduces_every_measurement(self) -> None:
        fit = fit_memory_model(_B200)
        assert fit.max_abs_error_gb < 1e-3
        assert fit.max_rel_error < 1e-4

    def test_predicts_a_depth_it_never_fitted(self) -> None:
        """Depth 5 has one probe, so it is dropped and extrapolated instead."""
        fit = fit_memory_model(_B200)
        assert fit.dropped_levels == (5,)
        assert abs(_peak(fit, _HELD_OUT) - _HELD_OUT[4]) < 0.05

    def test_parameter_memory_roughly_quadruples_per_level(self) -> None:
        """Sanity on the physics: the deepest level dominates the weights."""
        fit = fit_memory_model(_B200)
        ratios = [fit.param_coef[level + 1] / fit.param_coef[level] for level in (2, 3)]
        assert all(3.5 < ratio < 4.5 for ratio in ratios)

    def test_activation_memory_is_cubic_in_patch(self) -> None:
        fit = fit_memory_model(_B200)
        small = fit.peak_gb(filters=64, blocks=3, patch=128, batch=1)
        large = fit.peak_gb(filters=64, blocks=3, patch=256, batch=1)
        params = fit.param_coef[3] * 64**2
        assert (large - params) / (small - params) == pytest.approx(8.0, rel=1e-6)


class TestIdentifiability:
    def test_rejects_an_empty_sweep(self) -> None:
        with pytest.raises(ValueError, match="no successful probes"):
            fit_memory_model([])

    def test_rejects_a_sweep_that_never_moves_the_filter_axis(self) -> None:
        """One point per depth cannot separate parameters from activations."""
        single = [(3, 192, 64, 1, 15.37), (4, 192, 64, 1, 15.85)]
        with pytest.raises(ValueError, match="nothing to fit"):
            fit_memory_model(single)

    def test_a_thin_depth_does_not_poison_the_well_fitted_ones(self) -> None:
        """The whole system used to go rank-deficient over one lonely depth."""
        fit = fit_memory_model(_B200)
        for observation in _B200:
            if observation[0] == 5:
                continue
            assert abs(_peak(fit, observation) - observation[4]) < 1e-3


class TestDepthIsolation:
    def test_a_misbehaving_depth_cannot_corrupt_another(self) -> None:
        """The shared coefficient this replaces let one bad depth wreck all of them.

        The B200 model-mode run mispredicted blocks=5 by 15.6% on a point that
        the same closed form, fitted from an earlier sweep, gets to 0.02% — the
        difference being that the earlier sweep contained no blocks=6, whose
        3-voxel bottleneck is where the form is most likely to break.
        """
        param = {5: 4.9271e-04, 6: 1.9708e-03}
        act = {5: 3.3820e-08, 6: 3.3834e-08}

        def truth(blocks: int, patch: int, filters: int, batch: int) -> float:
            per_sample = act[blocks] * filters + 7.4514e-09
            return param[blocks] * filters**2 + batch * patch**3 * per_sample

        def measured(blocks: int, patch: int, filters: int, batch: int) -> float:
            clean = truth(blocks, patch, filters, batch)
            return clean * 1.35 + 6.0 if blocks == 6 else clean

        points = [
            (blocks, patch, filters, batch, measured(blocks, patch, filters, batch))
            for blocks in (5, 6)
            for patch, filters, batch in (
                (192, 64, 1),
                (192, 96, 1),
                (192, 128, 1),
                (192, 64, 2),
                (256, 64, 1),
            )
        ]
        fit = fit_memory_model(points)
        assert fit.levels[5].max_abs_error_gb < 1e-6
        assert fit.levels[6].max_abs_error_gb > 1.0
        assert fit.suspect_levels(0.02) == (6,)
        far = fit.peak_gb(filters=128, blocks=5, patch=192, batch=4)
        assert far == pytest.approx(truth(5, 192, 128, 4), rel=1e-6)


class TestSynthetic:
    def test_recovers_exact_coefficients(self) -> None:
        param, act, base = 1.2e-4, 3.4e-8, 7.5e-9

        def truth(blocks: int, patch: int, filters: int, batch: int) -> float:
            return param * filters**2 + batch * patch**3 * (act * filters + base)

        points = [
            (blocks, patch, filters, batch, truth(blocks, patch, filters, batch))
            for blocks in (3, 4)
            for patch in (128, 192)
            for filters in (32, 64)
            for batch in (1, 2)
        ]
        fit = fit_memory_model(points)
        assert fit.param_coef[3] == pytest.approx(param, rel=1e-6)
        assert fit.act_coef[4] == pytest.approx(act, rel=1e-6)
        assert fit.levels[3].act_base == pytest.approx(base, rel=1e-6)
