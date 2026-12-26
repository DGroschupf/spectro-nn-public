"""The memory guard must refuse infeasible trials without scoring them.

Two things have to hold at once, and they pull in opposite directions:

* the search space stays WIDE — filters are not capped at what the deepest
  network can afford — so every axis remains an axis whose importance can be
  read off the finished study;
* nothing infeasible ever trains, and nothing infeasible ever contributes a
  number to the model of the objective.

The second is what separates this from returning ``inf``: an architecture that
cannot be built has no score, and inventing a bad one for it would corrupt the
surface the search exists to learn.
"""

from __future__ import annotations

from types import SimpleNamespace

import optuna
import pytest

from spectro_nn.application.optimizer_feasibility import (
    _GUARD_PREDICTED_ATTR,
    _GUARD_VIOLATION_ATTR,
    _predicted_peak_gb,
    trial_constraints,
)
from spectro_nn.config.experiment import (
    CroppingConfig,
    MemoryGuardConfig,
    MemoryLevelFitConfig,
)

# Fitted on a B200 from logs/probe_b200_4211490.csv — the depths this study
# searches. blocks=6 is deliberately absent: the probe measured it at a 9.9%
# residual and excluded it, and a depth the closed form cannot reproduce must
# not be judged by it.
_LEVELS = {
    2: MemoryLevelFitConfig(
        param_coef=7.3989e-06, act_coef=3.2654e-08, act_base=7.4659e-09
    ),
    5: MemoryLevelFitConfig(
        param_coef=4.9370e-04, act_coef=3.3820e-08, act_base=7.4638e-09
    ),
}


def _config(
    *,
    blocks: int,
    filters: int,
    batch: int = 4,
    patch: int = 192,
    enabled: bool = True,
    budget_gb: float | None = 159.1,
    cropping: CroppingConfig | None = None,
) -> SimpleNamespace:
    guard = MemoryGuardConfig(
        enabled=enabled,
        budget_gb=budget_gb if enabled else None,
        levels=_LEVELS if enabled else {},
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            name="unet",
            unet=SimpleNamespace(num_blocks=blocks, num_filters=filters),
        ),
        training=SimpleNamespace(patch_size=patch, batch_size=batch),
        cropping=cropping,
        optimization=SimpleNamespace(memory_guard=guard),
    )


class TestPrediction:
    @pytest.mark.parametrize(
        ("blocks", "filters", "expected_gb"),
        # Cross-checked against the probe's own report at patch 192, batch 4.
        [(2, 128, 118.7), (5, 128, 130.9), (5, 160, 166.0), (2, 192, 178.0)],
    )
    def test_matches_the_probe_report(
        self, blocks: int, filters: int, expected_gb: float
    ) -> None:
        predicted = _predicted_peak_gb(_config(blocks=blocks, filters=filters))
        assert predicted is not None
        assert predicted == pytest.approx(expected_gb, abs=0.2)

    def test_an_unfitted_depth_is_never_blocked(self) -> None:
        """The probe excluded blocks=6; the guard must not extrapolate into it.

        Blocking on a depth the closed form does not reproduce would delete a
        region on the strength of a number known to be wrong.
        """
        assert _predicted_peak_gb(_config(blocks=6, filters=64)) is None

    def test_disabled_guard_predicts_nothing(self) -> None:
        assert _predicted_peak_gb(_config(blocks=5, filters=256, enabled=False)) is None

    def test_a_z_slider_crop_is_priced_by_its_volume_not_its_first_axis(self) -> None:
        """(160, 204, 204) is 6.66 Mvox — a cubic 160 would be 4.10 Mvox.

        Pricing the z extent as a cube under-reads by 60%, which is exactly the
        gap that lets a trial clear the guard and then OOM on real data.
        """
        slider = CroppingConfig(
            patch_geometry="z_slider",
            patch_size=(160, 204, 204),
            z_slider_inplane=204,
        )
        cubic = CroppingConfig(patch_size=(160, 160, 160))
        as_slider = _predicted_peak_gb(_config(blocks=5, filters=128, cropping=slider))
        as_cubic = _predicted_peak_gb(_config(blocks=5, filters=128, cropping=cubic))
        assert as_slider is not None and as_cubic is not None
        assert as_slider > as_cubic * 1.5


class TestConstraints:
    def test_an_overshoot_is_reported_as_a_violation(self) -> None:
        trial = optuna.trial.create_trial(
            params={},
            distributions={},
            value=0.0,
            user_attrs={_GUARD_VIOLATION_ATTR: 6.9, _GUARD_PREDICTED_ATTR: 166.0},
        )
        assert trial_constraints(trial) == (6.9, 0.0)

    def test_a_feasible_trial_reports_no_violation(self) -> None:
        trial = optuna.trial.create_trial(
            params={},
            distributions={},
            value=0.0,
            user_attrs={_GUARD_VIOLATION_ATTR: -28.2},
        )
        assert trial_constraints(trial)[0] < 0

    def test_a_trial_from_before_the_guard_counts_as_feasible(self) -> None:
        """Studies resume. A trial with no guard attr predates it, and absence
        of evidence must not be read as a violation."""
        trial = optuna.trial.create_trial(params={}, distributions={}, value=0.0)
        assert trial_constraints(trial) == (0.0, 0.0)


class TestSamplerWiring:
    """The constraint only does anything if it reaches the sampler."""

    @staticmethod
    def _sampler(enabled: bool, max_step_seconds: float = 0.0) -> object:
        from spectro_nn.orchestration.training_service import _build_optuna_sampler

        guard = MemoryGuardConfig(
            enabled=enabled,
            budget_gb=159.1 if enabled else None,
            levels=_LEVELS if enabled else {},
        )
        config = SimpleNamespace(
            optimization=SimpleNamespace(
                multi_objective=False,
                sampler="tpe",
                memory_guard=guard,
                max_step_seconds=max_step_seconds,
            )
        )
        return _build_optuna_sampler(config)

    def test_the_guard_attaches_its_constraints_func(self) -> None:
        assert self._sampler(True)._constraints_func is trial_constraints

    def test_a_step_budget_alone_attaches_the_constraints_func(self) -> None:
        """The slow-step guard is armed independently of the memory guard.

        They catch different infeasibilities — bytes vs wall clock — so either
        one on has to bring the constraint wiring up.
        """
        sampler = self._sampler(False, max_step_seconds=30.0)

        assert sampler._constraints_func is trial_constraints

    def test_no_guard_means_no_constraints_func(self) -> None:
        """Unconstrained TPE, byte for byte what every earlier study ran."""
        assert self._sampler(False)._constraints_func is None


class TestSplitting:
    """An infeasible trial must not be ranked against feasible ones by score.

    This is the property the whole design rests on, and it lives in Optuna, so
    it is asserted against Optuna rather than assumed from its docs.
    """

    def test_infeasible_trials_are_bucketed_apart_from_the_objective(self) -> None:
        from optuna.samplers._base import _CONSTRAINTS_KEY
        from optuna.samplers._tpe.sampler import _split_trials

        study = optuna.create_study(direction="minimize")

        def _trial(value: float, violation: float) -> optuna.trial.FrozenTrial:
            return optuna.trial.create_trial(
                params={},
                distributions={},
                value=value,
                system_attrs={_CONSTRAINTS_KEY: [violation]},
            )

        # The infeasible trial carries the BEST score. Without constraints it
        # would be the one TPE chases; with them it must never be "below".
        infeasible = _trial(0.01, 6.9)
        feasible = [_trial(0.5, -1.0), _trial(0.9, -1.0)]
        below, _above = _split_trials(
            study, [infeasible, *feasible], n_below=1, constraints_enabled=True
        )
        assert below[0].value == 0.5
        assert infeasible not in below
