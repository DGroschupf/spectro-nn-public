"""``core.schedulers`` builds the policy the config names, and nothing else."""

from __future__ import annotations

import pytest


def _optimizer(lr: float = 0.01) -> object:
    import torch
    from torch import optim

    return optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=lr)


class TestBuildScheduler:
    def test_none_returns_no_scheduler(self) -> None:
        from spectro_nn.core.schedulers import (
            NO_SCHEDULER,
            SchedulerSpec,
            build_scheduler,
        )

        assert (
            build_scheduler(NO_SCHEDULER, _optimizer(), SchedulerSpec(num_epochs=10))
            is None
        )

    def test_unknown_name_raises_rather_than_training_unscheduled(self) -> None:
        from spectro_nn.core.schedulers import SchedulerSpec, build_scheduler

        with pytest.raises(ValueError, match="Unsupported LR scheduler type"):
            build_scheduler("nope", _optimizer(), SchedulerSpec(num_epochs=10))

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("step", "StepLR"),
            ("multistep", "MultiStepLR"),
            ("cosine", "CosineAnnealingLR"),
            ("plateau", "ReduceLROnPlateau"),
            ("warmup_cosine", "SequentialLR"),
            ("poly", "PolynomialLR"),
            ("one_cycle", "OneCycleLR"),
        ],
    )
    def test_each_policy_builds_its_torch_scheduler(
        self, name: str, expected: str
    ) -> None:
        from spectro_nn.core.schedulers import SchedulerSpec, build_scheduler

        sched = build_scheduler(
            name,
            _optimizer(),
            SchedulerSpec(num_epochs=10, warmup_epochs=2, milestones=[3, 6]),
        )
        assert type(sched).__name__ == expected

    def test_every_config_scheduler_value_is_buildable(self) -> None:
        """The enum and the dispatch table must not drift apart."""
        from spectro_nn.config.experiment import LRScheduler
        from spectro_nn.core.schedulers import BUILDERS, NO_SCHEDULER

        assert {s.value for s in LRScheduler} == {*BUILDERS, NO_SCHEDULER}

    def test_one_cycle_scales_max_lr_from_the_optimizer(self) -> None:
        from spectro_nn.core.schedulers import SchedulerSpec, build_scheduler

        sched = build_scheduler(
            "one_cycle",
            _optimizer(lr=0.01),
            SchedulerSpec(num_epochs=10, max_lr_factor=10.0),
        )
        assert sched is not None
        assert sched.optimizer.param_groups[0]["max_lr"] == pytest.approx(0.1)

    def test_warmup_cosine_survives_a_single_epoch_run(self) -> None:
        """``num_epochs - warmup`` must not reach zero: T_max=0 raises."""
        from spectro_nn.core.schedulers import SchedulerSpec, build_scheduler

        assert (
            build_scheduler(
                "warmup_cosine",
                _optimizer(),
                SchedulerSpec(num_epochs=1, warmup_epochs=1),
            )
            is not None
        )
