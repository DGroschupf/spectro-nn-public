"""Learning-rate scheduler construction.

A dispatch table, one builder per policy, keyed by the scheduler name. Takes
:class:`SchedulerSpec` — plain numbers — rather than the Pydantic
``LRSchedulerConfig``, so ``core`` stays free of a ``config`` import and the
builders are testable without composing an experiment.

Adding a policy means adding one builder and one table entry; the previous
if-chain grew a branch per policy inside the Trainer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from torch import optim

Scheduler = optim.lr_scheduler.LRScheduler


@dataclass(frozen=True, slots=True)
class SchedulerSpec:
    """Everything a scheduler builder may need, already resolved to numbers."""

    num_epochs: int
    warmup_epochs: int = 0
    step_size: int = 5
    gamma: float = 0.1
    milestones: list[int] = field(default_factory=list)
    max_lr_factor: float = 10.0
    pct_start: float = 0.3


def _step(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    return optim.lr_scheduler.StepLR(opt, step_size=spec.step_size, gamma=spec.gamma)


def _multistep(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    return optim.lr_scheduler.MultiStepLR(
        opt, milestones=spec.milestones, gamma=spec.gamma
    )


def _cosine(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    return optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.num_epochs)


def _plateau(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    return optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=spec.gamma)


def _warmup_cosine(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    warmup = max(spec.warmup_epochs, 1)
    return optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[
            optim.lr_scheduler.LinearLR(
                opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup
            ),
            optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(spec.num_epochs - warmup, 1)
            ),
        ],
        milestones=[warmup],
    )


#: Fixed exponent of the polynomial decay; not configurable today.
POLY_POWER = 0.9


def _poly(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    return optim.lr_scheduler.PolynomialLR(
        opt, total_iters=spec.num_epochs, power=POLY_POWER
    )


def _one_cycle(opt: optim.Optimizer, spec: SchedulerSpec) -> Scheduler:
    base_lr = opt.param_groups[0]["lr"]
    return optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=base_lr * spec.max_lr_factor,
        total_steps=spec.num_epochs,
        pct_start=spec.pct_start,
    )


Builder = Callable[[optim.Optimizer, SchedulerSpec], Scheduler]

#: Scheduler name -> builder. Keys are the ``LRScheduler`` enum *values*, so
#: ``config`` owns the vocabulary and ``core`` only maps it to torch objects.
#: ``"none"`` is absent on purpose: it means "no scheduler", not "unknown".
BUILDERS: dict[str, Builder] = {
    "step": _step,
    "multistep": _multistep,
    "cosine": _cosine,
    "plateau": _plateau,
    "warmup_cosine": _warmup_cosine,
    "poly": _poly,
    "one_cycle": _one_cycle,
}

NO_SCHEDULER = "none"


def build_scheduler(
    name: str,
    optimizer: optim.Optimizer,
    spec: SchedulerSpec,
) -> Scheduler | None:
    """Build the scheduler ``name`` describes, or ``None`` for no scheduling.

    Returns ``None`` for :data:`NO_SCHEDULER` so callers can guard the step
    with a single None-check. An unknown name raises rather than silently
    training without a schedule.
    """
    if name == NO_SCHEDULER:
        return None
    builder = BUILDERS.get(name)
    if builder is None:
        msg = f"Unsupported LR scheduler type: {name!r}"
        raise ValueError(msg)
    return builder(optimizer, spec)
