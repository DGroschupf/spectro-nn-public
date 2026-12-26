"""Optimizer construction with decoupled weight decay.

A spec dataclass plus one builder, mirroring :mod:`core.schedulers`: ``core``
stays free of a ``config`` import, so the parameter-group split is testable
without composing an experiment.

Two choices here are deliberate rather than incidental.

**AdamW, not ``Adam(weight_decay=...)``.** The two are not the same
regulariser. ``torch.optim.Adam`` adds the L2 term to the *gradient*, where
Adam's per-parameter second-moment estimate then divides it — so a weight with
a large gradient history is decayed *less*, which is backwards for a norm
penalty. AdamW applies the decay to the weight directly, decoupled from the
adaptive step. Any experiment that wants to read a weight-decay coefficient
the way the literature does needs the decoupled form.

**Not every parameter is decayed.** Decaying a normalisation gain pulls it
toward zero, which rescales that layer's output rather than penalising model
complexity; decaying a bias shifts the function without touching the weight
norm that matters. The convention is to decay only multi-dimensional tensors
(conv/linear weights) and leave 1-D parameters alone. Models carrying learned
tables that are shaped like weights but act like biases — SwinIR's
relative-position bias — declare them through ``no_weight_decay()``, the timm
convention.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn, optim

logger = logging.getLogger(__name__)

ADAM = "adam"
ADAMW = "adamw"

ParamGroups = list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Everything an optimizer builder may need, already resolved to numbers."""

    learning_rate: float
    name: str = ADAM
    weight_decay: float = 0.0
    skip_norm_and_bias: bool = True


def _unwrap(model: nn.Module) -> nn.Module:
    """Return the inner module behind a DDP/FSDP wrapper, else ``model``."""
    inner = getattr(model, "module", None)
    return inner if isinstance(inner, nn.Module) else model


def declared_no_decay(model: nn.Module) -> frozenset[str]:
    """Parameter names the model itself excludes from weight decay.

    The ``no_weight_decay()`` convention lets a model name the learned tables
    that are shaped like weights but act like biases. Read through any
    DDP/FSDP wrapper, and matched as a *suffix* by :func:`split_decay_groups`,
    so a wrapper's ``module.`` prefix never causes a miss.
    """
    hook = getattr(_unwrap(model), "no_weight_decay", None)
    if not callable(hook):
        return frozenset()
    try:
        return frozenset(str(name) for name in cast("Iterable[object]", hook()))
    except (TypeError, ValueError):
        logger.warning(
            "%s.no_weight_decay() did not yield parameter names; "
            "falling back to the dimensionality rule alone",
            type(_unwrap(model)).__name__,
        )
        return frozenset()


def _matches(name: str, suffixes: frozenset[str]) -> bool:
    """True when ``name`` is, or ends with a dotted path ending in, a suffix."""
    return any(name == suffix or name.endswith(f".{suffix}") for suffix in suffixes)


def split_decay_groups(
    model: nn.Module,
    weight_decay: float,
    *,
    skip_norm_and_bias: bool = True,
) -> ParamGroups:
    """Split trainable parameters into a decayed and an undecayed group.

    Returns a single group when there is nothing to split — zero decay, or the
    split switched off — so the optimizer sees exactly the parameter list it
    saw before this module existed.
    """
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if weight_decay <= 0.0 or not skip_norm_and_bias:
        return [{"params": [p for _, p in trainable], "weight_decay": weight_decay}]

    exempt = declared_no_decay(model)
    decayed: list[nn.Parameter] = []
    undecayed: list[nn.Parameter] = []
    for name, param in trainable:
        target = undecayed if param.ndim < 2 or _matches(name, exempt) else decayed
        target.append(param)

    groups: ParamGroups = []
    if decayed:
        groups.append({"params": decayed, "weight_decay": weight_decay})
    if undecayed:
        groups.append({"params": undecayed, "weight_decay": 0.0})
    logger.info(
        "Weight decay %.3g on %d/%d trainable tensors "
        "(%d exempt: 1-D params + %d model-declared)",
        weight_decay,
        len(decayed),
        len(trainable),
        len(undecayed),
        len(exempt),
    )
    return groups or [{"params": [], "weight_decay": weight_decay}]


def _adam(groups: ParamGroups, spec: OptimizerSpec) -> optim.Optimizer:
    return optim.Adam(groups, lr=spec.learning_rate)


def _adamw(groups: ParamGroups, spec: OptimizerSpec) -> optim.Optimizer:
    return optim.AdamW(groups, lr=spec.learning_rate)


_BUILDERS: dict[str, Callable[[ParamGroups, OptimizerSpec], optim.Optimizer]] = {
    ADAM: _adam,
    ADAMW: _adamw,
}

OPTIMIZER_NAMES: frozenset[str] = frozenset(_BUILDERS)
"""Every optimizer ``build_optimizer`` can construct, for callers validating
config or checkpoint values without reaching into the builder table."""


def build_optimizer(model: nn.Module, spec: OptimizerSpec) -> optim.Optimizer:
    """Construct the optimizer the spec names, with decay groups applied.

    Raises ``ValueError`` on an unknown name rather than silently training
    with a default, matching :func:`core.schedulers.build_scheduler`.
    """
    name = spec.name.lower()
    builder = _BUILDERS.get(name)
    if builder is None:
        msg = (
            f"Unsupported optimizer type {spec.name!r}; "
            f"expected one of {sorted(_BUILDERS)}"
        )
        raise ValueError(msg)
    if name == ADAM and spec.weight_decay > 0.0:
        logger.warning(
            "optimizer_type='adam' with weight_decay=%.3g applies COUPLED L2: "
            "the penalty is divided by Adam's second-moment estimate, so the "
            "effective decay differs per parameter and the coefficient is not "
            "comparable to published AdamW values. Use optimizer_type='adamw'.",
            spec.weight_decay,
        )
    groups = split_decay_groups(
        model, spec.weight_decay, skip_norm_and_bias=spec.skip_norm_and_bias
    )
    return builder(groups, spec)


def weight_norm(model: nn.Module) -> float:
    """Global L2 norm over trainable parameters.

    Logged per epoch as a regime indicator: the grokking literature tracks the
    *ratio* of this against its value at memorization, and finds the rate of
    compression predictive where the absolute value is not — so the absolute
    number has to be on the chart for the ratio to be recoverable afterwards.

    Under FSDP each rank holds only its shard, so this is that rank's partial
    norm rather than the model's. The trajectory still tracks compression,
    which is what the ratio reads; the absolute value is not comparable across
    sharding layouts.
    """
    squares = [
        param.detach().float().pow(2).sum()
        for param in model.parameters()
        if param.requires_grad
    ]
    if not squares:
        return 0.0
    return float(torch.sqrt(torch.stack(squares).sum()).item())
