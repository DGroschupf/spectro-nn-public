"""Regime diagnosis for a training run, read off its per-epoch trace.

A run whose training loss has gone flat looks the same from the loss curve
whether it has memorised the training set and is on its way to generalising,
or has simply been decayed into underfitting. The two are told apart by the
*weight-norm* trajectory read together with the loss, which is why the trainer
logs both every epoch. This module turns that trace into a named regime and
two numbers, so "is this run grokking or is it dying?" is answered from the
trace rather than by squinting at a chart.

**The definitions here are regression analogues, not the paper's
definitions.** arXiv:2609.10657 defines memorisation as train accuracy > 99%
and generalisation as test accuracy > 95%. Neither exists for a continuous
voxel-regression target: there is no threshold at which a predicted activity
becomes correct. The analogues used instead are the onset of the *training
plateau* for memorisation and a material, settled improvement of the selection
metric for generalisation. Everything downstream of those inherits the
analogy, and the report says so in ``notes`` rather than only here.

The compression *rate* is the headline number, not the norm. The same work
found the absolute norm at the transition essentially uninformative (Spearman
rho 0.06) while the rate of compression predicted where the transition fell;
the norm ratio at the transition scattered around a median of 0.42 with an IQR
of 0.31-0.54, which is where the default ``ratio_band`` comes from. Reporting
the norm as the headline would be reporting the number that did not work.

Plain dicts in, a dataclass out: no torch, nothing from the rest of the
package, and no knowledge of how the trace is stored. It is JSON lines on
disk today; reading those lines belongs to the caller, not here.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

import numpy as np

logger = logging.getLogger(__name__)

#: Relative drop in ``val_selection`` between two consecutive validation
#: passes that counts as the transition rather than as noise. Blunt on
#: purpose: a voxel-regression selection metric wanders by a few percent from
#: epoch to epoch, while the event being looked for is a cliff.
TRANSITION_IMPROVEMENT = 0.10

#: Attached to every report that carries a ``projected_transition_step``. The
#: projection is the one number here that claims something about the future,
#: and it does so by transplanting a band measured on modular arithmetic onto
#: dense regression — it never travels without this sentence.
EXTRAPOLATION_NOTE = (
    "projected_transition_step is a linear extrapolation of the current "
    "compression rate in log-norm space to the top of the {low:.2f}-{high:.2f} "
    "norm-ratio band. That band comes from modular-arithmetic classification "
    "(arXiv:2609.10657), a different task family; nothing has shown it "
    "transfers to voxel regression. Treat it as a hypothesis to test, not as "
    "a schedule."
)


class Regime(StrEnum):
    """What the trace says the run is doing.

    The values are wire names: they end up in reports and CLI output, so they
    are stable and not derived from the member names at call sites.
    """

    INSUFFICIENT_DATA = "insufficient_data"
    UNREGULARISED = "unregularised"
    FITTING = "fitting"
    MEMORISING = "memorising"
    COMPRESSING = "compressing"
    TRANSITION = "transition"
    GENERALISED = "generalised"
    UNDERFITTING = "underfitting"


@dataclass(frozen=True)
class GrokkingTrace:
    """A run's per-epoch record, reduced to the columns a diagnosis reads.

    ``phase`` and ``lr`` are in the written record but not here: they explain
    a trace, they do not classify it. ``weight_decay`` and ``optimizer`` are
    per-record on disk but scalar here — see :meth:`from_records`.
    """

    steps: list[int]
    train_loss: list[float]
    weight_norm: list[float]
    val_selection: list[float | None]
    train_val_gap: list[float | None]
    weight_decay: float
    optimizer: str

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> GrokkingTrace:
        """Build a trace from the per-epoch mappings, dropping unusable rows.

        A row whose ``step``, ``train_loss`` or ``weight_norm`` is missing or
        non-finite is dropped outright: it cannot take part in a running
        minimum or a least-squares fit, and keeping it would poison both. A
        non-finite ``val_selection`` is *not* a broken row — the trainer
        writes ``+inf`` deliberately for a diverged validation pass so it
        loses every comparison — so it is kept as ``None``, meaning "no usable
        value", exactly like a skipped validation epoch.

        Row order is taken as written, never sorted. A resumed or fine-tuned
        run restarts its step counter, and sorting would interleave two phases
        into one impossible curve.

        ``weight_decay`` and ``optimizer`` are read from the last row that
        carries them, because that is the regularisation the tail of the trace
        — the part every diagnostic here looks at — was trained under.
        """
        steps: list[int] = []
        train_loss: list[float] = []
        weight_norm: list[float] = []
        val_selection: list[float | None] = []
        train_val_gap: list[float | None] = []
        weight_decay = 0.0
        optimizer = ""
        dropped = 0

        for record in records:
            step = _finite(record.get("step"))
            loss = _finite(record.get("train_loss"))
            norm = _finite(record.get("weight_norm"))
            if step is None or loss is None or norm is None:
                dropped += 1
                continue
            steps.append(int(step))
            train_loss.append(loss)
            weight_norm.append(norm)
            val_selection.append(_finite(record.get("val_selection")))
            train_val_gap.append(_finite(record.get("train_val_gap")))
            decay = _finite(record.get("weight_decay"))
            if decay is not None:
                weight_decay = decay
            name = record.get("optimizer")
            if isinstance(name, str):
                optimizer = name

        if dropped:
            logger.warning(
                "Dropped %d grokking-trace row(s) with a missing or "
                "non-finite step/train_loss/weight_norm",
                dropped,
            )
        return cls(
            steps=steps,
            train_loss=train_loss,
            weight_norm=weight_norm,
            val_selection=val_selection,
            train_val_gap=train_val_gap,
            weight_decay=weight_decay,
            optimizer=optimizer,
        )


@dataclass(frozen=True)
class GrokkingReport:
    """The diagnosis: one regime, one sentence, and the numbers behind them."""

    regime: Regime
    headline: str
    memorization_step: int | None
    norm_ratio: float | None
    compression_rate: float | None
    projected_transition_step: int | None
    detected_transition_step: int | None
    notes: list[str]


@dataclass(frozen=True, slots=True)
class _Signals:
    """Everything the decision function is allowed to look at.

    Pulling the measurements out of the classification is what keeps the rules
    below readable as rules: each one is a sentence about the run, not a slice
    of arithmetic.
    """

    weight_decay: float
    plateau: bool
    norm_ratio: float | None
    compression_rate: float | None
    #: |rate| at or below this is "flat". Derived from ``plateau_tol`` and
    #: ``window`` rather than being a magic number: it is the rate at which
    #: the norm would move by the caller's own tolerance across one window.
    flat_epsilon: float
    loss_rising: bool
    gap_widening: bool
    val_improving: bool
    val_settled: bool
    band: tuple[float, float]

    @property
    def compressing(self) -> bool:
        return self.compression_rate is not None and (
            self.compression_rate > self.flat_epsilon
        )

    @property
    def flat(self) -> bool:
        return self.compression_rate is not None and (
            abs(self.compression_rate) <= self.flat_epsilon
        )

    @property
    def in_band(self) -> bool:
        low, high = self.band
        return self.norm_ratio is not None and low <= self.norm_ratio <= high

    @property
    def past_band(self) -> bool:
        low, _ = self.band
        return self.norm_ratio is not None and self.norm_ratio < low


def _is_unregularised(signals: _Signals) -> bool:
    return signals.weight_decay <= 0.0


def _is_underfitting(signals: _Signals) -> bool:
    return signals.compressing and signals.loss_rising


def _is_fitting(signals: _Signals) -> bool:
    return not signals.plateau


def _is_generalised(signals: _Signals) -> bool:
    return signals.past_band and signals.val_improving and signals.val_settled


def _is_transition(signals: _Signals) -> bool:
    return signals.in_band and signals.val_improving


def _is_memorising(signals: _Signals) -> bool:
    return signals.flat


def _is_compressing(signals: _Signals) -> bool:
    return signals.compressing


#: The decision function, as an ordered list of rules. Order is the whole
#: design, so it is written once here rather than as nested ifs:
#:
#: * UNREGULARISED first — with nothing pulling the norm down, no later rule
#:   is describing the phenomenon it is named after.
#: * UNDERFITTING before FITTING and COMPRESSING — a norm falling while the
#:   loss climbs is decay overwhelming the fit, and it does not reach a
#:   plateau, so a plateau test would file it as FITTING forever.
#: * GENERALISED and TRANSITION before MEMORISING — a settled run's norm is
#:   flat too, and flatness alone must not outrank evidence from validation.
#: * COMPRESSING last: it is the residue, the plateau with a falling norm and
#:   nothing yet visible in validation.
_RULES: tuple[tuple[Callable[[_Signals], bool], Regime], ...] = (
    (_is_unregularised, Regime.UNREGULARISED),
    (_is_underfitting, Regime.UNDERFITTING),
    (_is_fitting, Regime.FITTING),
    (_is_generalised, Regime.GENERALISED),
    (_is_transition, Regime.TRANSITION),
    (_is_memorising, Regime.MEMORISING),
    (_is_compressing, Regime.COMPRESSING),
)


def _classify(signals: _Signals) -> Regime:
    for matches, regime in _RULES:
        if matches(signals):
            return regime
    # Plateaued with a norm that is neither flat nor falling (it is growing,
    # or unreadable). That is memorisation with no compression under way; the
    # headline says which of the two it is.
    return Regime.MEMORISING


def _fmt_ratio(ratio: float | None) -> str:
    return "unknown" if ratio is None else f"{ratio:.2f}"


def _headline_unregularised(signals: _Signals) -> str:
    return (
        f"weight_decay is {signals.weight_decay:g}: nothing is compressing the "
        "weights, so the delayed transition these diagnostics look for is not "
        "expected here, whatever the rest of the trace does."
    )


def _headline_fitting(_: _Signals) -> str:
    return (
        "Training loss is still improving, so there is no memorisation "
        "plateau yet and every number keyed to it is undefined."
    )


def _headline_memorising(signals: _Signals) -> str:
    rate = signals.compression_rate
    if rate is None:
        return (
            "Training loss has plateaued, but the weight norm is unusable "
            "(zero, or too short of positive values to fit), so no compression "
            "can be read."
        )
    if rate < -signals.flat_epsilon:
        return (
            "Training loss has plateaued while the weight norm grows at "
            f"{-rate:.2e}/step: memorisation with no compression under way."
        )
    return (
        "Training loss has plateaued and the weight norm is flat "
        f"({rate:+.2e}/step): a stable fixed point, not compression."
    )


def _headline_compressing(signals: _Signals) -> str:
    rate = signals.compression_rate or 0.0
    return (
        f"Training loss has plateaued while the weight norm falls at "
        f"{rate:.2e}/step (ratio {_fmt_ratio(signals.norm_ratio)}): "
        "compression, and the rate is the number to watch."
    )


def _headline_transition(signals: _Signals) -> str:
    low, high = signals.band
    return (
        f"Norm ratio {_fmt_ratio(signals.norm_ratio)} is inside the "
        f"{low:.2f}-{high:.2f} band and val_selection is still improving: if a "
        "transition happens in this run, it is happening now."
    )


def _headline_generalised(signals: _Signals) -> str:
    return (
        f"Norm ratio {_fmt_ratio(signals.norm_ratio)} is past the band and "
        "val_selection has improved and settled: generalisation, by the "
        "regression analogue of the paper's test-accuracy criterion."
    )


def _headline_underfitting(_: _Signals) -> str:
    return (
        "The weight norm is falling and the training loss is rising with it: "
        "the decay is too strong. A shrinking norm alone cannot tell this "
        "from compression; the loss is what separates them."
    )


_HEADLINES: dict[Regime, Callable[[_Signals], str]] = {
    Regime.UNREGULARISED: _headline_unregularised,
    Regime.FITTING: _headline_fitting,
    Regime.MEMORISING: _headline_memorising,
    Regime.COMPRESSING: _headline_compressing,
    Regime.TRANSITION: _headline_transition,
    Regime.GENERALISED: _headline_generalised,
    Regime.UNDERFITTING: _headline_underfitting,
}


def _finite(value: object) -> float | None:
    """Coerce to a finite float, or ``None`` for anything unusable."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _within(value: float, baseline: float, tol: float) -> bool:
    """True when ``value`` is within ``tol`` *relative* to ``baseline``."""
    return abs(value - baseline) <= tol * abs(baseline)


def _plateau_onset(losses: Sequence[float], *, window: int, tol: float) -> int | None:
    """Index of the first step from which the loss neither improves nor rises.

    The band is two-sided on purpose. Read one-sidedly — "stays below
    (1 + tol) times the running minimum" — a monotonically falling loss
    satisfies the condition at step 0, because such a loss *is* its own
    running minimum at every step, and the plateau onset would be reported
    before any plateau exists. Both edges of the band are therefore checked
    against the minimum reached at the candidate step: no material further
    improvement, and no material rise.

    The plateau must also still be running ``window`` steps later, which is
    the same window the compression rate is fitted over. Without that, the
    last few steps of any trace qualify trivially — whatever remains after
    them is too short to contradict.
    """
    n = len(losses)
    if n < window:
        return None
    baseline = math.inf
    for index in range(n - window + 1):
        baseline = min(baseline, losses[index])
        if all(_within(value, baseline, tol) for value in losses[index:]):
            return index
    return None


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Least-squares slope of ``ys`` against ``xs``, or None if degenerate."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    centred = x - x.mean()
    spread = float((centred * centred).sum())
    if spread <= 0.0:
        return None
    return float((centred * (y - y.mean())).sum() / spread)


def _compression_rate(
    steps: Sequence[int], norms: Sequence[float], window: int
) -> float | None:
    """``-d ln||w|| / d step`` over the trailing window. Positive = shrinking.

    Fitted against the *step* axis rather than against position in the list,
    so a trace with gaps (a crashed-and-resumed run, validation-only rows) is
    still a rate per step and not a rate per surviving row. Steps whose norm
    is non-positive are dropped: ``ln`` has nothing to say about them.
    """
    xs: list[float] = []
    ys: list[float] = []
    for step, norm in zip(steps[-window:], norms[-window:], strict=True):
        if norm > 0.0:
            xs.append(float(step))
            ys.append(-math.log(norm))
    if len(xs) < 2:
        return None
    return _slope(xs, ys)


def _norm_ratio(norms: Sequence[float], mem_index: int | None) -> float | None:
    """``||w(t)|| / ||w(T_mem)||``; undefined before T_mem or at a zero norm."""
    if mem_index is None:
        return None
    reference = norms[mem_index]
    if reference <= 0.0:
        return None
    return norms[-1] / reference


def _trend(values: Sequence[float]) -> float | None:
    """Relative change between the first and second half of ``values``.

    Halves rather than a slope: the answer has to be comparable against
    ``plateau_tol``, which is a relative size, and a slope is not.
    """
    if len(values) < 2:
        return None
    half = len(values) // 2
    head = float(np.mean(values[:half]))
    tail = float(np.mean(values[half:]))
    if head == 0.0:
        return None
    return (tail - head) / abs(head)


def _finite_points(
    steps: Sequence[int], values: Sequence[float | None], *, since: int | None = None
) -> list[tuple[int, float]]:
    """(step, value) pairs that carry a usable value, optionally from an index.

    Most entries are ``None``: validation runs every N epochs, and a diverged
    pass arrives as ``None`` too (see :meth:`GrokkingTrace.from_records`).
    """
    start = 0 if since is None else since
    return [
        (steps[i], value)
        for i, value in enumerate(values)
        if i >= start and value is not None
    ]


def _detected_transition_step(
    points: Sequence[tuple[int, float]],
) -> int | None:
    """Step of the largest relative improvement, if it clears the threshold.

    ``val_selection`` is the smoothed selection metric: lower is better, and
    the trainer maps a diverged pass to ``+inf`` so it can never win. An
    improvement is therefore a *drop*, and the step reported is the one that
    realises it, not the one before it.
    """
    best_step: int | None = None
    best_gain = TRANSITION_IMPROVEMENT
    for (_, before), (step, after) in pairwise(points):
        if before == 0.0:
            continue
        gain = (before - after) / abs(before)
        if gain > best_gain:
            best_gain, best_step = gain, step
    return best_step


def _projected_transition_step(
    last_step: int, ratio: float | None, rate: float | None, high: float
) -> int | None:
    """Step at which the ratio would reach the top of the band at this rate.

    ``None`` when nothing is compressing (there is no trend to extend) and
    also once the band has been reached, where the extrapolation would point
    into the past — the question it answers is "how much longer", and the
    answer there is "no longer".
    """
    if ratio is None or rate is None or rate <= 0.0 or ratio <= high:
        return None
    remaining = math.log(ratio / high) / rate
    if not math.isfinite(remaining):
        return None
    return last_step + math.ceil(remaining)


def _signals(
    trace: GrokkingTrace,
    *,
    mem_index: int | None,
    window: int,
    plateau_tol: float,
    ratio_band: tuple[float, float],
) -> _Signals:
    val_points = _finite_points(trace.steps, trace.val_selection, since=mem_index)
    val_values = [value for _, value in val_points]
    val_trend = _trend(val_values)
    gap_since = max(0, len(trace.steps) - window)
    gap_trend = _trend(
        [
            value
            for _, value in _finite_points(
                trace.steps, trace.train_val_gap, since=gap_since
            )
        ]
    )
    loss_trend = _trend(trace.train_loss[-window:])
    return _Signals(
        weight_decay=trace.weight_decay,
        plateau=mem_index is not None,
        norm_ratio=_norm_ratio(trace.weight_norm, mem_index),
        compression_rate=_compression_rate(trace.steps, trace.weight_norm, window),
        flat_epsilon=plateau_tol / window,
        loss_rising=loss_trend is not None and loss_trend > plateau_tol,
        gap_widening=gap_trend is not None and gap_trend > plateau_tol,
        val_improving=val_trend is not None and val_trend < -plateau_tol,
        val_settled=_is_settled(val_values, plateau_tol),
        band=ratio_band,
    )


def _is_settled(values: Sequence[float], tol: float) -> bool:
    """True when the last few validation passes agree with each other.

    Two points can only say "not worse"; three are the minimum that can say
    "no longer moving", which is what generalisation having *finished* means.
    """
    tail = values[-3:]
    if len(tail) < 3:
        return False
    return all(_within(value, tail[0], tol) for value in tail)


def _notes(
    trace: GrokkingTrace,
    signals: _Signals,
    *,
    regime: Regime,
    projected: int | None,
    val_points: int,
) -> list[str]:
    notes: list[str] = []
    low, high = signals.band
    if projected is not None:
        notes.append(EXTRAPOLATION_NOTE.format(low=low, high=high))
    if signals.plateau and signals.norm_ratio is None:
        notes.append(
            "weight_norm is zero or non-positive at the memorisation step, so "
            "the norm ratio and everything keyed to it are undefined."
        )
    if signals.plateau and val_points < 2:
        notes.append(
            f"Only {val_points} usable val_selection value(s) after the "
            "memorisation step; a transition cannot be detected from fewer "
            "than two, so detected_transition_step stays None."
        )
    if trace.optimizer.lower() == "adam" and trace.weight_decay > 0.0:
        notes.append(
            "optimizer 'adam' applies coupled L2, not decoupled weight decay: "
            "the effective decay differs per parameter, so this norm "
            "trajectory is not comparable to published AdamW results."
        )
    if regime is Regime.COMPRESSING and signals.gap_widening:
        notes.append(
            "The train/val gap is widening while the norm falls, which is not "
            "what compression toward generalisation looks like."
        )
    return notes


def analyse(
    trace: GrokkingTrace,
    *,
    window: int = 20,
    plateau_tol: float = 0.02,
    ratio_band: tuple[float, float] = (0.3, 0.5),
) -> GrokkingReport:
    """Diagnose the regime a trace is in, and project where it is heading.

    ``window`` is both the trailing span the compression rate is fitted over
    and the minimum length of a plateau; ``plateau_tol`` is the relative band
    within which a loss counts as no longer moving, and doubles as the noise
    floor for the validation and gap trends. ``ratio_band`` is the norm-ratio
    range the paper's transitions fell in, and the projection targets its top.

    Raises ``ValueError`` on a window or band that cannot be fitted, rather
    than returning a confident-looking report built from one point.
    """
    if window < 2:
        msg = f"window must be at least 2 to fit a rate; got {window}"
        raise ValueError(msg)
    low, high = ratio_band
    if not 0.0 < low <= high:
        msg = f"ratio_band must satisfy 0 < low <= high; got {ratio_band!r}"
        raise ValueError(msg)

    count = len(trace.steps)
    if count < window:
        return GrokkingReport(
            regime=Regime.INSUFFICIENT_DATA,
            headline=(
                f"{count} usable step(s) recorded; {window} are needed before "
                "the weight-norm trajectory says anything at all."
            ),
            memorization_step=None,
            norm_ratio=None,
            compression_rate=None,
            projected_transition_step=None,
            detected_transition_step=None,
            notes=[],
        )

    mem_index = _plateau_onset(trace.train_loss, window=window, tol=plateau_tol)
    signals = _signals(
        trace,
        mem_index=mem_index,
        window=window,
        plateau_tol=plateau_tol,
        ratio_band=ratio_band,
    )
    regime = _classify(signals)
    projected = _projected_transition_step(
        trace.steps[-1], signals.norm_ratio, signals.compression_rate, high
    )
    val_points = _finite_points(trace.steps, trace.val_selection, since=mem_index)
    return GrokkingReport(
        regime=regime,
        headline=_HEADLINES[regime](signals),
        memorization_step=None if mem_index is None else trace.steps[mem_index],
        norm_ratio=signals.norm_ratio,
        compression_rate=signals.compression_rate,
        projected_transition_step=projected,
        detected_transition_step=_detected_transition_step(val_points),
        notes=_notes(
            trace,
            signals,
            regime=regime,
            projected=projected,
            val_points=len(val_points),
        ),
    )
