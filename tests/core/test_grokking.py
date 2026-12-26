"""``core.grokking`` names the regime a trace is in, and says what it cannot know.

The classification is the point: a plateaued loss with a shrinking norm is
either compression on the way to a delayed transition or a run being decayed
into underfitting, and only the loss read alongside the norm tells them apart.
These pin that distinction, the analogue definitions the numbers rest on, and
the refusal to project a transition that nothing supports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest


def _descent(steps: int, level: float) -> list[float]:
    """A loss halving its way down to ``level``, i.e. still improving."""
    return [level * 2.0 ** (steps - k) for k in range(steps)]


def _plateau_loss(
    *, descent: int = 10, hold: int = 30, level: float = 0.1
) -> list[float]:
    """A loss that improves, then stops: T_mem sits at index ``descent``."""
    return _descent(descent, level) + [level] * hold


def _decaying_norm(
    count: int, *, start: float = 100.0, rate: float = 0.01
) -> list[float]:
    """A weight norm compressing at a constant ``rate`` per record."""
    return [start * math.exp(-rate * k) for k in range(count)]


def _records(
    train_loss: Sequence[float],
    weight_norm: Sequence[float],
    *,
    val_selection: Sequence[float | None] | None = None,
    train_val_gap: Sequence[float | None] | None = None,
    weight_decay: float = 0.1,
    optimizer: str = "adamw",
    stride: int = 1,
) -> list[dict[str, Any]]:
    """The per-epoch JSON objects the trainer writes, one per epoch."""
    none: list[float | None] = [None] * len(train_loss)
    val = list(val_selection) if val_selection is not None else none
    gap = list(train_val_gap) if train_val_gap is not None else none
    return [
        {
            "step": index * stride,
            "phase": "pretrain",
            "train_loss": loss,
            "weight_norm": norm,
            "val_selection": val[index],
            "train_val_gap": gap[index],
            "lr": 1e-3,
            "weight_decay": weight_decay,
            "optimizer": optimizer,
        }
        for index, (loss, norm) in enumerate(zip(train_loss, weight_norm, strict=True))
    ]


def _every_fifth(
    values: Sequence[float], *, start: int, length: int
) -> list[float | None]:
    """Validation runs every five epochs; every other entry is ``None``."""
    sparse: list[float | None] = [None] * length
    for offset, value in enumerate(values):
        sparse[start + offset * 5] = value
    return sparse


class TestFromRecords:
    def test_columns_are_read_straight_through(self) -> None:
        """The dataclass is the trace, transposed: nothing is reordered."""
        from spectro_nn.core.grokking import GrokkingTrace

        trace = GrokkingTrace.from_records(
            _records([1.0, 0.5], [10.0, 9.0], val_selection=[None, 0.4])
        )

        assert trace.steps == [0, 1]
        assert trace.train_loss == [1.0, 0.5]
        assert trace.weight_norm == [10.0, 9.0]
        assert trace.val_selection == [None, 0.4]
        assert trace.train_val_gap == [None, None]
        assert trace.weight_decay == 0.1
        assert trace.optimizer == "adamw"

    def test_empty_input_gives_an_empty_trace(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace

        trace = GrokkingTrace.from_records([])

        assert trace.steps == []
        assert trace.weight_decay == 0.0
        assert trace.optimizer == ""

    def test_rows_are_not_sorted_by_step(self) -> None:
        """A resumed run restarts the counter; sorting would fuse two phases."""
        from spectro_nn.core.grokking import GrokkingTrace

        records = _records([1.0, 0.9], [10.0, 9.0])
        records += _records([0.8, 0.7], [8.0, 7.0])

        assert GrokkingTrace.from_records(records).steps == [0, 1, 0, 1]

    def test_the_last_row_owns_the_regularisation(self) -> None:
        """Fine-tuning appends with its own decay; the tail is what is read."""
        from spectro_nn.core.grokking import GrokkingTrace

        records = _records([1.0], [10.0], weight_decay=0.0, optimizer="adam")
        records += _records([0.9], [9.0], weight_decay=0.5, optimizer="adamw")

        trace = GrokkingTrace.from_records(records)

        assert trace.weight_decay == 0.5
        assert trace.optimizer == "adamw"

    def test_non_finite_loss_or_norm_drops_the_whole_row(self) -> None:
        """A NaN row cannot enter a running minimum or a least-squares fit."""
        from spectro_nn.core.grokking import GrokkingTrace

        records = _records([1.0, math.nan, 0.8, 0.7], [10.0, 9.0, math.inf, 7.0])

        trace = GrokkingTrace.from_records(records)

        assert trace.steps == [0, 3]
        assert trace.train_loss == [1.0, 0.7]
        assert trace.weight_norm == [10.0, 7.0]

    def test_a_missing_key_drops_the_row_rather_than_guessing(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace

        records = _records([1.0, 0.9], [10.0, 9.0])
        del records[0]["weight_norm"]

        assert GrokkingTrace.from_records(records).steps == [1]

    def test_dropped_rows_are_reported(self, caplog: pytest.LogCaptureFixture) -> None:
        """A silently shortened trace would shift every step-based answer."""
        from spectro_nn.core.grokking import GrokkingTrace

        with caplog.at_level("WARNING"):
            trace = GrokkingTrace.from_records(_records([math.nan], [1.0]))

        assert trace.steps == []
        assert "Dropped 1" in caplog.text

    def test_infinite_val_selection_becomes_none_not_a_dropped_row(self) -> None:
        """The trainer writes +inf for a diverged pass; that is a real epoch."""
        from spectro_nn.core.grokking import GrokkingTrace

        trace = GrokkingTrace.from_records(
            _records([1.0, 0.9], [10.0, 9.0], val_selection=[math.inf, 0.4])
        )

        assert trace.steps == [0, 1]
        assert trace.val_selection == [None, 0.4]


class TestRegimeClassification:
    def test_unregularised_run_says_so_before_anything_else(self) -> None:
        """weight_decay=0 is every existing run here; nothing compresses."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40), weight_decay=0.0)
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.UNREGULARISED
        assert "weight_decay" in report.headline
        assert "not expected" in report.headline

    def test_falling_loss_is_fitting_and_has_no_memorization_step(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(_records(_descent(30, 0.1), [100.0] * 30))
        report = analyse(trace, window=10)

        assert report.regime is Regime.FITTING
        assert report.memorization_step is None
        assert report.norm_ratio is None

    def test_plateau_with_a_flat_norm_is_memorising(self) -> None:
        """A stable fixed point: nothing is moving, so nothing is coming."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(_records(_plateau_loss(), [100.0] * 40))
        report = analyse(trace, window=10)

        assert report.regime is Regime.MEMORISING
        assert report.memorization_step == 10
        assert report.norm_ratio == 1.0
        assert report.compression_rate == 0.0
        assert "fixed point" in report.headline

    def test_plateau_with_a_falling_norm_is_compressing(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=0.01))
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.COMPRESSING
        assert report.compression_rate == pytest.approx(0.01)
        # 29 steps of compression separate T_mem (step 10) from the tail.
        assert report.norm_ratio == pytest.approx(math.exp(-0.29), rel=1e-6)

    def test_norm_ratio_in_band_with_improving_validation_is_the_transition(
        self,
    ) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        rate = -math.log(0.4) / 30.0
        trace = GrokkingTrace.from_records(
            _records(
                _plateau_loss(),
                _decaying_norm(40, rate=rate),
                val_selection=_every_fifth(
                    [1.0, 0.95, 0.9, 0.7, 0.5, 0.4], start=10, length=40
                ),
            )
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.TRANSITION
        assert report.norm_ratio is not None
        assert 0.3 <= report.norm_ratio <= 0.5

    def test_past_the_band_with_settled_validation_is_generalised(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        rate = -math.log(0.2) / 30.0
        trace = GrokkingTrace.from_records(
            _records(
                _plateau_loss(),
                _decaying_norm(40, rate=rate),
                val_selection=_every_fifth(
                    [1.0, 0.95, 0.6, 0.30, 0.30, 0.30], start=10, length=40
                ),
            )
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.GENERALISED
        assert report.detected_transition_step == 25

    def test_a_falling_norm_that_takes_the_loss_with_it_is_underfitting(self) -> None:
        """The whole reason the loss is carried next to the norm."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        rising = [0.1 * 1.1**k for k in range(1, 16)]
        trace = GrokkingTrace.from_records(
            _records(
                _plateau_loss(descent=10, hold=15) + rising,
                _decaying_norm(40, rate=0.05),
            )
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.UNDERFITTING
        assert "decay is too strong" in report.headline

    def test_a_growing_norm_after_the_plateau_is_still_memorising(self) -> None:
        """No compression force won the epoch, so no transition is approached."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=-0.01))
        )
        report = analyse(trace, window=10)

        assert report.regime is Regime.MEMORISING
        assert "grows" in report.headline
        assert report.projected_transition_step is None


class TestMemorizationStep:
    def test_the_plateau_onset_is_reported_as_a_step_not_an_index(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), [100.0] * 40, stride=5)
        )

        assert analyse(trace, window=10).memorization_step == 50

    def test_a_monotonically_falling_loss_never_declares_a_plateau(self) -> None:
        """The two-sided band exists for exactly this case."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(_records(_descent(40, 1e-6), [100.0] * 40))

        assert analyse(trace, window=10).memorization_step is None

    def test_a_plateau_shorter_than_the_window_does_not_count(self) -> None:
        """Whatever follows a late plateau is too short to contradict it."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(descent=36, hold=4), [100.0] * 40)
        )

        assert analyse(trace, window=10).memorization_step is None

    def test_noise_inside_the_tolerance_does_not_delay_it(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        wobble = [0.1 * (1.0 + 0.01 * (-1) ** k) for k in range(30)]
        trace = GrokkingTrace.from_records(
            _records(_descent(10, 0.1) + wobble, [100.0] * 40)
        )

        assert analyse(trace, window=10, plateau_tol=0.05).memorization_step == 10


class TestProjection:
    def test_no_projection_without_compression(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(_records(_plateau_loss(), [100.0] * 40))
        report = analyse(trace, window=10)

        assert report.compression_rate == 0.0
        assert report.projected_transition_step is None

    def test_projection_lands_ahead_of_the_last_step(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=0.01))
        )
        report = analyse(trace, window=10)

        assert report.norm_ratio is not None
        expected = 39 + math.ceil(math.log(report.norm_ratio / 0.5) / 0.01)
        assert report.projected_transition_step == pytest.approx(expected)
        assert report.projected_transition_step > trace.steps[-1]

    def test_a_projection_never_travels_without_its_caveat(self) -> None:
        """It transplants a band from another task family; say so every time."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=0.01))
        )
        report = analyse(trace, window=10)

        assert report.projected_transition_step is not None
        assert any("extrapolat" in note for note in report.notes)
        assert any("2609.10657" in note for note in report.notes)

    def test_no_projection_once_the_band_is_reached(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        rate = -math.log(0.4) / 30.0
        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=rate))
        )
        report = analyse(trace, window=10)

        assert report.projected_transition_step is None
        assert not any("extrapolat" in note for note in report.notes)

    def test_the_rate_is_per_step_not_per_record(self) -> None:
        """Non-contiguous steps: a gap in the trace is not a gap in training."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40, rate=0.005), stride=5)
        )
        report = analyse(trace, window=10)

        # 0.005 per five-step record is 0.001 per step, not 0.005.
        assert report.compression_rate == pytest.approx(0.001)
        assert report.projected_transition_step is not None
        assert report.projected_transition_step > trace.steps[-1] == 195


class TestDetectedTransition:
    def test_the_largest_clear_validation_improvement_wins(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(
                _plateau_loss(),
                _decaying_norm(40),
                val_selection=_every_fifth(
                    [1.0, 0.95, 0.90, 0.30, 0.29, 0.29], start=10, length=40
                ),
            )
        )

        assert analyse(trace, window=10).detected_transition_step == 25

    def test_drift_below_the_threshold_is_not_a_transition(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        drift = [1.0 - 0.02 * k for k in range(6)]
        trace = GrokkingTrace.from_records(
            _records(
                _plateau_loss(),
                _decaying_norm(40),
                val_selection=_every_fifth(drift, start=10, length=40),
            )
        )

        assert analyse(trace, window=10).detected_transition_step is None

    def test_improvements_before_the_plateau_are_ignored(self) -> None:
        """T_mem is the origin: a cliff during fitting is just fitting."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        early: list[float | None] = [None] * 40
        early[0], early[5] = 10.0, 1.0
        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40), val_selection=early)
        )

        assert analyse(trace, window=10).detected_transition_step is None

    def test_an_all_none_validation_column_is_not_an_error(self) -> None:
        """Validation runs every N epochs; most entries are None by design."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40))
        )
        report = analyse(trace, window=10)

        assert report.detected_transition_step is None
        assert report.regime is Regime.COMPRESSING
        assert any("val_selection" in note for note in report.notes)


class TestEdgeCases:
    def test_a_trace_shorter_than_the_window_is_refused(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(_records([1.0] * 5, [10.0] * 5))
        report = analyse(trace)

        assert report.regime is Regime.INSUFFICIENT_DATA
        assert report.memorization_step is None
        assert report.compression_rate is None
        assert report.projected_transition_step is None

    def test_a_single_step_trace_is_refused(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(_records([1.0], [10.0]))

        assert analyse(trace, window=2).regime is Regime.INSUFFICIENT_DATA

    def test_an_empty_trace_is_refused(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        assert (
            analyse(GrokkingTrace.from_records([]), window=2).regime
            is Regime.INSUFFICIENT_DATA
        )

    def test_a_zero_weight_norm_leaves_the_norm_numbers_undefined(self) -> None:
        """ln(0) is not a rate; the loss still classifies, the norm does not."""
        from spectro_nn.core.grokking import GrokkingTrace, Regime, analyse

        trace = GrokkingTrace.from_records(_records(_plateau_loss(), [0.0] * 40))
        report = analyse(trace, window=10)

        assert report.compression_rate is None
        assert report.norm_ratio is None
        assert report.projected_transition_step is None
        assert report.regime is Regime.MEMORISING
        assert any("weight_norm is zero" in note for note in report.notes)

    def test_a_zero_norm_at_the_memorization_step_undefines_the_ratio(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        norms = [100.0] * 10 + [0.0] + [50.0] * 29
        trace = GrokkingTrace.from_records(_records(_plateau_loss(), norms))
        report = analyse(trace, window=10)

        assert report.memorization_step == 10
        assert report.norm_ratio is None

    def test_a_window_too_small_to_fit_is_rejected(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(_records([1.0] * 5, [10.0] * 5))

        with pytest.raises(ValueError, match="window must be at least 2"):
            analyse(trace, window=1)

    def test_an_impossible_band_is_rejected(self) -> None:
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(_records([1.0] * 5, [10.0] * 5))

        with pytest.raises(ValueError, match="ratio_band"):
            analyse(trace, ratio_band=(0.5, 0.3))

    def test_coupled_l2_is_called_out_in_the_notes(self) -> None:
        """An 'adam' + decay trace has a norm trajectory nobody can compare."""
        from spectro_nn.core.grokking import GrokkingTrace, analyse

        trace = GrokkingTrace.from_records(
            _records(_plateau_loss(), _decaying_norm(40), optimizer="adam")
        )
        report = analyse(trace, window=10)

        assert any("coupled L2" in note for note in report.notes)


class TestWireNames:
    def test_regime_values_are_stable_strings(self) -> None:
        """They land in reports and CLI output; renaming a member must not move them."""
        from spectro_nn.core.grokking import Regime

        assert {regime.value for regime in Regime} == {
            "insufficient_data",
            "unregularised",
            "fitting",
            "memorising",
            "compressing",
            "transition",
            "generalised",
            "underfitting",
        }
        assert Regime.COMPRESSING == "compressing"
