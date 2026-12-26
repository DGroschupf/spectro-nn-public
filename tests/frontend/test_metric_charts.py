"""Figure builders for the Compare page's per-patient views.

The figures themselves are Plotly objects, so these tests check the decisions
that go *into* them — sign normalization, ordering, which rows are included —
rather than pixel output.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd
import pytest

from spectro_ui.components import metric_charts as charts
from spectro_ui.services import colors
from spectro_ui.services import metric_catalog as mc


def _row(
    run: str,
    patient: str,
    organ: str,
    metric: str,
    value: float,
    source: str = "output",
) -> dict[str, object]:
    return {
        "run": run,
        "patient_id": patient,
        "organ": organ,
        "metric": metric,
        "value": value,
        "source": source,
        "series": f"{run} ({'pred' if source == 'output' else 'input'})",
    }


@pytest.fixture
def cohort() -> pd.DataFrame:
    """Four patients, one run, kidney RC and body NMAE, input and prediction.

    ``pat004`` is the case the model made worse — the one a cohort mean hides
    and every view here is meant to surface.
    """
    rows: list[dict[str, object]] = []
    predicted_rc = {"pat001": 0.98, "pat002": 1.02, "pat003": 0.95, "pat004": 1.40}
    input_rc = {"pat001": 0.70, "pat002": 0.72, "pat003": 0.68, "pat004": 1.05}
    for patient, value in predicted_rc.items():
        rows.append(_row("runA", patient, "kidney", "rc_lesionmap", value))
        rows.append(
            _row("runA", patient, "kidney", "rc_lesionmap", input_rc[patient], "input")
        )
        rows.append(_row("runA", patient, "body", "nmae", 0.10))
        rows.append(_row("runA", patient, "body", "nmae", 0.25, "input"))
    return pd.DataFrame(rows)


class TestGainFrame:
    def test_gain_is_positive_when_the_model_moved_toward_the_ideal(
        self, cohort: pd.DataFrame
    ) -> None:
        gains = charts.gain_frame(cohort)
        kidney = gains[gains["organ"] == "kidney"].set_index("patient_id")

        assert kidney.loc["pat001", "gain"] == pytest.approx(0.28)

    def test_overshooting_the_ideal_reads_as_a_regression(
        self, cohort: pd.DataFrame
    ) -> None:
        """pat004 went 1.05 → 1.40: the raw value rose, the patient got worse."""
        gains = charts.gain_frame(cohort)
        kidney = gains[gains["organ"] == "kidney"].set_index("patient_id")

        assert kidney.loc["pat004", "gain"] == pytest.approx(-0.35)

    def test_lower_is_better_metrics_share_the_same_positive_axis(
        self, cohort: pd.DataFrame
    ) -> None:
        """NMAE fell 0.25 → 0.10, so its gain must be positive like the RC one."""
        gains = charts.gain_frame(cohort)
        body = gains[gains["organ"] == "body"]

        assert (body["gain"] > 0).all()

    def test_a_frame_without_the_expected_columns_returns_empty(self) -> None:
        assert charts.gain_frame(pd.DataFrame({"nope": [1]})).empty

    def test_empty_input_returns_empty(self) -> None:
        assert charts.gain_frame(pd.DataFrame()).empty


class TestPairedFrame:
    def test_pairs_one_row_per_patient(self, cohort: pd.DataFrame) -> None:
        paired = charts.paired_frame(cohort, "rc_lesionmap", "kidney", "runA")

        assert len(paired) == 4
        assert list(paired.columns) == ["patient_id", "input", "output", "gain"]

    def test_patients_missing_one_side_are_dropped_not_zero_filled(self) -> None:
        """A prediction with no matching input cannot be called an improvement."""
        frame = pd.DataFrame(
            [
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.9),
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.6, "input"),
                _row("runA", "pat002", "kidney", "rc_lesionmap", 0.9),
            ]
        )

        paired = charts.paired_frame(frame, "rc_lesionmap", "kidney", "runA")

        assert paired["patient_id"].tolist() == ["pat001"]

    def test_an_unknown_run_gives_an_empty_frame_with_the_right_columns(
        self, cohort: pd.DataFrame
    ) -> None:
        paired = charts.paired_frame(cohort, "rc_lesionmap", "kidney", "nope")

        assert paired.empty
        assert "gain" in paired.columns


class TestFigures:
    def test_distribution_draws_the_metric_target(self, cohort: pd.DataFrame) -> None:
        fig = charts.distribution_figure(cohort, "rc_lesionmap")

        assert any(shape.type == "line" for shape in fig.layout.shapes)

    def test_distribution_shades_the_on_target_band(self, cohort: pd.DataFrame) -> None:
        """The line alone assumes the reader knows what a tolerable RC is."""
        fig = charts.distribution_figure(cohort, "rc_lesionmap")

        bands = [shape for shape in fig.layout.shapes if shape.type == "rect"]

        assert len(bands) == 1
        spec = mc.resolve("rc_lesionmap")
        half = (1.0 - mc.GOOD_SCORE) * spec.tolerance_or_default
        assert bands[0].y0 == pytest.approx(spec.ideal - half)
        assert bands[0].y1 == pytest.approx(spec.ideal + half)

    def test_distribution_of_a_targetless_metric_draws_no_reference_line(self) -> None:
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "contrast", 3.2)])

        fig = charts.distribution_figure(frame, "contrast")

        assert not fig.layout.shapes

    def test_a_missing_metric_yields_an_explained_placeholder(
        self, cohort: pd.DataFrame
    ) -> None:
        """Blank panels should say why they are blank."""
        fig = charts.distribution_figure(cohort, "dice")

        assert not fig.data
        assert "No per-patient values" in fig.layout.annotations[0].text

    def test_slope_title_counts_the_patients_that_improved(
        self, cohort: pd.DataFrame
    ) -> None:
        """3 of 4 improved — pat004 overshot."""
        paired = charts.paired_frame(cohort, "rc_lesionmap", "kidney", "runA")

        fig = charts.paired_slope_figure(paired, "rc_lesionmap")

        assert "3/4 patients improved" in fig.layout.title.text

    def test_slope_marks_a_regression_in_red(self, cohort: pd.DataFrame) -> None:
        paired = charts.paired_frame(cohort, "rc_lesionmap", "kidney", "runA")

        fig = charts.paired_slope_figure(paired, "rc_lesionmap")
        line_color = {
            trace.name: trace.line.color for trace in fig.data if trace.name is not None
        }

        assert line_color["pat004"] == colors.STATUS_COLOR["poor"]
        assert line_color["pat001"] == colors.STATUS_COLOR["good"]

    def test_per_patient_bars_put_the_worst_patient_first(
        self, cohort: pd.DataFrame
    ) -> None:
        """Alphabetical order scatters the cases worth opening in the viewer."""
        kidney = cohort[cohort["organ"] == "kidney"]

        fig = charts.per_patient_bar_figure(kidney, "rc_lesionmap")

        assert fig.layout.xaxis.categoryarray[0] == "pat004"

    def test_gain_heatmap_orders_patients_worst_first(
        self, cohort: pd.DataFrame
    ) -> None:
        gains = charts.gain_frame(cohort)

        fig = charts.gain_heatmap_figure(gains, "runA")

        assert fig.data[0].y[0] == "pat004"

    def test_gain_heatmap_is_symmetric_around_no_change(
        self, cohort: pd.DataFrame
    ) -> None:
        """Zero has to be the colour midpoint, or "unchanged" reads as good."""
        fig = charts.gain_heatmap_figure(charts.gain_frame(cohort), "runA")

        assert fig.layout.coloraxis.cmin == pytest.approx(-fig.layout.coloraxis.cmax)

    def test_gain_heatmap_for_an_unknown_run_explains_itself(
        self, cohort: pd.DataFrame
    ) -> None:
        fig = charts.gain_heatmap_figure(charts.gain_frame(cohort), "nope")

        assert "nope" in fig.layout.annotations[0].text

    def test_gain_distribution_skips_metrics_with_no_target(self) -> None:
        frame = pd.DataFrame(
            [
                _row("runA", "pat001", "kidney", "contrast", 3.0),
                _row("runA", "pat001", "kidney", "contrast", 2.0, "input"),
            ]
        )

        fig = charts.gain_distribution_figure(charts.gain_frame(frame))

        assert not fig.data
        assert "defined target" in fig.layout.annotations[0].text


class TestScoring:
    """Scores are absolute — distance from the metric's own ideal, divided by
    that metric's tolerance — not a ranking against whatever else is on
    screen.  The relative version this replaced pinned the worse of two runs
    to 0 no matter how narrowly it missed, and collapsed a single-run profile
    to a dot at the origin."""

    def test_the_run_closest_to_the_ideal_scores_highest(self) -> None:
        frame = pd.DataFrame(
            [
                _row("good", "pat001", "kidney", "rc_lesionmap", 1.00),
                _row("near", "pat001", "kidney", "rc_lesionmap", 1.15),
                _row("bad", "pat001", "kidney", "rc_lesionmap", 1.40),
            ]
        )

        scored = charts.score_frame(frame, [("kidney", "rc_lesionmap")])
        by_run = scored.set_index("run")["score"]

        assert by_run["good"] == pytest.approx(1.0)
        assert by_run["near"] == pytest.approx(0.5)
        assert by_run["bad"] == pytest.approx(0.0)

    def test_a_single_run_is_scored_against_the_target_not_against_itself(
        self,
    ) -> None:
        """The old relative scoring gave a lone run 0 on every axis."""
        frame = pd.DataFrame([_row("solo", "pat001", "kidney", "rc_lesionmap", 0.97)])

        scored = charts.score_frame(frame, [("kidney", "rc_lesionmap")])

        assert scored["score"].iloc[0] > 0.8

    def test_adding_a_worse_run_does_not_move_the_better_one(self) -> None:
        alone = pd.DataFrame([_row("a", "pat001", "body", "nmae", 0.06)])
        together = pd.concat(
            [alone, pd.DataFrame([_row("b", "pat001", "body", "nmae", 0.40)])]
        )

        solo = charts.score_frame(alone, [("body", "nmae")])["score"].iloc[0]
        paired = charts.score_frame(together, [("body", "nmae")])
        with_peer = paired[paired["run"] == "a"]["score"].iloc[0]

        assert solo == pytest.approx(with_peer)

    def test_lower_is_better_axes_also_reward_the_smaller_value(self) -> None:
        frame = pd.DataFrame(
            [
                _row("good", "pat001", "body", "nmae", 0.05),
                _row("bad", "pat001", "body", "nmae", 0.30),
            ]
        )

        scored = charts.score_frame(frame, [("body", "nmae")]).set_index("run")

        assert scored.loc["good", "score"] > scored.loc["bad", "score"]

    def test_metrics_without_a_target_are_left_out(self) -> None:
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "contrast", 3.2)])

        assert charts.score_frame(frame, [("kidney", "contrast")]).empty


class TestScorecard:
    """The scorecard's job is the comparison, not the number: a prediction
    score is unreadable without the input score it improved on."""

    def test_both_sides_of_the_comparison_are_plotted(
        self, cohort: pd.DataFrame
    ) -> None:
        fig = charts.scorecard_figure(
            cohort, [("kidney", "rc_lesionmap"), ("body", "nmae")]
        )
        named = {trace.name for trace in fig.data if trace.name}

        assert named == {"runA (pred)", "runA (input)"}

    def test_the_prediction_marker_is_further_along_than_the_input(
        self, cohort: pd.DataFrame
    ) -> None:
        """The seeded cohort improves on both metrics, so every predicted
        marker must sit to the right of its input marker."""
        fig = charts.scorecard_figure(
            cohort, [("kidney", "rc_lesionmap"), ("body", "nmae")]
        )
        by_name = {trace.name: trace for trace in fig.data if trace.name}

        assert all(
            pred > start
            for pred, start in zip(
                by_name["runA (pred)"].x, by_name["runA (input)"].x, strict=True
            )
        )

    def test_the_two_markers_of_a_row_share_a_lane(self, cohort: pd.DataFrame) -> None:
        """Otherwise the connector between them crosses metric rows."""
        fig = charts.scorecard_figure(cohort, [("kidney", "rc_lesionmap")])
        by_name = {trace.name: trace for trace in fig.data if trace.name}

        assert list(by_name["runA (pred)"].y) == list(by_name["runA (input)"].y)

    def test_the_raw_value_stays_on_the_marker(self, cohort: pd.DataFrame) -> None:
        """A score of 0.7 is unreadable without the number it came from."""
        fig = charts.scorecard_figure(cohort, [("kidney", "rc_lesionmap")])
        pred = next(t for t in fig.data if t.name == "runA (pred)")

        # Median of the four seeded kidney RCs.
        assert "1.000" in list(pred.text)

    def test_a_source_with_no_input_still_plots_the_prediction(self) -> None:
        frame = pd.DataFrame(
            [
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.95),
                _row("runA", "pat002", "kidney", "rc_lesionmap", 0.97),
            ]
        )

        fig = charts.scorecard_figure(frame, [("kidney", "rc_lesionmap")])
        named = {trace.name for trace in fig.data if trace.name}

        assert named == {"runA (pred)"}

    def test_a_selection_with_no_target_explains_itself(self) -> None:
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "contrast", 3.2)])

        fig = charts.scorecard_figure(frame, [("kidney", "contrast")])

        assert not fig.data
        assert "target value" in fig.layout.annotations[0].text


class TestProfileRadar:
    def _three_axis_frame(self) -> pd.DataFrame:
        rows = [
            _row("good", "pat001", "kidney", "rc_lesionmap", 1.00),
            _row("good", "pat001", "body", "nmae", 0.05),
            _row("good", "pat001", "lesion", "dice", 0.90),
            _row("bad", "pat001", "kidney", "rc_lesionmap", 1.40),
            _row("bad", "pat001", "body", "nmae", 0.30),
            _row("bad", "pat001", "lesion", "dice", 0.40),
        ]
        uncorrected = {"rc_lesionmap": 0.55, "nmae": 0.45, "dice": 0.30}
        rows += [
            _row("good", "pat001", organ, metric, uncorrected[metric], "input")
            for organ, metric in self._AXES
        ]
        rows += [
            _row("bad", "pat001", organ, metric, uncorrected[metric], "input")
            for organ, metric in self._AXES
        ]
        return pd.DataFrame(rows)

    _AXES: ClassVar[list[tuple[str, str]]] = [
        ("kidney", "rc_lesionmap"),
        ("body", "nmae"),
        ("lesion", "dice"),
    ]

    def test_one_closed_polygon_per_run_and_side(self) -> None:
        fig = charts.profile_radar_figure(self._three_axis_frame(), self._AXES)

        assert {trace.name for trace in fig.data} == {
            "good (pred)",
            "good (input)",
            "bad (pred)",
            "bad (input)",
        }
        # Closed: the first axis is repeated at the end.
        assert fig.data[0].theta[0] == fig.data[0].theta[-1]

    def test_the_better_run_reaches_further_on_every_axis(self) -> None:
        fig = charts.profile_radar_figure(self._three_axis_frame(), self._AXES)
        by_name = {trace.name: list(trace.r) for trace in fig.data}

        assert all(
            good >= bad
            for good, bad in zip(
                by_name["good (pred)"], by_name["bad (pred)"], strict=True
            )
        )

    def test_the_input_polygon_sits_inside_the_prediction(self) -> None:
        """The area between the two shapes is what the model added."""
        fig = charts.profile_radar_figure(self._three_axis_frame(), self._AXES)
        by_name = {trace.name: list(trace.r) for trace in fig.data}

        assert all(
            pred >= start
            for pred, start in zip(
                by_name["good (pred)"], by_name["good (input)"], strict=True
            )
        )

    def test_too_few_axes_points_at_the_scorecard_instead_of_drawing_a_line(
        self, cohort: pd.DataFrame
    ) -> None:
        """Two axes make a radar a degenerate sliver, not a shape."""
        fig = charts.profile_radar_figure(cohort, [("kidney", "rc_lesionmap")])

        assert not fig.data
        assert "three axes" in fig.layout.annotations[0].text


class TestHeadlineTiles:
    """The tile carries two independent readings — where the cohort sits
    (status) and what it improved on (delta).  Conflating them is how a tile
    reads as a win on a run that never reached the target."""

    def test_the_delta_is_the_median_gain_not_the_shift_in_medians(
        self, cohort: pd.DataFrame
    ) -> None:
        """pat004 overshot 1.05 → 1.40, so its gain is negative; the median of
        the four per-patient gains is what the tile must show."""
        tile = next(
            t for t in charts.headline_rows(cohort, "runA") if t.organ == "kidney"
        )

        gains = charts.gain_frame(cohort)
        expected = gains[gains["organ"] == "kidney"]["gain"].median()
        assert tile.gain == pytest.approx(expected)
        assert tile.delta_text == f"{expected:+.3f}"

    def test_a_lower_is_better_metric_still_reports_a_positive_gain(
        self, cohort: pd.DataFrame
    ) -> None:
        """NMAE fell 0.25 → 0.10; the tile has to read +0.15, not −0.15, or
        Streamlit paints an improvement red."""
        tile = next(
            t for t in charts.headline_rows(cohort, "runA") if t.organ == "body"
        )

        assert tile.gain > 0
        assert (tile.delta_text or "").startswith("+")

    def test_the_input_median_is_kept_for_the_tooltip(
        self, cohort: pd.DataFrame
    ) -> None:
        tile = next(
            t for t in charts.headline_rows(cohort, "runA") if t.organ == "body"
        )

        assert tile.input_median == pytest.approx(0.25)
        assert tile.input_text == "0.250"

    def test_a_source_without_an_input_side_has_no_delta(self) -> None:
        """Half a comparison is not an improvement — the tile must say so by
        omitting the delta rather than by showing a zero."""
        frame = pd.DataFrame([_row("runA", "pat001", "kidney", "rc_lesionmap", 0.95)])

        tile = charts.headline_rows(frame, "runA")[0]

        assert tile.delta_text is None
        assert tile.input_median != tile.input_median  # NaN
        assert tile.input_text == "—"

    def test_status_grades_the_median_against_the_target_not_the_input(
        self,
    ) -> None:
        """A big improvement on a hopeless input is still not on target."""
        frame = pd.DataFrame(
            [
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.60),
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.20, "input"),
            ]
        )

        tile = charts.headline_rows(frame, "runA")[0]

        assert tile.gain > 0  # the model helped a lot
        assert tile.status == mc.STATUS_POOR  # and is still far off
        assert tile.status_color == "red"

    def test_the_sparkline_carries_one_value_per_patient(
        self, cohort: pd.DataFrame
    ) -> None:
        tile = next(
            t for t in charts.headline_rows(cohort, "runA") if t.organ == "kidney"
        )

        assert tile.values == (0.98, 1.02, 0.95, 1.40)


class TestScorecardTargetBand:
    """The lone line at the good/fair threshold read as "the target is here",
    which it is not — the target is a perfect 1.0."""

    def test_the_on_target_zone_is_shaded_up_to_the_target(
        self, cohort: pd.DataFrame
    ) -> None:
        fig = charts.scorecard_figure(cohort, [("kidney", "rc_lesionmap")])
        bands = [s for s in fig.layout.shapes if s.type == "rect"]

        assert len(bands) == 1
        assert bands[0].x0 == pytest.approx(mc.GOOD_SCORE)
        assert bands[0].x1 == pytest.approx(1.0)

    def test_the_target_itself_is_marked_at_one(self, cohort: pd.DataFrame) -> None:
        fig = charts.scorecard_figure(cohort, [("kidney", "rc_lesionmap")])
        lines = [s for s in fig.layout.shapes if s.type == "line"]

        assert [line.x0 for line in lines] == [pytest.approx(1.0)]


class TestAxisCoverage:
    """A run with no value for a metric has no marker on that row, which looks
    exactly like a chart that is only plotting one run."""

    def test_a_run_missing_an_axis_is_named(self) -> None:
        frame = pd.DataFrame(
            [
                _row("runA", "pat001", "kidney", "rc_lesionmap", 0.95),
                _row("runA", "pat001", "body", "nmae", 0.10),
                _row("runB", "pat001", "kidney", "rc_lesionmap", 0.85),
            ]
        )

        gaps = charts.axis_coverage(
            frame, [("kidney", "rc_lesionmap"), ("body", "nmae")]
        )

        assert gaps == {"runB": ["Body · NMAE"]}

    def test_full_coverage_reports_nothing(self, cohort: pd.DataFrame) -> None:
        gaps = charts.axis_coverage(
            cohort, [("kidney", "rc_lesionmap"), ("body", "nmae")]
        )

        assert gaps == {}


class TestThesisFigures:
    """The thesis-score figures: one stacked bar per run, the calibration
    plane, and the per-part shares of the input's error."""

    @staticmethod
    def _scores(with_ring: bool = False) -> pd.DataFrame:
        from spectro_ui.services import thesis_score_service as thesis

        def terms(run: str, source: str, **values: float) -> dict[str, object]:
            base: dict[str, object] = {
                "run": run,
                "source": source,
                "cases": 2,
                "e_1to5ml": 0.2,
                "e_5to10ml": 0.1,
                "e_ge10ml": 0.1,
                "n_1to5ml": 1,
                "n_5to10ml": 1,
                "n_ge10ml": 1,
                "e_kidney": 0.1,
                "e_ring": 3.0,
                "body_dev": 0.05,
                "overshoot": 0.05,
            }
            base.update(values)
            return base

        reference = {
            "e_1to5ml": 0.5,
            "e_5to10ml": 0.4,
            "e_ge10ml": 0.3,
            "e_kidney": 0.3,
            "e_ring": 6.0,
            "body_dev": 0.2,
            "overshoot": 0.2,
        }
        frame = pd.DataFrame(
            [
                terms("A", "output"),
                terms("A", "input", **reference),
                # B leaves the body tolerance and never measured overshoot.
                terms("B", "output", body_dev=0.2, overshoot=float("nan")),
                terms("B", "input", **reference),
            ]
        )
        return thesis.scores(frame, thesis.ThesisParams(with_ring=with_ring))

    def test_breakdown_stacks_one_bar_per_run_from_its_parts(self) -> None:
        from spectro_ui.services import thesis_score_service as thesis

        scores = self._scores()
        parts = thesis.score_parts(scores, thesis.ThesisParams())
        fig = charts.thesis_breakdown_figure(parts, scores)

        bars = [trace for trace in fig.data if trace.type == "bar"]
        assert fig.layout.barmode == "stack"
        # B left the body limit; neither run left the overshoot one.
        assert [bar.name for bar in bars] == [
            "Lesions 1–5 ml",
            "Lesions 5–10 ml",
            "Lesions ≥ 10 ml",
            "Kidneys",
            "Body RC limit",
        ]
        s_of = scores.set_index("run")["S"]
        for run in ("A", "B"):
            stacked = sum(
                x for bar in bars for x, y in zip(bar.x, bar.y, strict=True) if y == run
            )
            assert stacked == pytest.approx(float(s_of[run]))

    def test_breakdown_keeps_a_run_far_outside_a_limit_readable(self) -> None:
        """B's S (~10.5) runs past the axis cap: its label sits at the edge,
        full value kept, instead of squashing every other bar to a sliver."""
        from spectro_ui.services import thesis_score_service as thesis

        scores = self._scores()
        fig = charts.thesis_breakdown_figure(
            thesis.score_parts(scores, thesis.ThesisParams()), scores
        )

        labels = next(trace for trace in fig.data if trace.type == "scatter")
        assert list(labels.y) == ["A"]
        assert labels.text[0].endswith("✓")
        clipped = [a.text for a in fig.layout.annotations if "▸" in a.text]
        assert len(clipped) == 1
        assert "✗" in clipped[0]
        assert fig.layout.xaxis.range[1] < 10.0

    def test_tradeoff_marks_an_unmeasured_overshoot_as_an_open_ring(self) -> None:
        fig = charts.thesis_tradeoff_figure(self._scores(), tau_body=0.10)

        symbols = {trace.name: trace.marker.symbol for trace in fig.data}
        assert symbols == {"A": "circle", "B": "circle-open"}

    @pytest.mark.parametrize(("with_ring", "parts"), [(False, 4), (True, 5)])
    def test_components_show_the_ring_only_in_the_ring_version(
        self, with_ring: bool, parts: int
    ) -> None:
        fig = charts.thesis_components_figure(self._scores(with_ring), with_ring)

        assert {len(trace.x) for trace in fig.data} == {parts}

    def test_nothing_scored_gives_an_empty_figure(self) -> None:
        empty = self._scores().iloc[0:0]

        for fig in (
            charts.thesis_breakdown_figure(
                pd.DataFrame(columns=["run", "part", "label", "value"]), empty
            ),
            charts.thesis_tradeoff_figure(empty, tau_body=0.1),
            charts.thesis_components_figure(empty, with_ring=False),
        ):
            assert len(fig.data) == 0
