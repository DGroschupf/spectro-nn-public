"""The 3-D star-coordinate vector space stays calibrated and readable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spectro_ui.components import hpo_space as hs

_PARAMS = ["lr", "blocks", "sched", "fixed"]


def _trials(n: int = 8) -> pd.DataFrame:
    """A small search touching a log-scale, a discrete and a categorical dim."""
    return pd.DataFrame(
        {
            "trial": range(n),
            "objective": np.linspace(0.09, 0.01, n),
            "lr": np.logspace(-5, -2, n),
            "blocks": [4, 5] * (n // 2),
            "sched": ["cosine", "step"] * (n // 2),
            "fixed": [1.0] * n,
        }
    )


def test_axis_candidates_skip_parameters_the_search_never_varied() -> None:
    df = _trials()
    assert hs.axis_candidates(df, _PARAMS) == ["lr", "blocks", "sched"]
    assert hs.axis_candidates(df, ["missing"]) == []


def test_every_axis_vector_has_the_same_length() -> None:
    """Same length for all — only the ticks are allowed to differ."""
    for n in (1, 2, 3, 5, 9):
        directions = hs.axis_directions(n)
        assert directions.shape == (n, 3)
        assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert hs.axis_directions(0).shape == (0, 3)


def test_axis_directions_are_deterministic() -> None:
    assert np.array_equal(hs.axis_directions(7), hs.axis_directions(7))


def test_axes_calibrate_to_the_values_actually_sampled() -> None:
    axes = {a.name: a for a in hs.build_axes(_trials(), ["lr", "blocks", "sched"])}

    # A decade-spanning parameter would clump on a linear vector.
    assert axes["lr"].kind == "log"
    assert axes["lr"].ticks[0][0] == 0.0
    assert axes["lr"].ticks[-1][0] == 1.0

    # A two-value choice set is ticked exactly, not at invented halves.
    assert axes["blocks"].kind == "linear"
    assert [label for _, label in axes["blocks"].ticks] == ["4", "5"]

    assert axes["sched"].kind == "categorical"
    assert axes["sched"].categories == ("cosine", "step")
    assert [label for _, label in axes["sched"].ticks] == ["cosine", "step"]


def test_projection_places_min_at_origin_and_max_at_the_vector_tip() -> None:
    """A tick's position is where a trial holding that value lands."""
    df = _trials()
    axes = hs.build_axes(df, ["lr"])
    coords = hs.project(df, axes)
    assert np.allclose(coords[0], np.zeros(3))  # smallest lr sampled
    assert np.allclose(coords[-1], axes[0].direction)  # largest lr sampled


def test_projection_sums_every_ticked_dimension() -> None:
    df = _trials()
    axes = hs.build_axes(df, ["lr", "blocks"])
    coords = hs.project(df, axes)
    expected = axes[0].direction * 1.0 + axes[1].direction * 1.0
    # Final trial holds max lr; its blocks value is the high one of {4, 5}.
    assert np.allclose(coords[-1], expected)


def test_build_figure_draws_path_points_and_calibrated_axes() -> None:
    df = _trials()
    fig = hs.build_vector_space_figure(df, _PARAMS, ["lr", "blocks", "sched"])
    assert fig is not None

    # Per axis: line + name label + ticks, then the path, then the points.
    modes = [trace.mode for trace in fig.data]
    assert modes.count("lines") == 3 + 1
    assert modes.count("markers+text") == 3 + 1  # tick rows + trial markers

    points = fig.data[-1]
    assert len(points.x) == len(df)
    # Lower objective must read green, so the ramp starts at the low end.
    assert points.marker.cmin < points.marker.cmax
    assert points.marker.colorscale[0][1] == hs.LOSS_GRADIENT_COLORS[0]


def test_hover_reports_the_move_since_the_previous_trial() -> None:
    df = _trials()
    fig = hs.build_vector_space_figure(df, _PARAMS, ["lr"])
    assert fig is not None
    hover = list(fig.data[-1].hovertext)

    assert "first trial in the study" in hover[0]
    # Objective improves monotonically here, so every later step reads better.
    assert "better than previous trial" in hover[1]
    assert "blocks: 4 → 5" in hover[1]
    # Parameters left off the axes still appear in the card.
    assert "sched" in hover[1]


def test_build_figure_returns_none_when_nothing_can_be_drawn() -> None:
    df = _trials()
    assert hs.build_vector_space_figure(df, _PARAMS, []) is None
    assert hs.build_vector_space_figure(df, _PARAMS, ["missing"]) is None
    assert hs.build_vector_space_figure(pd.DataFrame(), _PARAMS, ["lr"]) is None
    unscored = df.assign(objective=np.nan)
    assert hs.build_vector_space_figure(unscored, _PARAMS, ["lr"]) is None


def test_single_trial_search_still_renders() -> None:
    """A search that has only reported one trial has no path — but a point."""
    fig = hs.build_vector_space_figure(_trials(2).iloc[:1], _PARAMS, ["lr", "blocks"])
    assert fig is not None
    assert [t.mode for t in fig.data].count("lines") == 2  # the two axis vectors


def test_duplicate_selection_does_not_duplicate_an_axis() -> None:
    fig = hs.build_vector_space_figure(_trials(), _PARAMS, ["lr", "lr", "blocks"])
    assert fig is not None
    assert [t.mode for t in fig.data].count("lines") == 2 + 1  # 2 axes + path


def test_axis_legend_states_what_each_vector_spans() -> None:
    rows = hs.axis_legend_rows(hs.build_axes(_trials(), ["lr", "sched"]))
    assert list(rows["parameter"]) == ["lr", "sched"]
    assert list(rows["scale"]) == ["log", "categorical"]
    assert rows.loc[1, "explored_range"] == "cosine → step"


def _mixed_states(n: int = 12) -> pd.DataFrame:
    df = _trials(n)
    df["state"] = ["COMPLETE", "PRUNED", "COMPLETE", "FAIL"] * (n // 4)
    return df


def test_objective_bounds_span_the_scores_the_search_produced() -> None:
    df = _trials()
    assert hs.objective_bounds(df) == (0.01, 0.09)
    assert hs.objective_bounds(pd.DataFrame()) is None
    assert hs.objective_bounds(df.assign(objective=np.nan)) is None


def test_filter_keeps_only_scores_inside_the_band() -> None:
    df = _trials()
    kept = hs.filter_trials(df, objective_range=(0.03, 0.05))
    assert kept["objective"].between(0.03, 0.05).all()
    assert 0 < len(kept) < len(df)


def test_filter_thins_the_path_in_sampling_order() -> None:
    df = _trials(12)
    assert list(hs.filter_trials(df, stride=3)["trial"]) == [0, 3, 6, 9]
    # Stride 1 is the identity, not an off-by-one.
    assert list(hs.filter_trials(df, stride=1)["trial"]) == list(range(12))


def test_filter_drops_trials_that_were_stopped_rather_than_scored() -> None:
    kept = hs.filter_trials(_mixed_states(), completed_only=True)
    assert set(kept["state"]) == {"COMPLETE"}
    assert list(kept["trial"]) == [0, 2, 4, 6, 8, 10]


def test_thinning_applies_to_what_the_other_filters_left() -> None:
    """Stride must not spend its steps on trials already being dropped."""
    kept = hs.filter_trials(_mixed_states(), stride=2, completed_only=True)
    assert list(kept["trial"]) == [0, 4, 8]


def test_filters_can_leave_nothing_without_raising() -> None:
    assert hs.filter_trials(_trials(), objective_range=(99.0, 100.0)).empty


def test_calibration_holds_the_axes_still_while_filtering() -> None:
    """The point of the filter: good trials show up *where* they sit."""
    df = _trials(8)
    subset = hs.filter_trials(df, objective_range=(0.01, 0.04))

    full = hs.build_vector_space_figure(df, _PARAMS, ["lr", "blocks"])
    pinned = hs.build_vector_space_figure(
        subset, _PARAMS, ["lr", "blocks"], calibration_df=df
    )
    assert full is not None and pinned is not None

    tail = np.array(full.data[-1].x)[-len(subset) :]
    assert np.allclose(np.array(pinned.data[-1].x), tail)

    # Without the pin the subset re-spreads to fill the whole space.
    floating = hs.build_vector_space_figure(subset, _PARAMS, ["lr", "blocks"])
    assert floating is not None
    assert not np.allclose(np.array(floating.data[-1].x), tail)


def test_calibration_falls_back_when_it_cannot_serve() -> None:
    df = _trials(6)
    for unusable in (pd.DataFrame(), df.drop(columns=["lr"]), df.assign(lr=np.nan)):
        fig = hs.build_vector_space_figure(
            df, _PARAMS, ["lr", "blocks"], calibration_df=unusable
        )
        assert fig is not None
        assert np.isfinite(np.array(fig.data[-1].x)).all()
