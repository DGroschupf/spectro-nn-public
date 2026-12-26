"""hpo_charts: charts and helpers over a search's trials."""

from __future__ import annotations

import pandas as pd
import pytest

from spectro_ui.components import hpo_charts
from spectro_ui.services import (
    study_journal_service,
)


def test_hpo_param_grid_and_scatter_chart() -> None:
    journal = (
        '{"op_code":4,"trial_id":0}\n'
        '{"op_code":5,"trial_id":0,"param_name":"lr","param_value_internal":0.001}\n'
        '{"op_code":5,"trial_id":0,"param_name":"model","param_value_internal":"unet"}\n'
        '{"op_code":6,"trial_id":0,"state":1,"values":[0.051234]}\n'
        '{"op_code":4,"trial_id":1}\n'
        '{"op_code":5,"trial_id":1,"param_name":"lr","param_value_internal":0.0005}\n'
        '{"op_code":5,"trial_id":1,"param_name":"model","param_value_internal":"restormer"}\n'
        '{"op_code":6,"trial_id":1,"state":1,"values":[0.021234]}\n'
    )
    summary = study_journal_service.extract_hpo_summary("", journal_text=journal)
    assert "lr" in summary["param_names"]
    assert "model" in summary["param_names"]
    assert "param_summary_df" in summary
    assert not summary["param_summary_df"].empty

    # Test scatter chart for numerical and categorical params
    chart_num = hpo_charts.build_parameter_scatter_chart(
        summary["trials_df"], "lr", scale_type="Log"
    )
    assert chart_num is not None

    chart_cat = hpo_charts.build_parameter_scatter_chart(
        summary["trials_df"], "model", scale_type="Linear"
    )
    assert chart_cat is not None


def test_build_optimization_history_chart() -> None:

    df = pd.DataFrame({"trial": [0, 1, 2, 3], "train_loss": [0.1, 0.05, 0.08, 0.02]})
    chart = hpo_charts.build_optimization_history_chart(df)
    assert chart is not None
    assert hpo_charts.build_optimization_history_chart(pd.DataFrame()) is None


def test_compute_param_importance_ranks_correlated_param_higher() -> None:

    # lr tracks loss closely (importance should win); model is unrelated noise.
    df = pd.DataFrame(
        {
            "lr": [0.001, 0.002, 0.003, 0.004, 0.005],
            "model": ["unet", "restormer", "unet", "restormer", "unet"],
            "train_loss": [0.01, 0.02, 0.03, 0.04, 0.05],
        }
    )
    importance = hpo_charts.compute_param_importance(df, ["lr", "model"])
    assert next(iter(importance["parameter"])) == "lr"
    assert importance.loc[importance["parameter"] == "lr", "importance"].iloc[0] > 0.9
    assert bool(importance.loc[importance["parameter"] == "lr", "is_numeric"].iloc[0])

    chart = hpo_charts.build_param_importance_chart(importance)
    assert chart is not None
    assert hpo_charts.build_param_importance_chart(pd.DataFrame()) is None


def test_build_param_contour_chart() -> None:

    df = pd.DataFrame(
        {
            "lr": [0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
            "kidney_w": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "train_loss": [0.05, 0.04, 0.03, 0.02, 0.06, 0.07],
        }
    )
    chart = hpo_charts.build_param_contour_chart(df, "lr", "kidney_w")
    assert chart is not None

    # Too few trials / no spread -> no chart, not a crash.
    few = hpo_charts.build_param_contour_chart(df.iloc[:2], "lr", "kidney_w")
    assert few is None
    const_df = df.assign(lr=0.001)
    assert hpo_charts.build_param_contour_chart(const_df, "lr", "kidney_w") is None


def test_build_search_trajectory_chart() -> None:

    df = pd.DataFrame(
        {
            "trial": [0, 1, 2, 3, 4],
            "lr": [0.001, 0.0005, 0.002, 0.0015, 0.0008],
            "batch_size": [4, 8, 4, 8, 4],
            "train_loss": [0.05, 0.02, 0.09, 0.07, 0.03],
        }
    )
    chart = hpo_charts.build_search_trajectory_chart(
        df, ["lr", "batch_size"], height=460
    )
    assert chart is not None

    assert hpo_charts.build_search_trajectory_chart(df, []) is None
    assert hpo_charts.build_search_trajectory_chart(pd.DataFrame(), ["lr"]) is None
    # Only one numeric param -> can't form a 2D space.
    assert hpo_charts.build_search_trajectory_chart(df, ["lr"]) is None
    # Too few trials to PCA meaningfully.
    few = hpo_charts.build_search_trajectory_chart(df.iloc[:2], ["lr", "batch_size"])
    assert few is None


def test_param_delta_text_lists_only_changed_params() -> None:

    prev = pd.Series({"lr": 0.001, "dice_w": 0.5, "blocks": 4})
    curr = pd.Series({"lr": 0.002, "dice_w": 0.5, "blocks": 5})
    text = hpo_charts.param_delta_text(prev, curr, ["lr", "dice_w", "blocks"])
    assert "lr: 0.001 → 0.002" in text
    assert "blocks: 4 → 5" in text
    # Unchanged parameter must not be listed.
    assert "dice_w" not in text

    same = hpo_charts.param_delta_text(prev, prev, ["lr", "dice_w"])
    assert same == "(no parameter change)"


def test_param_delta_text_lists_every_change_ranked_by_size() -> None:
    """All changed params must appear, biggest relative mover first."""

    names = [f"p{i}" for i in range(8)]
    prev = pd.Series(dict.fromkeys(names, 1.0))
    # p7 moves 100%, the rest move 1-7%.
    after = {n: 1.0 + 0.01 * (i + 1) for i, n in enumerate(names)}
    after["p7"] = 2.0
    curr = pd.Series(after)

    text = hpo_charts.param_delta_text(prev, curr, names)
    assert text.startswith("p7:")
    assert text.count("→") == len(names)
    for n in names:
        assert f"{n}:" in text


def test_param_axis_spec_suits_each_parameter_magnitude() -> None:
    """lr at 1e-5 and num_blocks at {4,5} cannot share one axis default."""

    # Few distinct values -> tick exactly on them, never a fractional 4.5.
    _, blocks_axis = hpo_charts._param_axis_spec(
        pd.Series([4, 5, 4, 5, 5]), "model_num_blocks"
    )
    assert blocks_axis.to_dict()["values"] == [4.0, 5.0]

    # Tiny magnitudes render scientifically instead of as 0.00001.
    _, lr_axis = hpo_charts._param_axis_spec(
        pd.Series([1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 2.5e-5, 1.5e-5, 3.5e-5, 4.5e-5]),
        "learning_rate",
    )
    assert lr_axis.to_dict()["format"] == ".1e"

    # A decade-spanning positive range earns a log axis.
    wide = pd.Series([1e-5, 5e-5, 3e-4, 2e-3, 1e-2, 7e-4, 4e-5, 9e-3, 2e-4, 6e-5])
    wide_scale, _ = hpo_charts._param_axis_spec(wide, "learning_rate")
    assert wide_scale.to_dict()["type"] == "log"

    # Values crossing zero must never go log.
    signed_scale, _ = hpo_charts._param_axis_spec(
        pd.Series([-1.0, 0.0, 2.0, 5.0, 300.0, -20.0, 44.0, 7.0, 88.0]), "x"
    )
    assert "type" not in signed_scale.to_dict()


def test_build_param_plane_chart_uses_real_parameter_axes() -> None:

    rng_vals = [1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 2.5e-5]
    df = pd.DataFrame(
        {
            "trial": range(6),
            "learning_rate": rng_vals,
            "model_num_blocks": [4, 5, 4, 5, 4, 5],
            "dice_weight": [0.4, 0.5, 0.6, 0.7, 0.8, 0.45],
            "train_loss": [0.05, 0.02, 0.09, 0.07, 0.03, 0.04],
        }
    )
    params = ["learning_rate", "model_num_blocks", "dice_weight"]
    chart = hpo_charts.build_param_plane_chart(
        df, "learning_rate", "model_num_blocks", params
    )
    assert chart is not None

    spec = chart.to_dict()
    points = next(ly for ly in spec["layer"] if ly["mark"].get("type") == "circle")
    assert points["encoding"]["x"]["field"] == "learning_rate"
    assert points["encoding"]["y"]["field"] == "model_num_blocks"
    assert points["encoding"]["y"]["axis"]["values"] == [4.0, 5.0]

    # Overlay layers must not hijack the shared axis with helper field names.
    rules = [ly for ly in spec["layer"] if ly["mark"].get("type") == "rule"]
    assert rules and all(ly["encoding"]["x"].get("axis") is None for ly in rules)

    assert hpo_charts.build_param_plane_chart(df, "nope", "nah", params) is None


def test_numeric_param_names_filters_categoricals() -> None:

    df = pd.DataFrame({"lr": [0.1, 0.2], "model": ["unet", "restormer"]})
    assert hpo_charts.numeric_param_names(df, ["lr", "model", "absent"]) == ["lr"]


def test_pca_frames_calibrates_axes_with_real_values() -> None:
    """Ticks must carry actual sampled values, not fabricated ones."""
    import numpy as np

    rng = np.random.default_rng(2)
    n = 25
    df = pd.DataFrame({"trial": range(n), "objective": rng.uniform(0.1, 0.9, n)})
    # Wide dynamic range, like a real learning rate.
    df["learning_rate"] = rng.uniform(1e-5, 5e-5, n)
    # Small discrete choice set, like num_blocks.
    df["model_num_blocks"] = rng.choice([4, 5], n)

    params = ["learning_rate", "model_num_blocks"]
    _, axes_df, ticks_df, _ = hpo_charts._pca_frames(df, params, "objective")

    blocks_ticks = ticks_df[ticks_df["parameter"] == "model_num_blocks"]
    # A discrete param ticks exactly on its sampled values (4, 5) — never an
    # in-between value like 4.5 that could not have been sampled.
    assert set(blocks_ticks["label"]) == {"4", "5"}

    lr_ticks = ticks_df[ticks_df["parameter"] == "learning_rate"]
    assert not lr_ticks.empty
    for label in lr_ticks["label"]:
        assert "e-0" in label  # scientific notation for a tiny magnitude

    assert axes_df["calibrated"].dtype == bool
    assert axes_df["calibrated"].all()


def test_calibrate_axis_falls_back_when_direction_is_degenerate() -> None:
    """A parameter nearly perpendicular to the plane still gets an axis."""
    import numpy as np

    axis_row, ticks = hpo_charts._calibrate_axis(
        "dead_param",
        pd.Series([1.0, 2.0, 3.0]),
        direction=np.array([0.0, 0.0]),
        mean=2.0,
        std=1.0,
        limit=5.0,
    )
    assert axis_row["parameter"] == "dead_param"
    assert not axis_row["calibrated"]
    assert ticks == []


def test_pca_frames_draws_an_axis_for_every_param() -> None:
    """No parameter may be dropped: a missing arrow reads as 'not searched'."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 30
    params = [f"param_{i}" for i in range(12)]
    df = pd.DataFrame({"trial": range(n), "train_loss": rng.uniform(0.01, 0.3, n)})
    for p in params:
        df[p] = rng.uniform(0.01, 1.0, n)

    _, axes_df, ticks_df, _ = hpo_charts._pca_frames(df, params, "train_loss")
    assert set(axes_df["parameter"]) == set(params)
    # Every axis must carry real-value ticks — that's the whole point of
    # calibration; an uncalibrated axis silently reverts to an arrow.
    assert set(ticks_df["parameter"]) == set(params)

    # Labels are pushed past their own axis end so they fan out, not collide.
    tip_r = np.hypot(axes_df["pc1"], axes_df["pc2"])
    label_r = np.hypot(axes_df["label_pc1"], axes_df["label_pc2"])
    assert bool((label_r > tip_r).all())


def test_param_delta_columns_cover_every_param() -> None:
    """Tooltip rows stay in fixed order, unchanged params marked with a dash."""

    names = ["lr", "dice_w", "blocks"]
    prev = pd.Series({"lr": 0.001, "dice_w": 0.5, "blocks": 4})
    curr = pd.Series({"lr": 0.002, "dice_w": 0.5, "blocks": 5})

    cells = hpo_charts._param_delta_columns(prev, curr, names)
    fields = hpo_charts._delta_fields(names)
    assert [k for k, _ in fields] == list(cells)
    assert cells["d0"] == "0.001 → 0.002"
    assert cells["d1"].startswith("—")  # unchanged
    assert cells["d2"] == "4 → 5"


def test_loss_gradient_scale_uses_quantiles_against_outliers() -> None:
    """A blown-up trial must not flatten the ramp for every ordinary trial."""

    losses = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 900.0])
    scale = hpo_charts._loss_gradient_scale(losses).to_dict()
    domain = scale["domain"]
    assert len(domain) == 5
    assert domain == sorted(domain)
    # Top anchor sits near the ordinary trials, not out at the 900 outlier.
    assert domain[-1] < 500
    assert scale["clamp"] is True


def test_loss_gradient_scale_handles_degenerate_losses() -> None:
    """Identical losses collapse every quantile; domain must stay increasing."""

    scale = hpo_charts._loss_gradient_scale(pd.Series([0.5] * 6)).to_dict()
    domain = scale["domain"]
    assert len(domain) == len(set(domain))
    assert domain == sorted(domain)


def test_trajectory_segments_pair_consecutive_trials() -> None:

    points = pd.DataFrame(
        {
            "trial": [0, 1, 2],
            "pc1": [0.0, 1.0, 2.0],
            "pc2": [0.0, 1.0, 0.5],
            "lr": [0.001, 0.002, 0.003],
            "train_loss": [0.05, 0.03, 0.04],
        }
    )
    segs = hpo_charts._trajectory_segments(points, ["lr"], "train_loss")
    assert len(segs) == 2
    assert list(segs["from_trial"]) == [0, 1]
    assert list(segs["to_trial"]) == [1, 2]
    # Loss improved 0.05 -> 0.03 on the first move.
    assert segs["loss_delta"].iloc[0] == pytest.approx(-0.02)
    assert "lr:" in segs["changes"].iloc[0]
