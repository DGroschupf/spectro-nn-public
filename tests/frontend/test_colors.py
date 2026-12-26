"""Run colour assignment.

Two runs drawn on the same axes must never share a colour — that is the whole
job of this module, and the hash-into-a-slot version it replaced failed it
roughly one comparison in ten.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from spectro_ui.services import colors

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestRunColorMap:
    def test_runs_shown_together_never_share_a_colour(self) -> None:
        labels = {f"run{i}": f"id-{i}" for i in range(len(colors.PALETTE))}

        assigned = colors.run_color_map(labels)

        assert len(set(assigned.values())) == len(colors.PALETTE)

    def test_colliding_ids_are_pushed_to_the_next_free_slot(self) -> None:
        """Two ids that hash to one slot are the case the old map got wrong."""
        by_slot: dict[int, list[str]] = {}
        for i in range(200):
            by_slot.setdefault(colors._preferred_slot(f"id-{i}"), []).append(f"id-{i}")
        collide = next(ids for ids in by_slot.values() if len(ids) >= 2)[:2]

        assigned = colors.run_color_map({"a": collide[0], "b": collide[1]})

        assert assigned["a"] != assigned["b"]

    def test_the_assignment_does_not_depend_on_dict_order(self) -> None:
        forward = colors.run_color_map({"a": "id-1", "b": "id-2", "c": "id-3"})
        backward = colors.run_color_map({"c": "id-3", "b": "id-2", "a": "id-1"})

        assert forward == backward

    def test_more_runs_than_palette_slots_still_colours_every_run(self) -> None:
        labels = {f"run{i:02d}": f"id-{i}" for i in range(len(colors.PALETTE) + 4)}

        assigned = colors.run_color_map(labels)

        assert set(assigned) == set(labels)

    def test_no_slot_is_grey(self) -> None:
        """A grey run is indistinguishable from a disabled or missing series."""
        for hex_color in colors.PALETTE:
            red, green, blue = colors._rgb(hex_color)
            assert max(red, green, blue) - min(red, green, blue) > 20, hex_color


class TestSourceColorMap:
    def test_the_input_series_keeps_the_run_hue(self) -> None:
        """The input overlay used to be desaturated toward grey, which read as
        "no data" rather than as the same run before correction."""
        assigned = colors.source_dashed_color_map({"runA": "id-1"})

        pred = colors._rgb(assigned["runA (pred)"])
        overlay = colors._rgb(assigned["runA (input)"])
        brightest = pred.index(max(pred))

        assert overlay[brightest] == max(overlay)
        assert sum(overlay) > sum(pred)  # paler, not greyer

    def test_pred_matches_the_plain_run_map(self) -> None:
        labels = {"runA": "id-1", "runB": "id-2"}

        base = colors.run_color_map(labels)
        paired = colors.source_dashed_color_map(labels)

        assert paired["runA (pred)"] == base["runA"]
        assert paired["runB (pred)"] == base["runB"]


class TestLighten:
    @pytest.mark.parametrize("amount", [0.0, 0.45, 1.0])
    def test_stays_a_valid_hex_colour(self, amount: float) -> None:
        assert len(colors.lighten("#4C78A8", amount)) == 7

    def test_full_amount_is_white(self) -> None:
        assert colors.lighten("#4C78A8", 1.0) == "#ffffff"


def test_theme_chart_colours_match_the_palette() -> None:
    """Charts that pass no explicit colour map fall back to the theme's
    categorical colours; if the two lists drift, one screen shows two
    palettes."""
    config = REPO_ROOT / "src" / "spectro_ui" / ".streamlit" / "config.toml"
    theme = tomllib.loads(config.read_text(encoding="utf-8"))["theme"]

    assert tuple(theme["chartCategoricalColors"]) == colors.PALETTE
