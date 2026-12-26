"""Stable, distinguishable color assignment for runs across all pages.

Two properties matter and pull against each other: a run should keep the same
color everywhere it appears (so a legend learned on one page still reads on the
next), and two runs shown together must never share one.  Hashing a run id into
a palette slot gives the first and loses the second — with a ten-slot palette,
two runs collide about 10% of the time, and a comparison of two identically
coloured lines is unreadable.

:func:`run_color_map` therefore hashes for the *preferred* slot and walks to the
next free one on a collision, so a set of runs is always drawn in distinct
colors while each run keeps its color as long as the set does not change.
"""

from __future__ import annotations

import hashlib

# Categorical palette (Vega "tableau10", grey removed).  Every entry is
# saturated enough to read on both the light and the dark Streamlit theme, and
# no two neighbours collapse under the common forms of colour blindness.
# Mirrored in ``.streamlit/config.toml`` as ``chartCategoricalColors`` so charts
# that do *not* pass an explicit map still land in the same family.
PALETTE: tuple[str, ...] = (
    "#4C78A8",  # blue
    "#F58518",  # orange
    "#54A24B",  # green
    "#E45756",  # red
    "#B279A2",  # purple
    "#72B7B2",  # teal
    "#EECA3B",  # yellow
    "#FF9DA6",  # pink
    "#9D755D",  # brown
    "#7F3C8D",  # violet
)

# Status colors for "how far is this from the metric's ideal".  These are the
# hex twins of the Streamlit named colors used for ``st.metric(delta_color=…)``
# and ``st.badge(color=…)``, so a tile and its chart agree.
STATUS_COLOR: dict[str, str] = {
    "good": "#2E9E5B",
    "fair": "#D98324",
    "poor": "#D64545",
    "unknown": "#8C8C8C",
}

#: ``st.metric(delta_color=…)`` / ``st.badge(color=…)`` name per status.
STATUS_STREAMLIT_COLOR: dict[str, str] = {
    "good": "green",
    "fair": "orange",
    "poor": "red",
    "unknown": "gray",
}

STATUS_LABEL: dict[str, str] = {
    "good": "on target",
    "fair": "off target",
    "poor": "far off",
    "unknown": "no target",
}


def _preferred_slot(run_id: str) -> int:
    return hashlib.md5(run_id.encode("utf-8")).digest()[0] % len(PALETTE)


def run_color_map(run_id_by_label: dict[str, str]) -> dict[str, str]:
    """Plotly-style discrete color map keyed by display label, collision-free.

    Labels are assigned in sorted order so the result depends only on the set
    of runs, not on the order the caller happened to build the dict in.
    """
    taken: dict[int, str] = {}
    out: dict[str, str] = {}
    for label in sorted(run_id_by_label):
        run_id = run_id_by_label[label]
        start = _preferred_slot(run_id)
        for offset in range(len(PALETTE)):
            slot = (start + offset) % len(PALETTE)
            if slot not in taken:
                break
        else:  # more runs than palette slots — reuse from the top
            slot = start
        taken[slot] = label
        out[label] = PALETTE[slot]
    return out


def source_dashed_color_map(
    run_id_by_label: dict[str, str],
) -> dict[str, str]:
    """Color map for ``{label} (pred|input)`` series keys.

    The prediction keeps the run's color; the uncorrected input gets a paler
    tint of *the same hue* rather than a grey, so a chart that overlays both
    still reads as one run in two states instead of one run beside a
    colourless blob.
    """
    base_by_label = run_color_map(run_id_by_label)
    out: dict[str, str] = {}
    for label, base in base_by_label.items():
        out[f"{label} (pred)"] = base
        out[f"{label} (input)"] = lighten(base, 0.45)
    return out


def lighten(hex_color: str, amount: float) -> str:
    """Mix ``hex_color`` toward white by ``amount`` (0 = unchanged, 1 = white)."""
    red, green, blue = _rgb(hex_color)
    mix = lambda channel: round(channel + (255 - channel) * amount)  # noqa: E731
    return f"#{mix(red):02x}{mix(green):02x}{mix(blue):02x}"


def with_alpha(hex_color: str, alpha: float) -> str:
    """``rgba()`` string for fills that must not hide what sits behind them."""
    red, green, blue = _rgb(hex_color)
    return f"rgba({red},{green},{blue},{alpha:g})"


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return (
        int(value[0:2], 16),
        int(value[2:4], 16),
        int(value[4:6], 16),
    )
