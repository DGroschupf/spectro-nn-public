"""Training loss read back from a job's log text."""

from __future__ import annotations

import re
from dataclasses import dataclass

import altair as alt
import pandas as pd


@dataclass(frozen=True)
class TrainingLossInfo:
    """Parsed training loss and progress from a job log."""

    loss: float
    epoch: int | None = None
    total_epochs: int | None = None
    phase: str | None = None
    trial: int | None = None


_EPOCH_LOSS_RE = re.compile(
    r"(?:\[(?P<phase>[^\]]+)\]\s+)?epoch\s+(?P<epoch>\d+)/(?P<total_epochs>\d+)"
    r"[^\n]*?\btrain_loss=(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_TRIAL_LOSS_RE = re.compile(
    r"\[trial\s+(?P<trial>\d+)\]\s+completed[^\n]*?\btrain_loss="
    r"(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_FINAL_LOSS_RE = re.compile(
    r"(?:Training complete|final_loss=)[^\n]*?\bfinal_loss="
    r"(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_CLI_FINISHED_LOSS_RE = re.compile(
    r"Training finished with loss=(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_GENERIC_TRAIN_LOSS_RE = re.compile(
    r"\btrain_loss=(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)


def _loss_from_line(line_str: str) -> TrainingLossInfo | None:
    """Parse one log line against every known loss pattern, richest first."""
    m = _EPOCH_LOSS_RE.search(line_str)
    if m:
        return TrainingLossInfo(
            loss=float(m.group("loss")),
            epoch=int(m.group("epoch")),
            total_epochs=int(m.group("total_epochs")),
            phase=m.group("phase"),
        )
    m_trial = _TRIAL_LOSS_RE.search(line_str)
    if m_trial:
        return TrainingLossInfo(
            loss=float(m_trial.group("loss")),
            trial=int(m_trial.group("trial")),
        )
    for pattern in (_FINAL_LOSS_RE, _CLI_FINISHED_LOSS_RE, _GENERIC_TRAIN_LOSS_RE):
        hit = pattern.search(line_str)
        if hit:
            return TrainingLossInfo(loss=float(hit.group("loss")))
    return None


def extract_training_loss(text: str) -> TrainingLossInfo | None:
    """Extract the most recent training total loss and epoch progress from log text.

    Scans log lines in reverse (newest first). Recognises epoch logs
    (``[train] epoch 5/100 train_loss=0.0123``), HPO trial completions, and
    final loss summaries.
    """
    if not text:
        return None
    for line in reversed(text.splitlines()):
        line_str = line.strip()
        if not line_str:
            continue
        info = _loss_from_line(line_str)
        if info is not None:
            return info
    return None


def extract_loss_history(text: str) -> pd.DataFrame:
    """Extract chronological loss progression from log text for graphing.

    Returns a DataFrame containing ['epoch', 'train_loss'] (or ['trial', 'train_loss']),
    sorted by progression with duplicates removed.
    """
    if not text:
        return pd.DataFrame()

    epoch_rows: list[dict[str, float | int]] = []
    trial_rows: list[dict[str, float | int]] = []
    generic_rows: list[dict[str, float | int]] = []

    for line in text.splitlines():
        line_str = line.strip()
        if not line_str:
            continue
        m_epoch = _EPOCH_LOSS_RE.search(line_str)
        if m_epoch:
            epoch_rows.append(
                {
                    "epoch": int(m_epoch.group("epoch")),
                    "train_loss": float(m_epoch.group("loss")),
                }
            )
            continue
        m_trial = _TRIAL_LOSS_RE.search(line_str)
        if m_trial:
            trial_rows.append(
                {
                    "trial": int(m_trial.group("trial")),
                    "train_loss": float(m_trial.group("loss")),
                }
            )
            continue
        m_gen = _GENERIC_TRAIN_LOSS_RE.search(line_str)
        if m_gen:
            generic_rows.append(
                {
                    "step": len(generic_rows) + 1,
                    "train_loss": float(m_gen.group("loss")),
                }
            )

    if epoch_rows:
        df = pd.DataFrame(epoch_rows)
        return df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")
    if trial_rows:
        df = pd.DataFrame(trial_rows)
        return df.drop_duplicates(subset=["trial"], keep="last").sort_values("trial")
    if len(generic_rows) > 1:
        return pd.DataFrame(generic_rows)
    return pd.DataFrame()


def build_loss_chart(
    loss_df: pd.DataFrame,
    x_col: str = "epoch",
    scale_type: str = "Log",
    height: int = 200,
) -> alt.Chart:
    """Build an Altair line chart for loss progression with log/linear scale support."""
    plot_df = loss_df.copy()
    is_log = (
        scale_type.lower() == "log"
        and "train_loss" in plot_df.columns
        and (plot_df["train_loss"] > 0).all()
    )
    y_scale = alt.Scale(type="log") if is_log else alt.Scale(zero=False)
    y_title = "Loss (log scale)" if is_log else "Loss (linear scale)"

    return (
        alt.Chart(plot_df)
        .mark_line(
            point=alt.OverlayMarkDef(size=25, filled=True),
            strokeWidth=2,
        )
        .encode(
            x=alt.X(
                f"{x_col}:Q",
                title=x_col.capitalize(),
                axis=alt.Axis(tickMinStep=1),
            ),
            y=alt.Y(
                "train_loss:Q",
                title=y_title,
                scale=y_scale,
            ),
            tooltip=[
                alt.Tooltip(f"{x_col}:Q", title=x_col.capitalize()),
                alt.Tooltip("train_loss:Q", title="Train loss", format=".6f"),
            ],
        )
        .properties(height=height)
        .interactive(bind_y=False)
    )
