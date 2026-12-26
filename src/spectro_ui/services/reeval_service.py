"""Existing evaluations of catalog models, and re-scoring them without inference.

An evaluation lives in a model's run dir as ``checkpoints/evaluation/<split>/``:
``metrics.json`` + ``per_sample_metrics.json``, and — when the predictions
were exported — the prediction NPZs one level below
(``<split>/<source split>/*.npz``, see ``EvalSpec.npz_dir``). Re-scoring runs
``spectro eval-preds`` over those NPZs again with the model's own
``checkpoints/config.json``, so a change to the metric code reaches old
evaluations without re-running the network.

Nothing here calls Streamlit; the Evaluate page lists and launches.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from spectro_ui.config import METRICS_JSON_NAME
from spectro_ui.services.eval_jobs import EvalSpec

PER_SAMPLE_NAME = "per_sample_metrics.json"
"""What ``eval-preds`` and the evaluator write next to ``metrics.json``."""

HEADLINE_TERMS = (
    "lesion_each_rc_mean",
    "kidney_rc_mean",
    "body_rc_mean",
    "body_nmae",
    "false_positive",
)
"""Cohort ``objective_terms`` shown in the listing."""


@dataclass(frozen=True)
class ExistingEvaluation:
    """One ``checkpoints/evaluation/<split>`` folder of one model."""

    model_ref: str
    run_dir: Path
    eval_dir: Path
    preds_dir: Path | None
    """Folder holding the prediction NPZs; ``None`` when none were exported."""
    n_predictions: int
    scored_at: str
    headline: dict[str, float]

    @property
    def split(self) -> str:
        """The evaluation folder's name (``test``, ``val``)."""
        return self.eval_dir.name

    @property
    def metrics_path(self) -> Path:
        """The ``metrics.json`` a re-score rewrites."""
        return self.eval_dir / METRICS_JSON_NAME

    @property
    def config_path(self) -> Path | None:
        """The run's ``checkpoints/config.json``, when it was downloaded too."""
        path = self.run_dir / "checkpoints" / "config.json"
        return path if path.is_file() else None

    @property
    def rescorable(self) -> bool:
        """Whether prediction NPZs are here to score again."""
        return self.preds_dir is not None

    def spec(self, workers: int = 0) -> EvalSpec:
        """The metric-only evaluation that rewrites this folder's metrics."""
        if self.preds_dir is None:
            msg = f"{self.eval_dir} holds no prediction NPZs to re-score."
            raise ValueError(msg)
        return EvalSpec(
            source=str(self.preds_dir),
            metrics_path=self.metrics_path,
            model_ref=self.model_ref,
            workers=workers,
            config=self.config_path,
        )


def _predictions_dir(eval_dir: Path) -> tuple[Path | None, int]:
    """Where the evaluation's prediction NPZs are, and how many there are."""
    for folder in [*sorted(p for p in eval_dir.iterdir() if p.is_dir()), eval_dir]:
        n = sum(1 for _ in folder.glob("*.npz"))
        if n:
            return folder, n
    return None, 0


def _headline(metrics_path: Path) -> dict[str, float]:
    try:
        terms = (
            json.loads(metrics_path.read_text(encoding="utf-8")).get("objective_terms")
            or {}
        )
    except (OSError, ValueError, AttributeError):
        return {}
    return {
        k: float(terms[k])
        for k in HEADLINE_TERMS
        if isinstance(terms.get(k), int | float)
    }


def find_evaluations(run_dirs: dict[str, Path | None]) -> list[ExistingEvaluation]:
    """Every evaluation folder with a ``metrics.json`` under the given run dirs.

    *run_dirs* maps a catalog model id to its local run dir (``None`` or a
    missing dir is skipped: the run is not on this machine).
    """
    found: list[ExistingEvaluation] = []
    for model_ref, run_dir in run_dirs.items():
        root = run_dir / "checkpoints" / "evaluation" if run_dir else None
        if root is None or not root.is_dir():
            continue
        for eval_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            metrics = eval_dir / METRICS_JSON_NAME
            if not metrics.is_file():
                continue
            preds_dir, n = _predictions_dir(eval_dir)
            found.append(
                ExistingEvaluation(
                    model_ref=model_ref,
                    run_dir=run_dir,
                    eval_dir=eval_dir,
                    preds_dir=preds_dir,
                    n_predictions=n,
                    scored_at=time.strftime(
                        "%Y-%m-%d %H:%M", time.localtime(metrics.stat().st_mtime)
                    ),
                    headline=_headline(metrics),
                )
            )
    return found


def archive_metrics(evaluation: ExistingEvaluation) -> Path | None:
    """Copy the current metrics files to ``previous_<timestamp>/`` before a re-score.

    Returns the archive folder, or ``None`` when there was nothing to keep.
    """
    files = [
        evaluation.eval_dir / name for name in (METRICS_JSON_NAME, PER_SAMPLE_NAME)
    ]
    files = [f for f in files if f.is_file()]
    if not files:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(files[0].stat().st_mtime))
    target = evaluation.eval_dir / f"previous_{stamp}"
    target.mkdir(exist_ok=True)
    for f in files:
        shutil.copy2(f, target / f.name)
    return target
