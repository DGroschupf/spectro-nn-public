"""The version stamped into every prediction NPZ the pipeline writes.

A written-artifact vocabulary constant, not a use case: the inference
writer stamps it, and both the evaluator and the dosimetry reader check
it. Keeping it in ``core`` means a reader does not import the writer just
to learn what the number means.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# Stamped into every prediction NPZ so consumers can tell which preprocessing
# produced it. Bump on any change that alters the tensor handed to the network.
#
#   1 -> (unstamped) hand-rolled normalization in ``_stack_inputs``. It never
#        applied the CT clamp, so the ``rho_map`` channel reached the model as
#        raw Hounsfield units instead of ``(HU + 1000) / 3000``. Predictions
#        from this version are wrong and cannot be rescaled after the fact —
#        the files must be regenerated. See docs/inference-preprocessing-bug.md.
#   2 -> normalization delegated to
#        ``core.data.transforms.build_model_input_transforms``, shared with
#        training and evaluation.
INFERENCE_PREPROCESSING_VERSION = 2
PREPROCESSING_VERSION_KEY = "inference_preprocessing_version"


def observed_version(data: Mapping[str, object]) -> int:
    """Version stamped in a prediction archive; 1 when the stamp is absent.

    An unstamped archive predates the stamp, which is exactly version 1 — the
    one whose predictions are unrecoverable.
    """
    raw = data.get(PREPROCESSING_VERSION_KEY)
    if raw is None:
        return 1
    try:
        return int(np.asarray(raw).item())
    except (TypeError, ValueError):  # pragma: no cover - malformed stamp
        return 1


def stale_prediction_message(name: str, version: int) -> str | None:
    """Why a prediction of this version must not be scored, or ``None``.

    Shared by every reader of a prediction archive. It used to live only in the
    dosimetry reader, while this module's own docstring claimed "both the
    evaluator and the dosimetry reader check it" — so `spectro eval-preds`,
    the one command whose entire purpose is re-scoring already-saved
    predictions and therefore the most likely to be aimed at an old export,
    scored version-1 archives without a word.
    """
    if version >= INFERENCE_PREPROCESSING_VERSION:
        return None
    return (
        f"WARNING: {name} holds a prediction produced by preprocessing version "
        f"{version} (current is {INFERENCE_PREPROCESSING_VERSION}). The CT "
        "channel was fed to the network unnormalized, so this prediction is "
        "invalid and cannot be rescaled — regenerate it with the current "
        "pipeline (see docs/inference-preprocessing-bug.md)."
    )
