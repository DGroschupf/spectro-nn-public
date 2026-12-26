"""Pure dataset-validation rules (torch-free, numpy-only, no I/O).

Each rule takes already-loaded facts (available keys, header shapes, arrays)
and returns ``DatasetIssue`` records; it never opens a file. Layout discovery
and array loading live in ``adapters/dataset_inspector.py``; policy and the
hard-fail decision live in ``application/data_precheck.py``.

The rules are the promoted form of the old root ``check_dataset.py`` script,
re-keyed by *role* so they work for any ``data.volumes`` schema instead of
one hardcoded key set.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from spectro_nn.core.volume_roles import VolumeRole


class Severity(StrEnum):
    """Issue severity; a warning blocks only under ``data.check.fail_on_warning``."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class DatasetIssue:
    """One finding about one patient (or a whole split when ``patient`` is None)."""

    severity: Severity
    code: str
    split: str
    patient: str | None
    message: str

    def render(self) -> str:
        """One log line: ``[SEVERITY] split/patient: message``."""
        where = f"{self.split}/{self.patient}" if self.patient else self.split
        return f"[{self.severity.value.upper()}] {where}: {self.message}"


@dataclass(frozen=True)
class ContentPolicy:
    """Knobs for the content rules (from ``data.check`` + ``cropping``)."""

    expected_ndim: int = 3
    kidney_labels: tuple[int, ...] = (2, 3)
    require_kidney_labels: bool = True
    require_non_empty_body_mask: bool = True
    #: Disk keys allowed to be all-zero (labels/masks); everything else is
    #: flagged when ``max == min == 0``.
    allow_all_zero_keys: frozenset[str] = field(default_factory=frozenset)
    #: Optional ``(lo, hi)``: WARNING when the target has no voxel in range.
    target_value_range: tuple[float, float] | None = None
    #: Disk key normalized by a clamp-and-rescale window (the
    #: ``input_normalization.ct`` channel) and that window, so the check can
    #: catch a window configured in the wrong unit.
    clamp_window_key: str | None = None
    clamp_window: tuple[float, float] | None = None
    #: Fraction of the window the data must span before it counts as informative.
    min_window_coverage: float = 0.05
    #: Mean clamp displacement (as a fraction of the window) tolerated before
    #: the clamping counts as signal loss rather than a rectified noise floor.
    max_clip_distortion: float = 0.02


@dataclass(frozen=True)
class SplitInspection:
    """What an inspector saw for one split."""

    split: str
    patients_seen: int
    patients_content_checked: int
    issues: tuple[DatasetIssue, ...]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


#: NPZ contract versions this training code understands. spectro writes the
#: version into every archive (``schema_version``); bump both sides together
#: when keys, shapes or dtypes change.
SUPPORTED_NPZ_SCHEMA_VERSIONS: frozenset[int] = frozenset({1})


def check_npz_schema_version(
    version: int | None,
    *,
    split: str,
    patient: str,
    supported: frozenset[int] = SUPPORTED_NPZ_SCHEMA_VERSIONS,
) -> list[DatasetIssue]:
    """Validate the archive's ``schema_version`` against the supported set.

    ``None`` — an unversioned archive (written before spectro stamped the
    contract, or a hand-made phantom) — passes: the key and shape checks
    still apply to it individually. A version outside *supported* is an
    ERROR: the producer changed the contract and this code has not caught up.
    """
    if version is None:
        return []
    if version not in supported:
        return [
            DatasetIssue(
                Severity.ERROR,
                "npz_schema_unsupported",
                split,
                patient,
                f"schema_version {version} is not supported (supported: "
                f"{sorted(supported)}); update spectro-nn or regenerate the "
                "dataset with a matching spectro",
            )
        ]
    return []


def check_required_keys(
    available: Iterable[str],
    required: Sequence[str],
    *,
    split: str,
    patient: str,
) -> list[DatasetIssue]:
    """ERROR ``missing_key`` for every required key absent from ``available``."""
    present = set(available)
    return [
        DatasetIssue(
            Severity.ERROR,
            "missing_key",
            split,
            patient,
            f"missing key '{key}' (available: {sorted(present)})",
        )
        for key in required
        if key not in present
    ]


def check_shapes_agree(
    shapes: Mapping[str, tuple[int, ...]],
    *,
    expected_ndim: int = 3,
    split: str,
    patient: str,
) -> list[DatasetIssue]:
    """ERROR ``shape_mismatch`` when the ``expected_ndim``-D volumes differ.

    Driven by header-only shapes; arrays of another rank are reported by
    :func:`check_array` (``wrong_ndim``) and ignored here.
    """
    volumetric = {k: s for k, s in shapes.items() if len(s) == expected_ndim}
    if len(set(volumetric.values())) <= 1:
        return []
    listing = ", ".join(f"{k}={s}" for k, s in volumetric.items())
    return [
        DatasetIssue(
            Severity.ERROR,
            "shape_mismatch",
            split,
            patient,
            f"shape mismatch: {listing}",
        )
    ]


def check_array(
    key: str,
    array: np.ndarray,
    policy: ContentPolicy,
    *,
    split: str,
    patient: str,
) -> list[DatasetIssue]:
    """Check one array's ``ndim`` (short-circuits), NaN, Inf and all-zero content."""
    if array.ndim != policy.expected_ndim:
        return [
            DatasetIssue(
                Severity.ERROR,
                "wrong_ndim",
                split,
                patient,
                f"'{key}' has ndim={array.ndim}, expected {policy.expected_ndim}",
            )
        ]
    issues: list[DatasetIssue] = []
    if np.isnan(array).any():
        issues.append(
            DatasetIssue(Severity.ERROR, "nan", split, patient, f"NaN in '{key}'")
        )
    if np.isinf(array).any():
        issues.append(
            DatasetIssue(Severity.ERROR, "inf", split, patient, f"Inf in '{key}'")
        )
    if key not in policy.allow_all_zero_keys and array.size and not array.any():
        issues.append(
            DatasetIssue(
                Severity.ERROR, "all_zero", split, patient, f"'{key}' is all zero"
            )
        )
    return issues


def check_segmentation_labels(
    array: np.ndarray,
    kidney_labels: Sequence[int],
    *,
    split: str,
    patient: str,
    key: str = "seg",
) -> list[DatasetIssue]:
    """ERROR ``missing_kidney_labels`` when any kidney label is absent."""
    present = set(np.unique(array).astype(int).tolist())
    missing = sorted(set(kidney_labels) - present)
    if not missing:
        return []
    return [
        DatasetIssue(
            Severity.ERROR,
            "missing_kidney_labels",
            split,
            patient,
            f"'{key}' lacks kidney labels {missing} (present: {sorted(present)[:12]})",
        )
    ]


def check_body_mask_non_empty(
    array: np.ndarray, *, split: str, patient: str, key: str = "body_mask"
) -> list[DatasetIssue]:
    """ERROR ``empty_body_mask`` when no voxel is > 0."""
    if (array > 0).any():
        return []
    return [
        DatasetIssue(
            Severity.ERROR,
            "empty_body_mask",
            split,
            patient,
            f"'{key}' body mask is empty",
        )
    ]


def check_value_range_coverage(
    array: np.ndarray,
    value_range: tuple[float, float],
    *,
    split: str,
    patient: str,
    key: str = "target",
) -> list[DatasetIssue]:
    """WARNING ``value_range_gap`` when no voxel falls inside ``value_range``."""
    lo, hi = value_range
    if ((array >= lo) & (array <= hi)).any():
        return []
    return [
        DatasetIssue(
            Severity.WARNING,
            "value_range_gap",
            split,
            patient,
            f"'{key}' has no voxel in [{lo}, {hi}] "
            f"(range: [{float(array.min()):.1f}, {float(array.max()):.1f}])",
        )
    ]


def check_normalization_window(
    array: np.ndarray,
    window: tuple[float, float],
    *,
    split: str,
    patient: str,
    key: str,
    min_window_coverage: float = 0.05,
    max_clip_distortion: float = 0.02,
) -> list[DatasetIssue]:
    """WARNINGs when a clamp-and-rescale window does not fit the data's unit.

    ``ClampNormalizeKeysd`` maps ``[lo, hi] -> [0, 1]``. Two ways that goes
    wrong, both silent at training time:

    * ``norm_window_collapsed`` — the volume spans only a sliver of the window
      (a HU window ``[-1000, 2000]`` over a density map in g/mL puts every
      voxel inside ``[0.333, 0.334]``), so the channel is effectively constant
      and carries no signal.
    * ``norm_window_clipping`` — clamping moves the data far enough to destroy
      signal. Measured as the *mean displacement* onto the rails, not the count
      of clamped voxels: a density map whose air background dithers to -0.03
      g/mL has ~80% of its voxels below a ``[0, 2.7]`` window, yet each moves
      1% of the window — a rectified noise floor, not lost signal. An HU volume
      under that same window moves by hundreds of percent.
    """
    lo, hi = float(window[0]), float(window[1])
    span = hi - lo
    if span <= 0.0 or array.size == 0:
        return []
    data_lo, data_hi = float(array.min()), float(array.max())
    coverage = max(min(data_hi, hi) - max(data_lo, lo), 0.0) / span
    excess = np.maximum(np.maximum(lo - array, array - hi), 0.0)
    clipped = float(np.count_nonzero(excess)) / array.size
    distortion = float(excess.mean()) / span

    issues: list[DatasetIssue] = []
    if coverage < min_window_coverage:
        issues.append(
            DatasetIssue(
                # A constant input channel is not a warning: the network cannot
                # learn from it and the run would silently be single-channel.
                Severity.ERROR,
                "norm_window_collapsed",
                split,
                patient,
                f"'{key}' spans [{data_lo:.4g}, {data_hi:.4g}] but is normalized "
                f"with the window [{lo:g}, {hi:g}]: after scaling, the channel "
                f"varies over only {coverage:.2%} of [0, 1] — a near-constant "
                f"input. Set input_normalization.ct.min_val/max_val to the unit "
                f"'{key}' is actually stored in.",
            )
        )
    if distortion > max_clip_distortion:
        issues.append(
            DatasetIssue(
                Severity.WARNING,
                "norm_window_clipping",
                split,
                patient,
                f"'{key}' has {clipped:.1%} of voxels outside the normalization "
                f"window [{lo:g}, {hi:g}] (range: [{data_lo:.4g}, {data_hi:.4g}]); "
                f"clamping them onto 0/1 moves the volume by {distortion:.1%} of "
                f"the window on average. Set input_normalization.ct.min_val/max_val "
                f"to the unit '{key}' is actually stored in.",
            )
        )
    return issues


def check_patient_content(
    arrays: Mapping[str, np.ndarray],
    role_keys: Mapping[str, str],
    policy: ContentPolicy,
    *,
    split: str,
    patient: str,
) -> list[DatasetIssue]:
    """Run every content rule for one patient.

    ``arrays`` maps disk key → array; ``role_keys`` maps role (``seg``,
    ``body_mask``, ``target`` …) → disk key so the role-specific rules know
    which array to look at. Role rules are skipped for arrays that already
    failed the ndim check or are absent (a missing key is reported by
    :func:`check_required_keys`).
    """
    issues: list[DatasetIssue] = []
    healthy: set[str] = set()
    for key, array in arrays.items():
        found = check_array(key, array, policy, split=split, patient=patient)
        issues.extend(found)
        if not any(i.code == "wrong_ndim" for i in found):
            healthy.add(key)

    seg_key = role_keys.get(VolumeRole.SEG.value)
    if policy.require_kidney_labels and seg_key in healthy:
        issues.extend(
            check_segmentation_labels(
                arrays[seg_key],
                policy.kidney_labels,
                split=split,
                patient=patient,
                key=seg_key,
            )
        )
    body_key = role_keys.get(VolumeRole.BODY_MASK.value)
    if policy.require_non_empty_body_mask and body_key in healthy:
        issues.extend(
            check_body_mask_non_empty(
                arrays[body_key], split=split, patient=patient, key=body_key
            )
        )
    target_key = role_keys.get(VolumeRole.TARGET.value)
    if policy.target_value_range is not None and target_key in healthy:
        issues.extend(
            check_value_range_coverage(
                arrays[target_key],
                policy.target_value_range,
                split=split,
                patient=patient,
                key=target_key,
            )
        )
    window_key = policy.clamp_window_key
    if policy.clamp_window is not None and window_key in healthy:
        issues.extend(
            check_normalization_window(
                arrays[window_key],
                policy.clamp_window,
                split=split,
                patient=patient,
                key=str(window_key),
                min_window_coverage=policy.min_window_coverage,
                max_clip_distortion=policy.max_clip_distortion,
            )
        )
    return issues


def sample_evenly(names: Sequence[str], count: int) -> list[str]:
    """``count`` names spread evenly over ``names`` (sorted), first and last kept.

    A sample that spans the cohort catches drift between early and late
    patients; always taking the first N would not.
    """
    ordered = sorted(names)
    if count <= 0:
        return []
    if count >= len(ordered):
        return ordered
    if count == 1:
        return [ordered[0]]
    positions = np.linspace(0, len(ordered) - 1, num=count)
    return [ordered[round(p)] for p in dict.fromkeys(positions.round().tolist())]
