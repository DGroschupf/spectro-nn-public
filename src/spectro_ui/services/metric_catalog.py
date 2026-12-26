"""What each evaluation metric means, which way is better, and its ideal value.

``metric_service.metric_direction`` used to answer "is up or down good?" by
matching tokens in the metric name.  That guesses wrong on the two metrics
where the token is misleading: ``cnr_match`` carries the ``cnr`` token (which
reads as *higher is better*) but is a ratio that should land on 1, and every
``<metric>_absdev`` companion carries the ``rc`` token (which reads as *close
to 1*) while it is a deviation whose ideal is 0.

This module holds the table instead of the guess.  A spec also carries the
*ideal* value, which the token heuristic never had — that is what lets a chart
draw a reference line and lets patients be ranked by distance from target
rather than by raw value.

Metric names combine a stem with modifiers (``rc`` → ``rc_lesionmap_hotcore``,
``nmae`` → ``nmae_smi``).  Lookup tries the full name first, then walks
progressively shorter token prefixes, so a modifier that nobody has written a
spec for still inherits the right family from its stem.
"""

from __future__ import annotations

from dataclasses import dataclass

# Direction vocabulary — shared with ``metric_service`` so the UI keeps one
# set of labels for "what counts as better".
LOWER = "lower"
HIGHER = "higher"
CLOSE_TO_1 = "close_to_1"
NEUTRAL = "neutral"

# Families group metrics that answer the same question, so the UI can offer
# "show me the recovery metrics" instead of an alphabetical list of 46 names.
ERROR = "error"
RECOVERY = "recovery"
DETECTION = "detection"
SIMILARITY = "similarity"
CONTRAST = "contrast"
ARTIFACT = "artifact"
CONSISTENCY = "consistency"
DESCRIPTIVE = "descriptive"

FAMILY_ORDER: tuple[str, ...] = (
    RECOVERY,
    ERROR,
    DETECTION,
    CONTRAST,
    SIMILARITY,
    ARTIFACT,
    CONSISTENCY,
    DESCRIPTIVE,
)

FAMILY_LABEL: dict[str, str] = {
    RECOVERY: "Recovery (quantification)",
    ERROR: "Error",
    DETECTION: "Detection / overlap",
    CONTRAST: "Contrast",
    SIMILARITY: "Image similarity",
    ARTIFACT: "Artifacts",
    CONSISTENCY: "Cohort consistency",
    DESCRIPTIVE: "Descriptive",
}


# Score bands.  A score is ``1 - distance/tolerance`` clipped to [0, 1], so
# thirds of the score are thirds of the tolerance: on target within a third of
# it, off target within two thirds, far off beyond that.  Splitting the one
# tolerance evenly is what keeps a badge auditable — "far off" means the
# median is more than two thirds of the way to the value at which the metric
# is unusable, and nothing else.
GOOD_SCORE = 2.0 / 3.0
FAIR_SCORE = 1.0 / 3.0

STATUS_GOOD = "good"
STATUS_FAIR = "fair"
STATUS_POOR = "poor"
STATUS_UNKNOWN = "unknown"


@dataclass(frozen=True)
class MetricSpec:
    """Everything the UI needs to render one metric correctly."""

    key: str
    label: str
    family: str
    direction: str
    ideal: float | None = None
    unit: str = ""
    blurb: str = ""
    #: Distance from ``ideal`` at which the metric stops being usable — the
    #: denominator of :meth:`score`, and the scale the good/fair/poor bands
    #: are thirds of.  Set it per metric wherever the domain has an opinion (a
    #: Dice of 0.4 is not the failure an RC of 0.4 is);
    #: :attr:`tolerance_or_default` covers the rest.
    tolerance: float | None = None

    @property
    def decimals(self) -> int:
        """Decimals shown: 1 for percentages, else 3."""
        return 1 if self.unit == "%" else 3

    def format(self, value: float) -> str:
        """Human-readable value with the metric's own unit."""
        if value != value:  # NaN
            return "—"
        return f"{value:.{self.decimals}f}{self.unit}"

    def distance_to_ideal(self, value: float) -> float:
        """|value - ideal|, or NaN when the metric has no fixed target."""
        if self.ideal is None or value != value:
            return float("nan")
        return abs(value - self.ideal)

    @property
    def tolerance_or_default(self) -> float:
        """How far from ideal counts as fully off target.

        The default is deliberately crude — it only has to keep an unlabelled
        metric on a sane 0–1 scale, not encode clinical meaning.  Percent
        metrics get half their range; everything else gets 0.3, which is the
        right order of magnitude for the ratios and normalized errors that
        make up almost the whole table.
        """
        if self.tolerance is not None:
            return self.tolerance
        return 50.0 if self.unit == "%" else 0.3

    def score(self, value: float) -> float:
        """0–1 score, 1.0 exactly on target, 0.0 a full tolerance away.

        This is what lets metrics that point up, down and at 1.0 share one
        axis.  Unlike a normalization against the other runs on screen, it is
        absolute: a single run still gets a meaningful shape, and adding a
        worse run does not move the better one's score.
        """
        distance = self.distance_to_ideal(value)
        if distance != distance:  # NaN — no target, or no value
            return float("nan")
        return max(0.0, 1.0 - distance / self.tolerance_or_default)

    def status(self, value: float) -> str:
        """``good`` / ``fair`` / ``poor`` band of :meth:`score`."""
        score = self.score(value)
        if score != score:
            return STATUS_UNKNOWN
        if score >= GOOD_SCORE:
            return STATUS_GOOD
        return STATUS_FAIR if score >= FAIR_SCORE else STATUS_POOR

    def gain(self, before: float, after: float) -> float:
        """How much ``after`` improved on ``before``. Positive = better.

        Normalizing every metric onto one "higher is better" scale is what
        lets a single chart rank patients across metrics that individually
        want to go up, go down, or land on 1.
        """
        if before != before or after != after:
            return float("nan")
        if self.ideal is not None:
            return abs(before - self.ideal) - abs(after - self.ideal)
        if self.direction == HIGHER:
            return after - before
        if self.direction == LOWER:
            return before - after
        return float("nan")


# ---------------------------------------------------------------------------
# The table.  Keys are metric names as they appear in ``metrics.json`` /
# ``per_sample_metrics.json`` after the organ token has been split off, so
# ``organ_metrics.kidney.rc_lesionmap`` looks up ``rc_lesionmap``.
# ---------------------------------------------------------------------------

_SPECS: dict[str, MetricSpec] = {
    # --- Recovery: the dosimetry quantity. 1.0 means the predicted activity
    # concentration in the region matches the truth. ---
    "rc": MetricSpec(
        "rc",
        "RC",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="Mean predicted activity in the region ÷ mean true activity.",
    ),
    "rc_seg": MetricSpec(
        "rc_seg",
        "RC (segmentation mask)",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="RC over the TotalSegmentator organ mask.",
    ),
    "rc_lesionmap": MetricSpec(
        "rc_lesionmap",
        "RC (lesion map)",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="RC over the hand-drawn lesion-map region — the dosimetry VOI.",
    ),
    "rc_voxel": MetricSpec(
        "rc_voxel",
        "RC voxelwise",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="Mean per-voxel ratio. Punishes local error that a "
        "region mean cancels out.",
    ),
    "rc_lesionmap_voxel": MetricSpec(
        "rc_lesionmap_voxel",
        "RC voxelwise (lesion map)",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="Per-voxel RC inside the lesion-map region.",
    ),
    "rc_hotcore": MetricSpec(
        "rc_hotcore",
        "RC hot core",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="RC of the hottest 1% of the region — where a saturating "
        "output shows up while the mean RC still reads ~1.",
    ),
    "rc_lesionmap_hotcore": MetricSpec(
        "rc_lesionmap_hotcore",
        "RC hot core (lesion map)",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="Hot-core RC inside the lesion-map region.",
    ),
    "rc_smi": MetricSpec(
        "rc_smi",
        "RC vs similarity map",
        RECOVERY,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="RC computed against the similarity-map reference volume "
        "instead of the raw target.",
    ),
    # --- Error ---
    "nmae": MetricSpec(
        "nmae",
        "NMAE",
        ERROR,
        LOWER,
        ideal=0.0,
        blurb="Mean |pred − target| inside the region, divided by mean "
        "|target|. Comparable across scans of different dose.",
    ),
    "nmae_map": MetricSpec(
        "nmae_map",
        "NMAE (lesion map)",
        ERROR,
        LOWER,
        ideal=0.0,
        blurb="NMAE restricted to the lesion-map region.",
    ),
    "nmae_smi": MetricSpec(
        "nmae_smi",
        "NMAE vs similarity map",
        ERROR,
        LOWER,
        ideal=0.0,
        blurb="NMAE against the similarity-map reference volume.",
    ),
    "mae": MetricSpec(
        "mae", "MAE", ERROR, LOWER, ideal=0.0, blurb="Unnormalized mean absolute error."
    ),
    "rmse": MetricSpec(
        "rmse",
        "RMSE",
        ERROR,
        LOWER,
        ideal=0.0,
        blurb="Squares errors before averaging, so a few big misses dominate.",
    ),
    # --- Detection / overlap ---
    "dice": MetricSpec(
        "dice",
        "Dice",
        DETECTION,
        HIGHER,
        ideal=1.0,
        blurb="Overlap between the region thresholded at 40% of its own "
        "predicted peak and the ground-truth lesion-map region.",
        # Dice runs 0–1 and a small lesion thresholded at 40% of its own peak
        # rarely clears 0.8 even when the activity is right: on target from
        # 0.77, off target from 0.53.  The default 0.3 would grade every
        # lesion run as far off.
        tolerance=0.7,
    ),
    "false_hotspot": MetricSpec(
        "false_hotspot",
        "False hotspot rate",
        DETECTION,
        LOWER,
        ideal=0.0,
        blurb="Predicted hot voxels that sit outside any true lesion — "
        "invented uptake.",
        # A rate, not a ratio: on target under 5% invented uptake, far off
        # past 10%.
        tolerance=0.15,
    ),
    # --- Contrast ---
    "cnr": MetricSpec(
        "cnr",
        "CNR",
        CONTRAST,
        HIGHER,
        blurb="Contrast-to-noise ratio of the region against its background.",
    ),
    "cnr_seg": MetricSpec(
        "cnr_seg",
        "CNR (segmentation mask)",
        CONTRAST,
        HIGHER,
        blurb="CNR over the TotalSegmentator organ mask.",
    ),
    "cnr_map": MetricSpec(
        "cnr_map",
        "CNR (lesion map)",
        CONTRAST,
        HIGHER,
        blurb="CNR over the lesion-map region.",
    ),
    "cnr_map_dilation": MetricSpec(
        "cnr_map_dilation",
        "CNR (dilated background)",
        CONTRAST,
        HIGHER,
        blurb="CNR against a dilated shell around the region rather than "
        "the whole body.",
    ),
    "cnr_smi": MetricSpec(
        "cnr_smi",
        "CNR vs similarity map",
        CONTRAST,
        HIGHER,
        blurb="CNR against the similarity-map reference volume.",
    ),
    "cnr_smi_dilation": MetricSpec(
        "cnr_smi_dilation",
        "CNR vs similarity map (dilated)",
        CONTRAST,
        HIGHER,
        blurb="Dilated-background CNR against the similarity-map reference.",
    ),
    # NOT a ratio, despite the name: evaluator.py:618 stores
    # ``|cnr_pred - cnr_target|``, an absolute DIFFERENCE whose ideal is 0.
    # The ``cnr`` token would read as higher-is-better; declaring CLOSE_TO_1
    # instead was equally wrong and worse in practice, because it badged a
    # perfect model (stored value 0.0) as "poor" and charted a 16x reduction
    # in mismatch as a regression. The optimizer (optimizer.py:1253) and
    # objective_service both charge it raw, i.e. lower-is-better — this spec
    # was the only consumer that disagreed.
    "cnr_match": MetricSpec(
        "cnr_match",
        "CNR mismatch",
        CONTRAST,
        LOWER,
        ideal=0.0,
        blurb="|predicted CNR - true CNR|. 0 means the model matched the "
        "region's contrast; larger means it lost or invented contrast.",
        # CNR is noisier than RC, so the same band would grade contrast
        # matching more harshly than the quantity it exists to support.
        tolerance=0.6,
    ),
    "contrast": MetricSpec(
        "contrast",
        "Contrast ratio",
        CONTRAST,
        NEUTRAL,
        blurb="mean(region) ÷ mean(background). A building block for CRC, "
        "not a score on its own — the target has its own value.",
    ),
    "contrast_recovery": MetricSpec(
        "contrast_recovery",
        "Contrast recovery",
        CONTRAST,
        CLOSE_TO_1,
        ideal=1.0,
        blurb="Predicted contrast ÷ true contrast.",
    ),
    # --- Similarity ---
    "ssim": MetricSpec(
        "ssim",
        "SSIM",
        SIMILARITY,
        HIGHER,
        ideal=1.0,
        blurb="Structural similarity over the whole volume.",
    ),
    "ssim_body": MetricSpec(
        "ssim_body",
        "SSIM (body)",
        SIMILARITY,
        HIGHER,
        ideal=1.0,
        blurb="Structural similarity restricted to the body mask, so empty "
        "air cannot inflate the score.",
        # On target from 0.90, far off below 0.80 — where the image is
        # visibly a different one.
        tolerance=0.3,
    ),
    "psnr": MetricSpec(
        "psnr", "PSNR", SIMILARITY, HIGHER, blurb="Peak signal-to-noise ratio."
    ),
    "vaa": MetricSpec(
        "vaa",
        "VAA",
        SIMILARITY,
        HIGHER,
        ideal=100.0,
        unit="%",
        blurb="Percent of voxels predicted within 5% of the true value.",
    ),
    "gaussblurred_gradient": MetricSpec(
        "gaussblurred_gradient",
        "Blurred-gradient error",
        SIMILARITY,
        LOWER,
        ideal=0.0,
        blurb="Edge-fidelity error after Gaussian smoothing — noise-robust "
        "structure agreement.",
    ),
    "pearson": MetricSpec(
        "pearson",
        "Pearson r",
        SIMILARITY,
        HIGHER,
        ideal=1.0,
        blurb="Linear correlation of predicted and true uptake. Blind to scale "
        "and offset — read it next to CCC, which is not.",
    ),
    "ccc": MetricSpec(
        "ccc",
        "CCC",
        SIMILARITY,
        HIGHER,
        ideal=1.0,
        blurb="Lin's concordance correlation: 1 only when prediction equals "
        "target. Correlation, global bias and a spread mismatch all lower it.",
    ),
    "wasserstein": MetricSpec(
        "wasserstein",
        "Wasserstein distance",
        SIMILARITY,
        LOWER,
        ideal=0.0,
        blurb="Distance between the predicted and true uptake histograms, "
        "normalized by mean true activity. Catches a compressed or shifted "
        "dynamic range that voxel errors can average away.",
    ),
    # --- Artifacts ---
    "leakage": MetricSpec(
        "leakage",
        "Background leakage",
        ARTIFACT,
        LOWER,
        ideal=0.0,
        blurb="Predicted signal outside the body, normalized by in-body "
        "activity. True activity there is zero, so anything is hallucinated.",
        # Stricter than the false-hotspot rate: the target is exactly zero
        # outside the body, so there is no partial-volume excuse for leakage.
        tolerance=0.12,
    ),
    "cov": MetricSpec(
        "cov",
        "Background noise (COV)",
        ERROR,
        LOWER,
        ideal=0.0,
        blurb="Std / mean of the image over the uniform tissue, a margin away "
        "from kidneys, lesions and the skin. The simulated truth is constant "
        "there, so the spread is noise. Compare against the input's value: "
        "the ratio is the noise reduction.",
    ),
    "overshoot": MetricSpec(
        "overshoot",
        "Overshoot outside organs",
        DETECTION,
        LOWER,
        ideal=0.0,
        blurb="Positive residual in body voxels that are neither kidney nor "
        "lesion, normalized by the target activity there — invented uptake "
        "where the RC terms ask for none. The search objective's "
        "false-positive term.",
        # Same reading as the false-hotspot rate it replaces.
        tolerance=0.15,
    ),
    # --- Descriptive ---
    "volume_ml": MetricSpec(
        "volume_ml",
        "Lesion volume",
        DESCRIPTIVE,
        NEUTRAL,
        unit=" mL",
        blurb="Size of the lesion VOI. Not a score — the axis you stratify "
        "recovery against.",
    ),
    "loss": MetricSpec("loss", "Loss", ERROR, LOWER, ideal=0.0),
}

_ABSDEV_SUFFIX = "_absdev"


def _absdev_spec(base: MetricSpec) -> MetricSpec:
    """Spec for the ``<metric>_absdev`` cohort companion of ``base``.

    The evaluator emits these alongside every RC-like aggregate: where the
    mean of a ratio lets one patient's overshoot cancel another's undershoot,
    ``mean_p |1 - value_p|`` does not.  Its ideal is 0 regardless of what the
    underlying metric's ideal is.
    """
    return MetricSpec(
        key=base.key + _ABSDEV_SUFFIX,
        label=f"{base.label} — cohort deviation",
        family=CONSISTENCY,
        direction=LOWER,
        ideal=0.0,
        blurb=f"Mean |1 − {base.label}| across patients. Unlike the plain "
        "mean, one patient's overshoot cannot cancel another's undershoot.",
        tolerance=base.tolerance,
    )


def _fallback_spec(metric: str) -> MetricSpec:
    return MetricSpec(
        key=metric,
        label=metric.replace("_", " "),
        family=DESCRIPTIVE,
        direction=NEUTRAL,
    )


def _strip_organ_prefix(name: str) -> str | None:
    """``body_nmae`` → ``nmae``; ``None`` when no region prefix is present.

    The radar and the evaluate-preds schema both hand over names that already
    carry their region (``kidney.rc_lesionmap`` → ``kidney_rc_lesionmap``), so
    a lookup that only knew bare metric names would classify every one of them
    as directionless.  Longest region first, so ``kidney_left_`` is not eaten
    by ``kidney_``.
    """
    # Per-lesion blocks are numbered (``lesion_3_volume_ml``), so they cannot
    # come from the fixed list — and they must be tried first, or the plain
    # ``lesion`` entry eats the prefix and leaves ``3_volume_ml`` behind.
    head, _, tail = name.partition("_")
    if head == "lesion" and tail:
        index, _, rest = tail.partition("_")
        if index.isdigit() and rest:
            return rest
    for organ in sorted(ORGAN_ORDER, key=len, reverse=True):
        prefix = f"{organ}_"
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix) :]
    return None


def _modifier_spec(name: str) -> MetricSpec | None:
    """Inherit from the longest known stem, for modifiers with no own entry."""
    tokens = name.split("_")
    for cut in range(len(tokens) - 1, 0, -1):
        prefix = "_".join(tokens[:cut])
        if prefix in _SPECS:
            base = _SPECS[prefix]
            return MetricSpec(
                key=name,
                label=f"{base.label} · {' '.join(tokens[cut:])}",
                family=base.family,
                direction=base.direction,
                ideal=base.ideal,
                unit=base.unit,
                blurb=base.blurb,
                tolerance=base.tolerance,
            )
    return None


def resolve(metric: str) -> MetricSpec:
    """Spec for a metric name, tolerating region prefixes and modifier suffixes.

    ``rc_lesionmap_smaller_5.0ml`` has no entry of its own; it resolves down
    to ``rc_lesionmap`` and inherits recovery/close-to-1/ideal 1.0.  A dotted
    or underscored region prefix (``kidney.rc``, ``body_nmae``) is stripped
    first.
    """
    name = metric.lower().replace(".", "_")
    if name.endswith(_ABSDEV_SUFFIX):
        return _absdev_spec(resolve(name[: -len(_ABSDEV_SUFFIX)]))
    if name in _SPECS:
        return _SPECS[name]
    bare = _strip_organ_prefix(name)
    if bare is not None and bare in _SPECS:
        return _SPECS[bare]
    spec = _modifier_spec(name)
    if spec is None and bare is not None:
        spec = _modifier_spec(bare)
    return spec if spec is not None else _fallback_spec(name)


# ---------------------------------------------------------------------------
# Organs / regions — display order and labels, so charts read anatomically
# instead of alphabetically ("background, body, bone, kidney" is not a
# meaningful order to scan).
# ---------------------------------------------------------------------------

ORGAN_ORDER: tuple[str, ...] = (
    "global",
    "body",
    "kidney",
    "kidney_left",
    "kidney_right",
    "lesion",
    "lesion_each",
    "region",
    "bone",
    "combined",
    "smi",
    "other",
    "background",
)

ORGAN_LABEL: dict[str, str] = {
    "global": "Whole volume",
    "body": "Body",
    "kidney": "Kidneys",
    "kidney_left": "Kidney (left)",
    "kidney_right": "Kidney (right)",
    "lesion": "Lesions",
    # Every lesion label scored on its own and pooled over the cohort,
    # size-weighted — the search objective's per-lesion term.
    "lesion_each": "Lesions (each)",
    "region": "Kidney ∪ lesion",
    "bone": "Bone",
    "combined": "Combined",
    "smi": "Similarity map",
    # Body minus kidneys minus lesions: where overshoot is a false hotspot.
    "other": "Other tissue",
    "background": "Outside body",
}

# Per-lesion blocks (``lesion_1``, ``lesion_2``, …) index lesions by their
# order within one patient, so ``lesion_1`` is a different lesion for every
# patient.  They are worth plotting against volume but never worth averaging
# across a cohort.
LESION_INSTANCE_PREFIX = "lesion_"


def is_lesion_instance(organ: str) -> bool:
    """True for per-lesion blocks like ``lesion_3`` (not the pooled ``lesion``)."""
    tail = organ.removeprefix(LESION_INSTANCE_PREFIX)
    return tail != organ and tail.isdigit()


def organ_label(organ: str) -> str:
    """Display name of an organ or lesion-instance key."""
    if organ in ORGAN_LABEL:
        return ORGAN_LABEL[organ]
    if is_lesion_instance(organ):
        return f"Lesion #{organ.removeprefix(LESION_INSTANCE_PREFIX)}"
    return organ.replace("_", " ")


def organ_sort_key(organ: str) -> tuple[int, str]:
    """Sort key placing known regions in anatomical order, others after."""
    if organ in ORGAN_ORDER:
        return (ORGAN_ORDER.index(organ), organ)
    return (len(ORGAN_ORDER), organ)


def sort_organs(organs: list[str]) -> list[str]:
    """Organs in display order (kidneys, lesions by number, rest)."""
    return sorted(organs, key=organ_sort_key)


def qualified_label(organ: str | None, metric: str) -> str:
    """``kidney`` + ``rc_lesionmap`` → 'Kidneys · RC (lesion map)'."""
    spec = resolve(metric)
    if not organ or organ == "global":
        return spec.label
    return f"{organ_label(organ)} · {spec.label}"


# ---------------------------------------------------------------------------
# Headline set — the metrics that decide whether a run is good for Lu-177
# kidney + lesion dosimetry.  Ordered by how the question is usually asked:
# is the activity right, is the error low, did it find the lesions, is the
# image sane.  Everything else stays reachable, just not on the front page.
# ---------------------------------------------------------------------------

HeadlineKey = tuple[str, str]

# Scalars written beside the organ blocks (ssim_body, vaa) are filed under
# ``global`` by ``metric_service``, so they address the same way as the rest.
HEADLINE: tuple[HeadlineKey, ...] = (
    ("kidney", "rc_lesionmap"),
    ("lesion", "rc_lesionmap"),
    ("lesion_each", "rc_absdev"),
    ("body", "nmae"),
    ("lesion", "dice"),
    ("kidney", "dice"),
    ("other", "overshoot"),
    ("lesion", "false_hotspot"),
    ("background", "leakage"),
    ("background", "cov"),
    ("global", "ssim_body"),
    ("global", "vaa"),
    ("bone", "rc_seg"),
)


def headline_defaults(available: set[HeadlineKey]) -> list[HeadlineKey]:
    """The headline pairs a source actually carries, in headline order."""
    return [pair for pair in HEADLINE if pair in available]
