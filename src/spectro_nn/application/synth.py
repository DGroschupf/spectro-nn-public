"""Generate a synthetic training corpus: phantom, forward model, archive.

``core.phantoms`` builds the anatomy and draws the activities,
``core.pvc_forward`` turns an activity map into the reconstruction a scanner
would produce, and ``io.synthetic_dataset`` writes the archives. Each is
testable without the others. This module owns the only thing a caller must get
right: the order. :class:`SynthSpec` defaults to the noise-free, exactly
invertible operator the grokking probe needs. What the analytic corpus does and
does not reproduce: docs/synthetic_pretraining.md, section 5.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from spectro_nn.core.phantoms import (
    COHORT_ACTIVITY,
    Phantom,
    build_phantom,
    timepoint_spec,
)
from spectro_nn.core.pvc_forward import (
    DEFAULT_VOXEL_MM,
    ForwardSpec,
    forward_project,
)
from spectro_nn.io.synthetic_dataset import (
    GeneratedCase,
    SplitSizes,
    case_seed,
    write_dataset,
)

logger = logging.getLogger(__name__)

#: Default volume. 96^3 at 4 mm is 384 mm per side — a torso cross-section with
#: room around it, small enough that a case generates in well under a second.
DEFAULT_SHAPE: tuple[int, int, int] = (96, 96, 96)


@dataclass(frozen=True)
class SynthSpec:
    """Everything one corpus is generated from.

    Frozen and JSON-representable: this object is the corpus's provenance and
    goes into the manifest verbatim. A synthetic dataset whose generation
    settings are lost cannot be compared against anything later.
    """

    n_cases: int = 64
    shape: tuple[int, int, int] = DEFAULT_SHAPE
    voxel_mm: tuple[float, float, float] = DEFAULT_VOXEL_MM
    #: Post-injection timepoints to draw activities from, cycled over the
    #: cases. The cohort's four decay stages span a 12x range in background
    #: activity, so a corpus built from one timepoint teaches one contrast
    #: regime; cycling all four matches the real dataset's spread.
    timepoints: tuple[str, ...] = ("t24", "t48", "t72", "t168")
    forward: ForwardSpec = field(default_factory=ForwardSpec)
    seed: int = 0
    #: Fractions, normalised and then floored to whole cases. Defaults mirror a
    #: conventional split; the remainder goes to train.
    split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)

    def __post_init__(self) -> None:
        if self.n_cases < 1:
            msg = f"n_cases must be at least 1, got {self.n_cases}"
            raise ValueError(msg)
        unknown = [t for t in self.timepoints if t not in COHORT_ACTIVITY]
        if unknown or not self.timepoints:
            msg = (
                f"timepoints must be a non-empty subset of "
                f"{sorted(COHORT_ACTIVITY)}; got {self.timepoints!r}"
            )
            raise ValueError(msg)
        if (
            any(f < 0.0 for f in self.split_fractions)
            or sum(self.split_fractions) <= 0.0
        ):
            msg = (
                "split_fractions must be non-negative and sum > 0, got "
                f"{self.split_fractions!r}"
            )
            raise ValueError(msg)

    @property
    def noise_free(self) -> bool:
        """True when the operator is exactly invertible up to int16 rounding.

        The grokking probe needs this; a pretraining corpus meant purely for
        transfer does not, and is more realistic without it.
        """
        return self.forward.counts_per_ml is None

    def as_meta(self) -> dict[str, Any]:
        """JSON-native form for the manifest."""
        return {
            "n_cases": self.n_cases,
            "shape": list(self.shape),
            "voxel_mm": list(self.voxel_mm),
            "timepoints": list(self.timepoints),
            "seed": self.seed,
            "split_fractions": list(self.split_fractions),
            "noise_free": self.noise_free,
            "forward": {
                "fwhm_mm": self.forward.fwhm_mm,
                "fwhm_mm_far": self.forward.fwhm_mm_far,
                "counts_per_ml": self.forward.counts_per_ml,
                "post_filter_fwhm_mm": self.forward.post_filter_fwhm_mm,
                "recovery_iterations": self.forward.recovery_iterations,
            },
        }


def case_ids(n_cases: int) -> list[str]:
    """Stable, zero-padded case ids.

    Padded so a directory listing sorts the way a human expects, and fixed
    width so the same index yields the same id whatever ``n_cases`` is — the
    split assignment hashes the id, so a changed id is a changed split.
    """
    return [f"phantom_{index:05d}" for index in range(n_cases)]


def split_sizes(n_cases: int, fractions: Sequence[float]) -> SplitSizes:
    """Whole-case split counts, with the rounding remainder given to train.

    Val and test are floored and each guaranteed at least one case whenever
    the corpus has three to give: a corpus with an empty validation split
    trains without a selection metric and fails late and confusingly, rather
    than here.
    """
    total = float(sum(fractions))
    val = int(n_cases * fractions[1] / total)
    test = int(n_cases * fractions[2] / total)
    if n_cases >= 3:
        val = max(val, 1)
        test = max(test, 1)
    train = n_cases - val - test
    if train < 1:
        msg = (
            f"{n_cases} case(s) cannot be split {tuple(fractions)!r} with a "
            f"non-empty train split; generate more cases or change the split."
        )
        raise ValueError(msg)
    return SplitSizes(train=train, val=val, test=test)


def _to_case(
    case_id: str, phantom: Phantom, recon: np.ndarray, spec: SynthSpec
) -> GeneratedCase:
    """Assemble the archive-ready case from a phantom and its reconstruction."""
    meta = dict(phantom.meta)
    meta["generator"] = spec.as_meta()
    return GeneratedCase(
        case_id=case_id,
        recon=recon,
        target=phantom.smi_map,
        rho=phantom.rho_map,
        segmentation=phantom.segmentation,
        body_mask=phantom.body_mask,
        lesion_maps=phantom.lesion_maps,
        voxel_mm=phantom.voxel_mm,
        meta=meta,
    )


def generate_cases(spec: SynthSpec) -> Iterator[GeneratedCase]:
    """Yield every case of a corpus, lazily.

    Lazy so a large corpus never holds more than one case in memory: at 96^3
    float32 a case is a few tens of megabytes, and materialising a thousand of
    them at once would be the only reason this needs a big machine.

    Each case's seed comes from its *id*, not from its position, so
    regenerating a subset reproduces exactly the same volumes.
    """
    ids = case_ids(spec.n_cases)
    for index, case_id in enumerate(ids):
        timepoint = spec.timepoints[index % len(spec.timepoints)]
        seed = case_seed(case_id, spec.seed)
        phantom = build_phantom(
            timepoint_spec(timepoint, spec.shape, spec.voxel_mm),
            seed=seed,
        )
        # The forward operator gets its own seed off the same derivation, so a
        # noisy corpus is reproducible too, and a case's noise does not change
        # when an unrelated case is added to the corpus.
        recon = forward_project(
            phantom.smi_map.astype("float64"),
            spec.voxel_mm,
            replace(spec.forward, seed=seed ^ 0x5F5F5F5F),
        )
        meta_case = _to_case(case_id, phantom, recon, spec)
        meta_case.meta["timepoint"] = timepoint
        meta_case.meta["case_seed"] = seed
        yield meta_case


def generate_corpus(root: Path, name: str, spec: SynthSpec) -> dict[str, list[Path]]:
    """Generate and write a full corpus; return ``{split: written paths}``.

    The one call a CLI needs. Logs the settings that decide whether the corpus
    answers the question it was made for — noise-free or not, and at what
    resolution — because those are the two that are easiest to get wrong and
    hardest to notice afterwards.
    """
    sizes = split_sizes(spec.n_cases, spec.split_fractions)
    logger.info(
        "Generating %d case(s) at %s voxels, %s mm, FWHM %.1f mm, %s, "
        "timepoints %s -> %s/%s (train %d / val %d / test %d)",
        spec.n_cases,
        spec.shape,
        spec.voxel_mm,
        spec.forward.fwhm_mm,
        "noise-free (exactly invertible)"
        if spec.noise_free
        else f"{spec.forward.counts_per_ml} counts/ml",
        ",".join(spec.timepoints),
        root,
        name,
        sizes.train,
        sizes.val,
        sizes.test,
    )
    written = write_dataset(root, name, generate_cases(spec), sizes)
    logger.info(
        "Wrote %d archive(s) to %s",
        sum(len(paths) for paths in written.values()),
        Path(root) / name,
    )
    return written
