"""Canonical volume roles — the vocabulary the pipeline uses to name volumes.

Three namespaces refer to the same physical volumes:

1. **Roles** (this module): ``input``, ``target``, ``seg``, ``body_mask``,
   ``lesion_map`` — the keys every transform, loss and metric reads from a
   batch dict. Fixed; never configured.
2. **Disk keys**: the array names inside an NPZ archive or the file stems in a
   patient directory (``recon_act_conc``, ``smi_map``, ``segmentation_body``
   …). Configured per dataset via ``data.volumes`` (``DatasetSchema``).
3. **Derived keys**: ``{key}_norm_mean``, ``{key}_fg_indices`` … built with
   :func:`derived_key` from either of the above.

Torch-free and stdlib-only so the config layer can import it without paying
for the rest of ``spectro_nn.core``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final


class VolumeRole(StrEnum):
    """A canonical pipeline key. ``str(role) == role.value`` for dict access."""

    INPUT = "input"
    TARGET = "target"
    SEG = "seg"
    BODY_MASK = "body_mask"
    LESION_MAP = "lesion_map"


#: Roles loaded alongside the inputs for supervision (always required).
AUXILIARY_ROLES: Final[tuple[VolumeRole, ...]] = (
    VolumeRole.TARGET,
    VolumeRole.SEG,
    VolumeRole.BODY_MASK,
)

#: Label / mask roles: integer-valued, never intensity-normalized, and exempt
#: from the "all zero" content rule.
CATEGORICAL_ROLES: Final[frozenset[VolumeRole]] = frozenset(
    {VolumeRole.SEG, VolumeRole.BODY_MASK, VolumeRole.LESION_MAP}
)

#: Every disk key any site in the repo has ever used per role. Descriptive,
#: not prescriptive: the ordering is *not* a preference — each consumer keeps
#: its own priority order (pinned in ``tests/core/test_volume_role_registry.py``).
#: Used by the alias-drift test and by ``spectro check-data`` for hints.
DEFAULT_ROLE_ALIASES: Final[MappingProxyType[VolumeRole, tuple[str, ...]]] = (
    MappingProxyType(
        {
            VolumeRole.INPUT: (
                "input",
                "recon_act_conc",
                "recon_noiseless_act_conc",
                "recon_noisy_act_conc",
            ),
            VolumeRole.TARGET: ("target", "true_act_conc", "smi_map", "true"),
            VolumeRole.SEG: ("seg", "segmentation"),
            VolumeRole.BODY_MASK: ("body_mask", "segmentation_body"),
            VolumeRole.LESION_MAP: ("lesion_map", "lesion_maps"),
        }
    )
)


#: Disk keys for volumes the pipeline *writes* rather than reads. Deliberately
#: not a :class:`VolumeRole`: a role names something ``DatasetSchema`` can be
#: asked to provide, and no source dataset ships a prediction. Registered here
#: so the alias-drift test covers these tables too — without it, ``_evalpreds``
#: accepting ``pred`` and the dosimetry adapter accepting ``prediction`` drifted
#: apart unnoticed.
WRITTEN_KEY_ALIASES: Final[MappingProxyType[str, tuple[str, ...]]] = MappingProxyType(
    {"prediction": ("inference", "prediction", "pred")}
)


def written_aliases(name: str) -> tuple[str, ...]:
    """All disk keys ever written for ``name`` (see ``WRITTEN_KEY_ALIASES``)."""
    return WRITTEN_KEY_ALIASES[name]


def derived_key(role_or_key: str, suffix: str) -> str:
    """Build a derived batch key such as ``target_norm_mean``.

    ``suffix`` is given without the leading underscore. Accepts a
    :class:`VolumeRole` or any plain key (disk keys are used as batch keys for
    model inputs).
    """
    return f"{role_or_key}_{suffix}"


def known_aliases(role: VolumeRole) -> tuple[str, ...]:
    """All disk keys ever used for ``role`` (see ``DEFAULT_ROLE_ALIASES``)."""
    return DEFAULT_ROLE_ALIASES[role]


#: Roles the loader always pulls alongside the model inputs, as plain strings.
AUXILIARY_KEYS: Final[tuple[str, ...]] = tuple(r.value for r in AUXILIARY_ROLES)

#: The categorical roles the transform pipeline *always* loads, as plain
#: strings. Narrower than :data:`CATEGORICAL_ROLES`, which also covers
#: ``lesion_map`` — that one is loaded only when a config asks for it, so it
#: never appears in the pipeline's default interpolation/normalization sets.
PIPELINE_CATEGORICAL_KEYS: Final[frozenset[str]] = frozenset(
    {VolumeRole.SEG.value, VolumeRole.BODY_MASK.value}
)


def required_keys(model_input_keys: Sequence[str]) -> tuple[str, ...]:
    """Model inputs plus the auxiliary roles, de-duplicated, order preserved.

    The single definition of "which volumes must a split provide": the loader
    (``adapters.npz_nifti_adapter``) and the transform builders
    (``core.data.transforms``) both resolve their key set through here, so a
    new auxiliary role cannot reach one and miss the other.
    """
    return tuple(dict.fromkeys([*model_input_keys, *AUXILIARY_KEYS]))


def float_input_keys(
    model_input_keys: Sequence[str],
    categorical_keys: Collection[str],
) -> tuple[str, ...]:
    """Model inputs that carry intensities, i.e. the ones worth normalizing."""
    return tuple(key for key in model_input_keys if key not in categorical_keys)


def resolved_categorical_keys(categorical_keys: Collection[str] | None) -> set[str]:
    """The pipeline's categorical keys, widened by any caller-supplied extras."""
    if categorical_keys is None:
        return set(PIPELINE_CATEGORICAL_KEYS)
    return set(PIPELINE_CATEGORICAL_KEYS).union(categorical_keys)


def patient_id_from_path(path: Path, split_root: Path | None = None) -> str:
    """Patient identifier for a volume path, correct in both dataset layouts.

    Two layouts are in use (see ``adapters.npz_nifti_adapter._detect_format``):

    * ``<split>/<patient>/<role>.npz`` — the patient is the parent directory;
    * ``<split>/<patient>.npz`` (``npz_flat``) — the patient is the file stem,
      and the parent is the split directory itself.

    Taking ``path.parent.name`` unconditionally was right only for the first.
    On the flat layout every patient came back as the split directory's name,
    so per-patient tables — which the frontend pivots with ``aggfunc="mean"``
    — collapsed N patients into one averaged row, reinstating exactly the
    overshoot/undershoot cancellation the per-patient ``_absdev`` aggregates
    exist to prevent.

    ``split_root`` is what distinguishes the two; without it the parent name is
    returned, matching the historical behaviour.
    """
    if split_root is not None:
        try:
            if path.parent.resolve() == Path(split_root).resolve():
                return path.stem
        except OSError:  # pragma: no cover - unresolvable path, fall through
            pass
    return path.parent.name
