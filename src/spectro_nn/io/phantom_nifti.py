"""Write a generated phantom as the folder the sibling repo's ``phantom_prep`` reads.

Three conventions are enforced here because each fails quietly: the file names
(:data:`FILE_NAMES`) assign each volume its role; the disk axis order is
canonical ``(x, y, z)`` with ``z = 0`` at the feet (:func:`_to_disk`); and the
grid must be 4 mm isotropic, so any other spacing is refused. ``phantom.json``
records ``Phantom.meta`` and the ``PhantomSpec``, so a case can be regenerated.
Details: docs/synthetic_pretraining.md (Digital phantoms for the SIMIND chain).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from spectro_nn.core.phantoms import Phantom, PhantomSpec

logger = logging.getLogger(__name__)

FILE_NAMES: dict[str, str] = {
    "smi_map": "smi_map.nii.gz",
    "ct": "ct.nii.gz",
    "rho_map": "rho_map.nii.gz",
    "lesion_maps": "lesion_maps.nii.gz",
    "segmentation": "segmentation.nii.gz",
    "body_mask": "body_mask.nii.gz",
}
"""Role -> file name, and role -> :class:`Phantom` attribute: the keys are the
values of the sibling's ``MapRole`` enum, so the same string names the stage
config key, the ingested modality and the field read off the phantom.

``phantom_prep`` requires ``smi_map`` plus either ``rho_map`` or ``ct``; the
rest it takes when present and derives otherwise. All six are written anyway —
``mu_map`` is the one deliberate omission, because deriving it from the density
is the stage's job and a second opinion on the attenuation would only be
another thing that can disagree.
"""

DTYPES: dict[str, type[np.generic]] = {
    "smi_map": np.int16,
    "ct": np.int16,
    "rho_map": np.float32,
    "lesion_maps": np.int16,
    "segmentation": np.int16,
    "body_mask": np.uint8,
}
"""On-disk dtype per role, enforced rather than assumed.

nibabel takes the NIfTI datatype from the array it is handed, so a mask that
arrived as ``bool`` or a label map widened to ``int64`` by an indexing
expression is written with that datatype and read back with it. SIMIND's
source map is int16 kBq/ml; the narrowing belongs at the boundary.
"""

META_NAME = "phantom.json"

META_KEY = "phantom_json"
"""Key under which :func:`write_phantom` returns the provenance document.

Not a ``MapRole``: it is in the returned mapping so a caller copying a case
elsewhere moves the provenance with it instead of leaving it behind.
"""

TARGET_SPACING_MM: float = 4.0
"""Mirrors ``co_registration_default.yaml``'s ``target_isotropic_spacing_mm``.

Restated rather than imported — the sibling repo is not a dependency of this
one — and pinned by a test against the value in the module docstring.
"""

#: Spacings are compared against the target with a tolerance, because a
#: spacing that has been through a float round-trip is not bit-equal to 4.0.
_SPACING_TOL_MM: float = 1e-6

ORIENTATION = "zyx_cranial_first -> xyz_feet_first"
"""Recorded in ``phantom.json``: the one fact a reader cannot recover from the
files, because a flipped volume is still a valid volume."""


def _grid(voxel_mm: Sequence[float]) -> tuple[float, float, float]:
    """Validate the phantom's spacing against the grid the chain expects."""
    spacing = tuple(float(v) for v in voxel_mm)
    if len(spacing) != 3:
        msg = f"voxel_mm must be three spacings (z, y, x), got {voxel_mm!r}"
        raise ValueError(msg)
    if any(abs(v - TARGET_SPACING_MM) > _SPACING_TOL_MM for v in spacing):
        msg = (
            f"phantom grid is {spacing} mm, but the chain's co_registration "
            f"resamples to {TARGET_SPACING_MM} mm isotropic "
            "(target_isotropic_spacing_mm). Writing another grid means the "
            "int16 activity map and the label maps are interpolated before "
            "the simulation sees them; generate the phantom at "
            f"{TARGET_SPACING_MM} mm instead."
        )
        raise ValueError(msg)
    return spacing[0], spacing[1], spacing[2]


def _volumes(phantom: Phantom) -> dict[str, np.ndarray]:
    """Every role's array, narrowed to its on-disk dtype and shape-checked."""
    arrays: dict[str, np.ndarray] = {}
    for role in FILE_NAMES:
        volume = np.asarray(getattr(phantom, role))
        if volume.ndim != 3:
            msg = f"{role} must be a 3-D (z, y, x) volume, got shape {volume.shape}"
            raise ValueError(msg)
        arrays[role] = volume.astype(DTYPES[role], copy=False)

    shapes = {role: volume.shape for role, volume in arrays.items()}
    if len(set(shapes.values())) != 1:
        msg = f"all phantom volumes must share one grid, got {shapes}"
        raise ValueError(msg)
    return arrays


def _affine(voxel_mm: tuple[float, float, float]) -> np.ndarray:
    """The positive-diagonal affine ``write_nifti_zyx`` writes, from ``(z,y,x)``.

    No origin translation: the sibling writes ``diag(sx, sy, sz, 1)`` and a
    phantom has no scanner frame to be positioned in, so inventing one here
    would only disagree with the maps ``map_ingest`` co-registers it against.
    """
    vox_z, vox_y, vox_x = voxel_mm
    return np.diag([vox_x, vox_y, vox_z, 1.0]).astype(np.float64)


def _to_disk(volume: np.ndarray) -> np.ndarray:
    """``(z, y, x)`` cranial-first in memory -> ``(x, y, z)`` feet-first on disk.

    Contiguous because the flip leaves a negative stride, and nibabel writes
    what it is given.
    """
    return np.ascontiguousarray(np.transpose(volume, (2, 1, 0))[:, :, ::-1])


def _jsonable(value: object) -> object:
    """Coerce numpy scalars, arrays and tuples to JSON-native types.

    ``Phantom.meta`` is assembled from numpy reductions, and a stray
    ``np.float64`` raises from ``json.dump`` *after* the six volumes are
    already on disk — leaving a case with no provenance beside it, which is
    the one failure mode this file set cannot tolerate.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def write_phantom(
    phantom: Phantom,
    out_dir: Path,
    *,
    spec: PhantomSpec | None = None,
) -> dict[str, Path]:
    """Write one phantom as the NIfTI set ``phantom_prep`` ingests.

    Creates ``out_dir`` (and parents). Returns role -> path for the six
    volumes plus :data:`META_KEY` -> ``phantom.json``.

    ``spec`` is keyword-only and optional because the generator, not the
    phantom, owns it: ``Phantom.meta`` records the values that were *drawn*,
    never the ranges they were drawn from, so without the spec the seed in
    ``meta`` is not enough to rebuild the case. Callers that have it should
    pass it; the volumes are written either way.

    Raises ``ValueError`` when the grid is not :data:`TARGET_SPACING_MM`
    isotropic or the volumes disagree on shape — both produce a folder the
    chain accepts and silently reinterprets.
    """
    out_dir = Path(out_dir)
    spacing = _grid(phantom.voxel_mm)
    volumes = _volumes(phantom)
    affine = _affine(spacing)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for role, name in FILE_NAMES.items():
        path = out_dir / name
        image = nib.Nifti1Image(_to_disk(volumes[role]), affine)
        nib.save(image, str(path))
        written[role] = path

    shape = next(iter(volumes.values())).shape
    document: dict[str, Any] = {
        "meta": _jsonable(dict(phantom.meta)),
        "spec": _jsonable(asdict(spec)) if spec is not None else None,
        # The grid as written, not as intended: this is the audit record, and
        # the two differ exactly when something is wrong.
        "voxel_mm_zyx": list(spacing),
        "shape_zyx": list(shape),
        "orientation": ORIENTATION,
        "files": dict(FILE_NAMES),
    }
    meta_path = out_dir / META_NAME
    meta_path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written[META_KEY] = meta_path

    logger.info(
        "Wrote phantom to %s: %d volumes on a %s grid at %.1f mm isotropic",
        out_dir,
        len(FILE_NAMES),
        shape,
        TARGET_SPACING_MM,
    )
    return written


def read_phantom_meta(out_dir: Path) -> dict[str, Any]:
    """Read the provenance document written beside a phantom's volumes.

    Accepts the case directory or the ``phantom.json`` itself, so a path
    pasted from a file browser works either way.

    Raises ``FileNotFoundError`` when the document is absent — a phantom
    folder without one was written by something other than
    :func:`write_phantom`, and its cases are not reproducible.
    """
    path = Path(out_dir)
    if path.name != META_NAME:
        path = path / META_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        msg = f"{path} does not hold a phantom provenance object"
        raise ValueError(msg)
    return document
