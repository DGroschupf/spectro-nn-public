"""``DatasetCheckPort`` implementation for the NPZ / NIfTI layouts.

Reuses the data adapter's ``_detect_format`` / ``_discover_patients`` **on
purpose** so the check sees exactly the patient set training will see —
including the incomplete directories the adapter would drop.

Tiers (cheapest first):

1. layout + dropped patients (no file opened beyond ``_detect_format``),
2. ``keys`` — every patient: zip central directory only, no decompression,
3. ``schema`` — every patient: ``.npy`` header only (~128 bytes) for shapes,
   then content rules on an evenly spaced sample,
4. ``full`` — content rules on every patient.
"""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from spectro_nn.adapters.npz_nifti_adapter import (
    _detect_format,
    _discover_patients,
    _load_volume,
)
from spectro_nn.config.experiment import DatasetSchema
from spectro_nn.core.dataset_checks import (
    ContentPolicy,
    DatasetIssue,
    Severity,
    SplitInspection,
    check_npz_schema_version,
    check_patient_content,
    check_required_keys,
    check_shapes_agree,
    sample_evenly,
)

logger = logging.getLogger(__name__)

_NPY_SUFFIX = ".npy"


# ---------------------------------------------------------------------------
# Cheap NPZ introspection (no decompression)
# ---------------------------------------------------------------------------


def _list_npz_members(path: Path) -> list[str]:
    """Member names of an NPZ archive from the zip central directory only."""
    with zipfile.ZipFile(path) as archive:
        return [
            name[: -len(_NPY_SUFFIX)] if name.endswith(_NPY_SUFFIX) else name
            for name in archive.namelist()
        ]


def _read_npy_header_shape(stream: object) -> tuple[int, ...] | None:
    """Shape from a ``.npy`` header, or None for an unknown format version."""
    fmt = np.lib.format
    version = fmt.read_magic(stream)  # type: ignore[arg-type]
    if version == (1, 0):
        shape, _fortran, _dtype = fmt.read_array_header_1_0(stream)  # type: ignore[arg-type]
    elif version == (2, 0):
        shape, _fortran, _dtype = fmt.read_array_header_2_0(stream)  # type: ignore[arg-type]
    else:
        return None
    return tuple(int(n) for n in shape)


def _npz_member_shape(path: Path, member: str) -> tuple[int, ...]:
    """Shape of one archive member from its ``.npy`` header (no array read).

    Falls back to a full load of that one member for header versions numpy's
    public API does not expose (3.0).
    """
    with zipfile.ZipFile(path) as archive, archive.open(f"{member}{_NPY_SUFFIX}") as fh:
        shape = _read_npy_header_shape(fh)
    if shape is not None:
        return shape
    with np.load(path) as loaded:
        return tuple(int(n) for n in loaded[member].shape)


def _nifti_shape(path: Path) -> tuple[int, ...]:
    import nibabel as nib

    image = nib.load(str(path))
    return tuple(int(n) for n in image.shape)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Patient views
# ---------------------------------------------------------------------------


class _Patient:
    """One patient entry as the adapter would build it, plus how to read it."""

    def __init__(
        self,
        name: str,
        entry: Mapping[str, str],
        source_map: Mapping[str, str],
        flat: bool,
    ) -> None:
        self.name = name
        self._entry = dict(entry)
        self._source_map = dict(source_map)
        self._flat = flat

    @property
    def disk_keys(self) -> list[str]:
        return [self._source_map.get(k, k) for k in self._entry]

    def _npz_key(self, pipeline_key: str) -> str | None:
        return self._source_map.get(pipeline_key, pipeline_key) if self._flat else None

    def available_keys(self) -> list[str]:
        """Disk keys this patient actually provides."""
        if self._flat:
            return _list_npz_members(Path(next(iter(self._entry.values()))))
        # Per-key layouts: the file exists by construction (_discover_patients).
        return self.disk_keys

    def schema_version(self) -> int | None:
        """The archive's ``schema_version`` (flat NPZ only), else ``None``."""
        if not self._flat:
            return None
        path = Path(next(iter(self._entry.values())))
        if "schema_version" not in _list_npz_members(path):
            return None
        with np.load(path) as loaded:
            return int(np.asarray(loaded["schema_version"]).item())

    def shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        for pipeline_key, path_str in self._entry.items():
            disk_key = self._source_map.get(pipeline_key, pipeline_key)
            path = Path(path_str)
            if self._flat:
                shapes[disk_key] = _npz_member_shape(path, disk_key)
            elif path.suffix == ".npz":
                members = _list_npz_members(path)
                member = "array" if "array" in members else members[0]
                shapes[disk_key] = _npz_member_shape(path, member)
            else:
                shapes[disk_key] = _nifti_shape(path)
        return shapes

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            self._source_map.get(k, k): _load_volume(Path(p), npz_key=self._npz_key(k))
            for k, p in self._entry.items()
        }


# ---------------------------------------------------------------------------
# Inspector
# ---------------------------------------------------------------------------


class NpzDatasetInspector:
    """Filesystem-backed ``DatasetCheckPort`` for flat-NPZ / NPZ-dir / NIfTI."""

    def inspect_split(
        self,
        split: str,
        root: Path,
        schema: DatasetSchema,
        *,
        mode: str,
        max_patients: int,
        policy: ContentPolicy,
    ) -> SplitInspection:
        """Inspect one split directory; see ``DatasetCheckPort.inspect_split``."""
        patients, issues = self._check_layout(split, root, schema)
        if not patients:
            return SplitInspection(split, 0, 0, tuple(issues))
        required = schema.all_disk_keys()
        for patient in patients:
            issues.extend(self._check_patient_keys(split, patient, required))
        if mode == "keys":
            return SplitInspection(split, len(patients), 0, tuple(issues))

        sound = [p for p in patients if not any(i.patient == p.name for i in issues)]
        for patient in sound:
            issues.extend(self._check_patient_shapes(split, patient, policy))

        names = [p.name for p in sound]
        chosen = set(names if mode == "full" else sample_evenly(names, max_patients))
        checked = 0
        for patient in sound:
            if patient.name in chosen:
                issues.extend(
                    self._check_patient_content(split, patient, schema, policy)
                )
                checked += 1
        return SplitInspection(split, len(patients), checked, tuple(issues))

    # -- tiers ---------------------------------------------------------------

    @staticmethod
    def _check_layout(
        split: str, root: Path, schema: DatasetSchema
    ) -> tuple[list[_Patient], list[DatasetIssue]]:
        if not root.is_dir():
            return [], [
                DatasetIssue(
                    Severity.ERROR,
                    "missing_split_dir",
                    split,
                    None,
                    f"not a directory: {root}",
                )
            ]
        source_map = schema.source_key_map()
        # Pipeline keys the adapter will request (roles + inputs + passthrough).
        pipeline_keys = tuple(
            dict.fromkeys([*schema.input, *schema.role_map(), *schema.passthrough])
        )
        try:
            filenames, fmt = _detect_format(
                root,
                pipeline_keys,
                source_key_map=source_map,
                required_flat_npz_keys=schema.all_disk_keys(),
            )
        except ValueError as exc:
            return [], [DatasetIssue(Severity.ERROR, "layout", split, None, str(exc))]
        entries, dropped = _discover_patients(root, filenames, fmt)
        issues = [
            DatasetIssue(
                Severity.ERROR,
                "incomplete_patient",
                split,
                name,
                f"patient directory lacks one of {sorted(filenames.values())}; "
                "the data adapter would silently drop it",
            )
            for name in dropped
        ]
        if not entries:
            issues.append(
                DatasetIssue(
                    Severity.ERROR,
                    "empty_split",
                    split,
                    None,
                    f"no patients under {root}",
                )
            )
        flat = fmt == "npz_flat"
        patients = [
            _Patient(_patient_name(entry, flat), entry, source_map, flat)
            for entry in entries
        ]
        return patients, issues

    @staticmethod
    def _check_patient_keys(
        split: str, patient: _Patient, required: Sequence[str]
    ) -> list[DatasetIssue]:
        try:
            available = patient.available_keys()
        except (OSError, zipfile.BadZipFile) as exc:
            return [
                DatasetIssue(
                    Severity.ERROR,
                    "unreadable",
                    split,
                    patient.name,
                    f"cannot read: {exc}",
                )
            ]
        issues = check_required_keys(
            available, required, split=split, patient=patient.name
        )
        if patient._flat:
            issues.extend(
                check_npz_schema_version(
                    patient.schema_version(), split=split, patient=patient.name
                )
            )
        return issues

    @staticmethod
    def _check_patient_shapes(
        split: str, patient: _Patient, policy: ContentPolicy
    ) -> list[DatasetIssue]:
        try:
            shapes = patient.shapes()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            return [
                DatasetIssue(
                    Severity.ERROR,
                    "unreadable",
                    split,
                    patient.name,
                    f"cannot read headers: {exc}",
                )
            ]
        return check_shapes_agree(
            shapes,
            expected_ndim=policy.expected_ndim,
            split=split,
            patient=patient.name,
        )

    @staticmethod
    def _check_patient_content(
        split: str, patient: _Patient, schema: DatasetSchema, policy: ContentPolicy
    ) -> list[DatasetIssue]:
        try:
            arrays = patient.arrays()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            return [
                DatasetIssue(
                    Severity.ERROR,
                    "unreadable",
                    split,
                    patient.name,
                    f"cannot load: {exc}",
                )
            ]
        return check_patient_content(
            arrays, schema.role_map(), policy, split=split, patient=patient.name
        )


def _patient_name(entry: Mapping[str, str], flat: bool) -> str:
    path = Path(next(iter(entry.values())))
    return path.stem if flat else path.parent.name
