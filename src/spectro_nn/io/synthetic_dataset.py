"""Generated phantom pairs written into the dataset layout spectro-nn trains from.

The writer half only: what an archive must contain, how the splits are laid
out, and what the manifest records. Building the volumes is
``application.synth``'s job, and the physics behind them belongs to
``core.phantoms`` and ``core.pvc_forward`` — this module is deliberately
incurious about where its arrays came from, so a SIMIND-produced case and an
analytically generated one are written by the same code.

The layout is ``<root>/<name>/{train,val,test}/<case>.npz``, one archive per
case, every volume a named member. The key names are not invented here: they
are what ``configs/hydra/data/nuk.yaml`` declares and what the real corpus
already uses, so a generated dataset loads under the shipped config with no
override. That is the whole point of matching them exactly.

Provenance is not optional. A synthetic corpus whose generation parameters are
lost cannot be compared against anything six weeks later, so every case's
settings go into ``dataset_manifest.json`` verbatim.

One caveat that belongs to the writer rather than to the generator: archives
store activity as int16, because the real corpus does (the sibling repo rounds
activity to whole kBq/ml). Rounding is a deterministic, bounded perturbation
of at most 0.5 kBq/ml rather than a noise process — but it is a perturbation,
so a noise-free analytic pair is exactly invertible only up to that
quantisation step. Keep the phantom's contrast far above it (the defaults put
kidney and lesion activity in the hundreds of kBq/ml, so the step is under
0.5%) or the function the network is meant to converge on stops being well
defined.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np

from spectro_nn.core.volume_roles import VolumeRole

# ---------------------------------------------------------------------------
# The on-disk contract
# ---------------------------------------------------------------------------

#: Stamped into every archive. ``core.dataset_checks`` accepts exactly the
#: versions in ``SUPPORTED_NPZ_SCHEMA_VERSIONS``; an archive carrying anything
#: else is an ERROR at the start-of-run precheck. Not imported from there so a
#: version bump on the reader side shows up as a failing test rather than as a
#: writer that silently follows along.
NPZ_SCHEMA_VERSION: Final[int] = 1

MANIFEST_FILENAME: Final[str] = "dataset_manifest.json"
MANIFEST_VERSION: Final[int] = 1

#: The split directories ``DataConfig._derive_split_paths`` builds from
#: ``training_data_root / training_data``: train, val, and ``eval_path`` ->
#: ``test``. Writing anything else here means the derived paths miss it.
SPLITS: Final[tuple[str, str, str]] = ("train", "val", "test")

# Disk keys as ``configs/hydra/data/nuk.yaml`` declares them. The pipeline
# addresses volumes by *role* and resolves the name through ``data.volumes``,
# so these are not hardcoded anywhere in the reader — but a corpus written with
# them loads under the shipped config with no override, which is the point.
RECON_KEY: Final[str] = "recon_act_conc"
RHO_KEY: Final[str] = "rho_map"
TARGET_KEY: Final[str] = "smi_map"
SEG_KEY: Final[str] = "segmentation"
BODY_MASK_KEY: Final[str] = "segmentation_body"
LESION_MAP_KEY: Final[str] = "lesion_maps"

#: Model input channels, in order; ``len`` must equal ``model.in_channels``.
INPUT_KEYS: Final[tuple[str, str]] = (RECON_KEY, RHO_KEY)

#: Role -> disk key, i.e. the ``data.volumes`` block this writer satisfies.
ROLE_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {
        VolumeRole.TARGET.value: TARGET_KEY,
        VolumeRole.SEG.value: SEG_KEY,
        VolumeRole.BODY_MASK.value: BODY_MASK_KEY,
        VolumeRole.LESION_MAP.value: LESION_MAP_KEY,
    }
)

# On-disk dtype per member. NOTHING in the read path constrains these:
# ``adapters.npz_nifti_adapter._load_volume`` casts every array to float32 and
# the dataset rules in ``core.dataset_checks`` run on the cast result, so the
# only evidence is the source data. Activity is int16 because the sibling
# rounds activity to whole kBq/ml. The density map is deliberately NOT: int16
# would quantise a 0.0-1.92 g/cm3 range onto two distinct values and collapse
# the second input channel, which is precisely the failure
# ``check_normalization_window`` reports as ``norm_window_collapsed``.
_DTYPES: Final[Mapping[str, np.dtype[Any]]] = MappingProxyType(
    {
        RECON_KEY: np.dtype(np.int16),
        RHO_KEY: np.dtype(np.float32),
        TARGET_KEY: np.dtype(np.int16),
        SEG_KEY: np.dtype(np.int16),
        BODY_MASK_KEY: np.dtype(np.uint8),
        LESION_MAP_KEY: np.dtype(np.int16),
    }
)

#: Member write order, input channel first. It is not supposed to matter —
#: ``_load_npz_member`` demands an explicit member name on the flat layout —
#: but "read whatever member happens to be first" is how ``rho_map`` once
#: became the input's normalisation source (docs/plans/2026-08-volume-roles.md),
#: and pinning the order costs nothing.
_WRITE_ORDER: Final[tuple[str, ...]] = (
    RECON_KEY,
    RHO_KEY,
    TARGET_KEY,
    SEG_KEY,
    BODY_MASK_KEY,
    LESION_MAP_KEY,
)

_EXPECTED_NDIM: Final[int] = 3


# ---------------------------------------------------------------------------
# Public data shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSizes:
    """How many cases go to each split. Must account for every case written."""

    train: int
    val: int
    test: int

    def __post_init__(self) -> None:
        negative = [n for n in self.as_tuple() if n < 0]
        if negative:
            msg = f"split sizes must be non-negative, got {self.as_tuple()}"
            raise ValueError(msg)

    def as_tuple(self) -> tuple[int, int, int]:
        """Sizes in :data:`SPLITS` order."""
        return (self.train, self.val, self.test)

    @property
    def total(self) -> int:
        """Number of cases over all splits."""
        return sum(self.as_tuple())

    def as_meta(self) -> dict[str, int]:
        """Sizes keyed by split name, for the dataset manifest."""
        return dict(zip(SPLITS, self.as_tuple(), strict=True))


@dataclass(frozen=True)
class GeneratedCase:
    """One phantom pair, already in the dtypes it will be stored in.

    Holding the on-disk dtypes in memory rather than casting at write time
    means ``write_case`` cannot change a value, so what a test asserts about a
    ``GeneratedCase`` is what a training run will read back.
    """

    case_id: str
    recon: np.ndarray
    target: np.ndarray
    rho: np.ndarray
    segmentation: np.ndarray
    body_mask: np.ndarray
    lesion_maps: np.ndarray
    voxel_mm: tuple[float, float, float]
    meta: dict[str, Any]


def _prepare(key: str, array: np.ndarray) -> np.ndarray:
    """Validate one volume against the contract and cast it to its disk dtype.

    Every rule here has a counterpart in ``core.dataset_checks`` that would
    fire at the start of a training run instead. Failing at write time is
    strictly better: the precheck only content-checks ``check.max_patients``
    archives per split (8 in every shipped config), so a corrupt case can sit
    in a corpus for weeks before the sample happens to land on it.
    """
    values = np.asarray(array)
    if values.ndim != _EXPECTED_NDIM:
        msg = f"'{key}' has ndim={values.ndim}, expected {_EXPECTED_NDIM}"
        raise ValueError(msg)
    if values.size == 0:
        # An empty volume slips through ``check_array``'s all-zero rule, which
        # short-circuits on ``array.size``. It would only surface as a shape
        # mismatch, or not at all.
        msg = f"'{key}' is empty; a zero-sized volume passes the dataset checks"
        raise ValueError(msg)
    if not np.isfinite(values).all():
        msg = f"'{key}' holds NaN or Inf; these reach the network and diverge it"
        raise ValueError(msg)

    dtype = _DTYPES[key]
    if dtype.kind not in "iu":
        return values.astype(dtype)

    rounded = np.rint(values)
    info = np.iinfo(dtype)
    if float(rounded.min()) < info.min or float(rounded.max()) > info.max:
        msg = (
            f"'{key}' spans [{float(rounded.min()):g}, {float(rounded.max()):g}], "
            f"which does not fit {dtype.name} [{info.min}, {info.max}]; it would "
            "wrap around silently"
        )
        raise ValueError(msg)
    return rounded.astype(dtype)


def _resolve_case_path(case_dir_or_path: Path | str, meta: Mapping[str, Any]) -> Path:
    """Accept either the archive path or the split directory holding it."""
    path = Path(case_dir_or_path)
    if path.suffix == ".npz":
        return path
    case_id = str(meta.get("case_id", "")).strip()
    if not case_id:
        msg = (
            f"{path} has no .npz suffix, so it is taken as the split directory "
            "and the archive name has to come from meta['case_id'] — which is "
            "missing or blank"
        )
        raise ValueError(msg)
    return path / f"{case_id}.npz"


def write_case(
    case_dir_or_path: Path | str,
    *,
    recon: np.ndarray,
    target: np.ndarray,
    rho: np.ndarray,
    segmentation: np.ndarray,
    body_mask: np.ndarray,
    lesion_maps: np.ndarray,
    voxel_mm: Sequence[float],
    meta: Mapping[str, Any],
) -> Path:
    """Write one flat per-patient NPZ archive and return the path written.

    ``case_dir_or_path`` is the archive when it ends in ``.npz``, otherwise the
    directory that receives ``<meta['case_id']>.npz``.

    ``np.savez_compressed``, not ``np.savez``: these are full 3-D volumes whose
    bulk is exactly-constant air outside the body and piecewise-constant label
    maps, which DEFLATE collapses to a few percent. The corpus is generated on
    one machine and copied to another, and the read path decompresses each
    archive once per epoch into the MONAI cache, so the CPU cost is paid once
    and the transfer cost is paid every time.

    Note that two byte-identical corpora do NOT produce byte-identical
    archives: the zip entries carry a local timestamp. Compare array contents.
    """
    arrays = {
        RECON_KEY: recon,
        RHO_KEY: rho,
        TARGET_KEY: target,
        SEG_KEY: segmentation,
        BODY_MASK_KEY: body_mask,
        LESION_MAP_KEY: lesion_maps,
    }
    prepared = {key: _prepare(key, arrays[key]) for key in _WRITE_ORDER}
    shapes = {key: value.shape for key, value in prepared.items()}
    if len(set(shapes.values())) != 1:
        listing = ", ".join(f"{k}={s}" for k, s in shapes.items())
        msg = f"volumes disagree on shape: {listing}"
        raise ValueError(msg)
    spacing = np.asarray(voxel_mm, dtype=np.float32)
    if spacing.shape != (_EXPECTED_NDIM,):
        msg = f"voxel_mm must be three lengths, got {tuple(spacing.shape)}"
        raise ValueError(msg)

    payload: dict[str, np.ndarray] = dict(prepared)
    payload["voxel_mm"] = spacing
    payload["schema_version"] = np.asarray(NPZ_SCHEMA_VERSION, dtype=np.int32)
    # Meta as a JSON string, not a pickled dict: every reader in the repo opens
    # archives with ``allow_pickle=False``, and an archive that needs pickle to
    # be read is an archive nobody can read.
    payload["case_meta_json"] = np.asarray(json.dumps(dict(meta), sort_keys=True))

    path = _resolve_case_path(case_dir_or_path, meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    # numpy 2.3 gave ``savez_compressed`` a real ``allow_pickle`` parameter, so
    # on that version a member named ``allow_pickle`` is swallowed as an option
    # and on earlier ones it is stored as an array. Every member name here is a
    # module constant, so the collision cannot happen; the cast only stops the
    # type checker from demanding the keyword be passed, which would itself be
    # wrong — the project supports numpy >= 2, where the parameter is absent.
    savez = cast("Callable[..., None]", np.savez_compressed)
    savez(path, **payload)
    return path


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _shuffle_key(case_id: str) -> tuple[int, str]:
    """Stable, order-independent sort key for split assignment.

    Not ``sorted(case_ids)``: ids are generated sequentially, so a plain sort
    would put every low-numbered case in train and every high-numbered one in
    test. Anything that ever varies with the ordinal — a sweep over lesion
    counts, a resumed generation run — would then land entirely in one split.
    Hashing the id decorrelates membership from the ordinal while keeping the
    assignment a pure function of the id, so a case keeps its split no matter
    what order it is handed to :func:`write_dataset` in.
    """
    digest = hashlib.blake2b(case_id.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big"), case_id)


def assign_splits(case_ids: Sequence[str], sizes: SplitSizes) -> dict[str, list[str]]:
    """``{split: sorted case ids}`` — deterministic, disjoint, exhaustive."""
    duplicates = sorted({c for c in case_ids if list(case_ids).count(c) > 1})
    if duplicates:
        msg = f"duplicate case ids would overwrite each other: {duplicates}"
        raise ValueError(msg)
    if len(case_ids) != sizes.total:
        msg = (
            f"{len(case_ids)} cases cannot fill splits of "
            f"{sizes.as_meta()} (total {sizes.total}); every case must land in "
            "exactly one split"
        )
        raise ValueError(msg)

    ordered = sorted(case_ids, key=_shuffle_key)
    assignment: dict[str, list[str]] = {}
    start = 0
    for split, count in zip(SPLITS, sizes.as_tuple(), strict=True):
        assignment[split] = sorted(ordered[start : start + count])
        start += count
    return assignment


# ---------------------------------------------------------------------------
# Writing a dataset
# ---------------------------------------------------------------------------


def _common_generator(cases: Sequence[GeneratedCase]) -> dict[str, Any] | None:
    """The generator settings all cases share, or None when they disagree.

    Recovered from the cases rather than demanded as an argument so the common
    path cannot lose provenance by forgetting to pass it. When cases really do
    come from different specs this is None and each case's own settings are
    still in its ``meta`` entry — provenance is never dropped, only summarised.
    """
    seen = {
        json.dumps(case.meta.get("generator"), sort_keys=True)
        for case in cases
        if case.meta.get("generator") is not None
    }
    if len(seen) != 1:
        return None
    return json.loads(next(iter(seen)))


def _manifest_payload(
    name: str,
    cases: Sequence[GeneratedCase],
    sizes: SplitSizes,
    assignment: Mapping[str, list[str]],
    generator: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Everything needed to say what this corpus is and how to make it again.

    Deliberately carries no wall-clock timestamp. A creation time would make
    two corpora generated from the same spec compare unequal, which is the one
    comparison this file exists to support; "when" is what the filesystem is
    for.
    """
    by_id = {case.case_id: case for case in cases}
    split_of = {cid: split for split, ids in assignment.items() for cid in ids}
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_name": name,
        "npz_schema_version": NPZ_SCHEMA_VERSION,
        "layout": "flat_npz",
        "volumes": {
            VolumeRole.INPUT.value: list(INPUT_KEYS),
            **dict(ROLE_KEYS),
        },
        "dtypes": {key: _DTYPES[key].name for key in _WRITE_ORDER},
        "generator": generator,
        "sizes": sizes.as_meta(),
        "splits": {split: list(ids) for split, ids in assignment.items()},
        "cases": [
            {
                "case_id": case_id,
                "split": split_of[case_id],
                "path": f"{split_of[case_id]}/{case_id}.npz",
                "shape": list(by_id[case_id].target.shape),
                "voxel_mm": list(by_id[case_id].voxel_mm),
                "meta": json.loads(json.dumps(by_id[case_id].meta, sort_keys=True)),
            }
            for case_id in sorted(by_id)
        ],
    }


def write_dataset(
    root: Path,
    name: str,
    cases: Iterable[GeneratedCase],
    sizes: SplitSizes,
) -> dict[str, list[Path]]:
    """Write a full ``<root>/<name>/{train,val,test}/`` corpus plus its manifest.

    Returns ``{split: written paths}``. Splits are assigned by case id (see
    :func:`assign_splits`), never by the order ``cases`` arrives in, so the same
    cases produce the same corpus however they were generated or collected.
    """
    materialised = list(cases)
    assignment = assign_splits([case.case_id for case in materialised], sizes)
    by_id = {case.case_id: case for case in materialised}

    dataset_root = Path(root) / name
    written: dict[str, list[Path]] = {}
    for split, case_ids in assignment.items():
        split_dir = dataset_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        written[split] = [
            write_case(
                split_dir / f"{case_id}.npz",
                recon=by_id[case_id].recon,
                target=by_id[case_id].target,
                rho=by_id[case_id].rho,
                segmentation=by_id[case_id].segmentation,
                body_mask=by_id[case_id].body_mask,
                lesion_maps=by_id[case_id].lesion_maps,
                voxel_mm=by_id[case_id].voxel_mm,
                meta=by_id[case_id].meta,
            )
            for case_id in case_ids
        ]

    payload = _manifest_payload(
        name, materialised, sizes, assignment, _common_generator(materialised)
    )
    manifest_path = dataset_root / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return written


def read_manifest(dataset_root: Path) -> dict[str, Any]:
    """Read ``dataset_manifest.json`` from a dataset root."""
    path = Path(dataset_root) / MANIFEST_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def case_seed(case_id: str, base_seed: int) -> int:
    """Per-case seed derived from the corpus seed and the case id.

    Derived from the *id*, not from a counter, for the same reason the split is
    (:func:`_shuffle_key`): a case's content must not depend on how many cases
    were generated before it, or regenerating a subset would silently produce
    different volumes under the same name.
    """
    payload = f"{base_seed}:{case_id}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
