"""NIfTI/NPZ data adapter backed by MONAI CacheDataset.

Expected directory layout for each split (train / val / eval)::

    <split_dir>/
        <patient_id>/
            # NIfTI format (preferred):
            input.nii.gz       # low-quality SPECT/PET activity map
            target.nii.gz      # ground-truth activity map
            seg.nii.gz         # whole-body segmentation labels (int)
            body_mask.nii.gz   # binary body mask

            # OR NPZ format (auto-detected):
            input.npz          # dict with key 'array' or direct array
            target.npz
            seg.npz
            body_mask.npz

The adapter auto-detects the format (NIfTI or NPZ) per split directory and
discovers all patient sub-directories, builds a MONAI-compatible data-list,
and wraps it in a ``CacheDataset`` with the appropriate transform pipeline
from ``spectro_nn.core.data.transforms``.
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spectro_nn.config.experiment import (
        AugmentationConfig,
        CroppingConfig,
        ExperimentConfig,
    )

import nibabel as nib
import numpy as np
import yaml
from monai.data.dataset import CacheDataset
from monai.data.dataset import Dataset as MonaiDataset
from torch.utils.data import Dataset

from spectro_nn.core.data.transforms import (
    BODY_MASK_KEY,
    INPUT_KEY,
    LESION_MAP_KEY,
    SEG_KEY,
    TARGET_KEY,
    AugmentSpec,
    CropSpec,
    build_eval_transforms,
    build_train_transforms,
)
from spectro_nn.core.volume_roles import (
    float_input_keys as _shared_float_input_keys,
)
from spectro_nn.core.volume_roles import (
    required_keys as _required_keys,
)

logger = logging.getLogger(__name__)


def _detect_format(
    root: Path,
    required_keys: Sequence[str],
    source_key_map: dict[str, str] | None = None,
    required_flat_npz_keys: Sequence[str] | None = None,
) -> tuple[dict[str, str], str]:
    """Detect whether split directory contains NIfTI or NPZ files.

    NPZ is the standard format; NIfTI is supported for compatibility.
    Scans the first patient sub-directory (or the first flat archive) to
    determine the format — a deliberate O(1) shortcut. Per-patient
    verification (every archive holds every required key) is the job of the
    start-of-run dataset check (``spectro check-data`` /
    ``application.data_precheck``), which reports all offenders at once.

    Args:
        root: Directory to scan for patient sub-folders.
        required_keys: Pipeline keys every patient must provide.
        source_key_map: Pipeline key → NPZ member name.
        required_flat_npz_keys: Members a flat archive must hold.

    Returns:
        Tuple of (filenames_dict, format_name) where format_name is
        either "npz" or "nifti".

    Raises:
        ValueError: If no patient directories found or format cannot be detected.
    """
    # Look for patient sub-directories first (legacy / preferred layout)
    patient_dirs = [
        directory for directory in sorted(root.iterdir()) if directory.is_dir()
    ]
    resolved_source_key_map = source_key_map or {}
    npz_filenames = {
        key: f"{resolved_source_key_map.get(key, key)}.npz" for key in required_keys
    }
    nifti_filenames = {
        key: f"{resolved_source_key_map.get(key, key)}.nii.gz" for key in required_keys
    }

    if patient_dirs:
        first_patient = patient_dirs[0]
        # Check NPZ first (standard format)
        if all((first_patient / fname).exists() for fname in npz_filenames.values()):
            return npz_filenames, "npz"

        # Check NIfTI (fallback)
        if all((first_patient / fname).exists() for fname in nifti_filenames.values()):
            return nifti_filenames, "nifti"

        # Neither format found in the first patient directory
        raise ValueError(
            f"Cannot detect data format in {first_patient}. "
            f"Expected either {list(npz_filenames.values())} (NPZ, standard) "
            f"or {list(nifti_filenames.values())} (NIfTI, fallback)."
        )

    # No patient directories — support flat per-patient NPZ archives
    npz_files = [
        p for p in sorted(root.iterdir()) if p.is_file() and p.suffix == ".npz"
    ]
    if npz_files:
        # Inspect the first NPZ archive for required internal keys
        first_npz = npz_files[0]
        try:
            with np.load(first_npz) as loaded:
                available = tuple(loaded.files)
        except Exception as exc:  # pragma: no cover - I/O edge cases
            raise ValueError(f"Failed to read NPZ file {first_npz}: {exc}") from exc

        # If the archive contains the required keys (or a single unnamed array),
        # treat each .npz file in the directory as a patient archive containing
        # all required volumes.
        flat_required_keys = tuple(
            required_flat_npz_keys
            or [resolved_source_key_map.get(key, key) for key in required_keys]
        )
        if set(flat_required_keys).issubset(set(available)) or (
            "array" in available and len(available) == 1
        ):
            # Return a marker filenames dict (empty filenames) and format name
            # The caller will construct per-file entries for flat archives.
            return dict.fromkeys(required_keys, ""), "npz_flat"

        raise ValueError(
            f"NPZ archives under {root} do not contain required keys "
            f"{list(flat_required_keys)}. "
            f"Found keys: {list(available)}"
        )

    # No recognizable patients or files found
    raise ValueError(f"No patient directories or NPZ files found under {root}")


def _build_data_list(
    root: Path,
    model_input_keys: Sequence[str] = (INPUT_KEY,),
    required_file_keys: Sequence[str] | None = None,
    source_key_map: dict[str, str] | None = None,
    required_flat_npz_keys: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Discover all patient sub-folders and return a MONAI data-list.

    Auto-detects whether data is in NIfTI (.nii.gz) or NPZ (.npz) format
    and builds the data-list accordingly.

    Each entry in the list is a dict mapping the required on-disk dataset keys
    to the absolute path strings expected by ``LoadImaged``.

    Args:
        root: Directory to scan for patient sub-folders.
        model_input_keys: Canonical model input keys used when explicit file keys
            are not supplied.
        required_file_keys: Optional entry keys expected by transform pipeline.
        source_key_map: Optional mapping from entry key -> on-disk filename stem
            (for directory layout) or NPZ internal key (for flat layout).
        required_flat_npz_keys: Optional explicit NPZ internal keys required for
            flat per-patient archives.

    Returns:
        List of dicts, one per patient, each containing paths for the required
        volume files.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        ValueError: If no complete patient directories are found or format
            cannot be detected.
    """
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")

    required_keys = tuple(required_file_keys or _required_keys(model_input_keys))
    filenames_dict, format_name = _detect_format(
        root,
        required_keys,
        source_key_map=source_key_map,
        required_flat_npz_keys=required_flat_npz_keys,
    )

    data_list, dropped = _discover_patients(root, filenames_dict, format_name)
    for name in dropped:
        logger.warning(
            "Dropping incomplete patient directory %s under %s: expected %s",
            name,
            root,
            sorted(filenames_dict.values()),
        )

    if not data_list:
        if format_name == "npz_flat":
            raise ValueError(
                f"No NPZ files found under {root} matching flat-patient layout"
            )
        raise ValueError(
            f"No complete patient directories found under {root}. "
            f"Expected format: {format_name}. "
            f"Expected files: {list(filenames_dict.values())}"
        )
    return data_list


def _discover_patients(
    root: Path, filenames_dict: dict[str, str], format_name: str
) -> tuple[list[dict[str, str]], list[str]]:
    """Return ``(complete_entries, dropped_patient_names)`` for a split.

    Two layouts are supported:

    1. patient sub-directories where each required file lives under the dir —
       a directory missing any file is *dropped* and reported by name;
    2. flat per-patient NPZ archives (``format_name == "npz_flat"``), where
       every required key points at the same archive. Archive contents are
       not opened here (see ``_detect_format``); the dataset check does that.

    Shared by ``_build_data_list`` and the dataset inspector so the checker
    sees exactly the patient set training will see.
    """
    entries: list[dict[str, str]] = []
    dropped: list[str] = []
    for entry_path in sorted(root.iterdir()):
        if entry_path.is_dir():
            entry = {
                key: str(entry_path / filename)
                for key, filename in filenames_dict.items()
            }
            if all(Path(p).exists() for p in entry.values()):
                entries.append(entry)
            else:
                dropped.append(entry_path.name)
            continue
        if (
            format_name == "npz_flat"
            and entry_path.is_file()
            and entry_path.suffix == ".npz"
        ):
            entries.append(dict.fromkeys(filenames_dict, str(entry_path)))
    return entries, dropped


def _load_npz_member(path: Path, npz_key: str | None) -> np.ndarray:
    """Pick one array out of an NPZ archive.

    * ``npz_key`` given → that member, or ``KeyError`` when absent. There is
      no fallback: silently reading another member is how a wrong
      normalization scale used to slip through.
    * ``npz_key`` is ``None`` (per-key directory layout, ``patient/target.npz``
      holding one array): the ``"array"`` sentinel, else the single member.
      Several members without a sentinel is ambiguous → ``ValueError``.
    """
    with np.load(path) as loaded:
        files = list(loaded.files)
        if npz_key is not None:
            if npz_key not in files:
                msg = (
                    f"NPZ key '{npz_key}' not found in {path}. Available keys: "
                    f"{files}. Check data.volumes against the archive "
                    "(`spectro check-data`)."
                )
                raise KeyError(msg)
            return loaded[npz_key]
        if "array" in files:
            return loaded["array"]
        if len(files) == 1:
            return loaded[files[0]]
        if not files:
            msg = f"Empty NPZ archive: {path}"
            raise ValueError(msg)
        msg = (
            f"Ambiguous NPZ archive {path}: {len(files)} members {files} and no "
            "explicit key requested. Declare the member per role in "
            "data.volumes (`spectro check-data` lists what each archive holds)."
        )
        raise ValueError(msg)


def _load_volume(path: Path, npz_key: str | None = None) -> np.ndarray:
    """Load a volume from NPZ or NIfTI path into a float32 numpy array.

    Args:
        path:    Path to the volume file (.npz or .nii.gz).
        npz_key: Internal key name to extract from a flat NPZ archive. When
                 given it must exist (``KeyError`` otherwise); ``None`` selects
                 the single/sentinel member of a per-key archive.
    """
    if path.suffix == ".npz":
        return np.asarray(_load_npz_member(path, npz_key), dtype=np.float32)

    if path.name.endswith(".nii.gz"):
        image: Any = nib.load(str(path))
        return np.asarray(np.asanyarray(image.dataobj), dtype=np.float32)

    msg = f"Unsupported volume format for normalization: {path}"
    raise ValueError(msg)


def _compute_global_percentiles(
    data_lists: Sequence[list[dict[str, str]]],
    keys: Sequence[str],
    percentile: float,
    source_key_map: dict[str, str] | None = None,
    body_mask_key: str | None = None,
) -> dict[str, float]:
    """Compute exact global percentiles over the given splits' values.

    The adapter passes the training split only — see ``_ensure_percentile_stats``.

    Args:
        data_lists:     One list per split (train, val, …), each containing
                        one dict per patient mapping canonical keys to paths.
        keys:           Canonical keys for which to compute statistics.
        percentile:     Percentile value (0–100) to compute across all patients.
        source_key_map: Optional mapping from canonical key to the internal NPZ
                        array name. Required for flat per-patient NPZ archives
                        where every canonical key points to the same file.
        body_mask_key:  When set, percentile is computed only over voxels where
                        the body mask is non-zero (ignores background air).
    """
    resolved_map: dict[str, str] = source_key_map or {}
    stats: dict[str, float] = {}
    body_mask_npz_key: str | None = (
        resolved_map.get(body_mask_key) if body_mask_key else None
    )
    for key in keys:
        values = _collect_finite_values(
            data_lists,
            key,
            resolved_map.get(key),
            body_mask_key,
            body_mask_npz_key,
        )
        if not values:
            msg = f"Cannot compute percentile for key '{key}': no finite values"
            raise ValueError(msg)

        merged = np.concatenate(values, axis=0)
        stats[key] = float(np.percentile(merged, percentile))

    return stats


def _collect_finite_values(
    data_lists: Sequence[list[dict[str, str]]],
    key: str,
    npz_key: str | None,
    body_mask_key: str | None,
    body_mask_npz_key: str | None,
) -> list[np.ndarray]:
    """Gather finite (optionally body-masked) voxel values for one key.

    Also the cheapest complete NaN/Inf screen the pipeline has, so it reports
    one. The start-of-run dataset check samples only ``check.max_patients``
    patients (8 in every shipped data config), and ``sample_evenly`` can miss
    the one bad patient by a single index — on a 177-patient cohort with a NaN
    in ``p100``, the default sample lands on ``p000, p025, p050, p075, p101,
    p126, p151, p176``. This pass already reads every voxel of every training
    patient and was throwing the evidence away with a bare ``np.isfinite``
    filter. A NaN surviving into the model input is how a run diverges, and a
    diverged model used to score a perfect recovery penalty.
    """
    values: list[np.ndarray] = []
    offenders: list[str] = []
    for data_list in data_lists:
        for entry in data_list:
            finite_values, n_bad = _finite_entry_values(
                entry, key, npz_key, body_mask_key, body_mask_npz_key
            )
            if n_bad:
                offenders.append(f"{Path(entry[key]).name} ({n_bad} voxels)")
            if finite_values.size > 0:
                values.append(finite_values.ravel())
    if offenders:
        _raise_non_finite(key, offenders)
    return values


def _finite_entry_values(
    entry: dict[str, str],
    key: str,
    npz_key: str | None,
    body_mask_key: str | None,
    body_mask_npz_key: str | None,
) -> tuple[np.ndarray, int]:
    """One patient's finite (optionally body-masked) values and non-finite count."""
    array = _load_volume(Path(entry[key]), npz_key=npz_key)
    finite = np.isfinite(array)
    n_bad = int(array.size - np.count_nonzero(finite))
    if body_mask_key and body_mask_key in entry:
        mask = _load_volume(Path(entry[body_mask_key]), npz_key=body_mask_npz_key)
        return array[(mask > 0) & finite], n_bad
    return array[finite], n_bad


def _raise_non_finite(key: str, offenders: list[str]) -> None:
    """Fail on training patients whose volume carries NaN/Inf voxels."""
    shown = ", ".join(offenders[:10])
    more = f" (+{len(offenders) - 10} more)" if len(offenders) > 10 else ""
    msg = (
        f"Non-finite voxels in '{key}' for {len(offenders)} training "
        f"patient(s): {shown}{more}. These would reach the network and "
        "silently diverge the run; regenerate or exclude them. This scan "
        "covers every training patient, unlike data.check, which samples "
        "check.max_patients."
    )
    raise ValueError(msg)


def crop_spec(cropping: "CroppingConfig") -> CropSpec:
    """The training crop *cropping* asks for."""
    return CropSpec(
        enabled=cropping.enabled and cropping.strategy != "none",
        # resolved, not raw: z_slider crops z only and keeps the native
        # in-plane extent (-1); the raw patch_size would train cubic.
        patch_size=cropping.resolved_patch_size,
        strategy=cropping.strategy,
        foreground_prob=cropping.foreground_prob,
        label_key=cropping.label_key,
        aimed_label_key=cropping.aimed_label_key,
        aimed_probability=cropping.aimed_probability,
        aimed_kidney_fraction=cropping.aimed_kidney_fraction,
        kidney_labels=tuple(cropping.kidney_labels),
        other_target_labels=tuple(cropping.other_target_labels),
    )


def augment_spec(augmentation: "AugmentationConfig") -> AugmentSpec:
    """The spatial augmentation *augmentation* asks for."""
    return AugmentSpec(
        random_flip=augmentation.enabled and augmentation.random_flip,
        random_affine=augmentation.enabled and augmentation.random_affine,
        flip_prob=augmentation.flip_prob,
        affine_prob=augmentation.affine_prob,
        affine_rotate_deg=augmentation.affine_rotate_deg,
        affine_translate_voxels=augmentation.affine_translate_voxels,
    )


class NiftiAdapter:
    """MONAI-backed data adapter satisfying ``DataPort``.

    Uses ``CacheDataset`` with ``cache_rate`` (default 1.0) for the **training**
    split only (cropped 128³ patches).  Validation and evaluation datasets always
    use ``cache_rate=0.0`` because they serve full-resolution volumes: caching
    them would exhaust system RAM on large cohorts.
    """

    def __init__(
        self,
        cache_rate: float = 1.0,
        num_workers: int = 4,
        model_input_keys: Sequence[str] = (INPUT_KEY,),
        normalization_method: str = "none",
        normalization_percentile: float = 99.9,
        normalization_clip_to_unit_range: bool = False,
        normalization_zero_outside_body: bool = False,
        crop: CropSpec | None = None,
        target_key: str = TARGET_KEY,
        seg_key: str = SEG_KEY,
        body_mask_key: str = BODY_MASK_KEY,
        lesion_map_key: str | None = None,
        output_dir: Path | None = None,
        train_path: Path | None = None,
        val_path: Path | None = None,
        stats_filename: str = "normalization_stats.yaml",
        passthrough_keys: Sequence[str] = (),
        use_body_mask_for_percentile: bool = True,
        share_input_target_scale: bool = True,
        ct_normalization_key: str | None = None,
        ct_normalization_min: float = -1000.0,
        ct_normalization_max: float = 2000.0,
        augment: AugmentSpec | None = None,
    ) -> None:
        """Initialise the adapter.

        Args:
            cache_rate: Fraction of training samples cached in RAM.
            num_workers: Workers MONAI uses for the initial cache fill.
            model_input_keys: Disk keys concatenated into the model input.
            normalization_method: ``"none"`` or ``"global_percentile"``.
            normalization_percentile: Percentile that becomes 1.0.
            normalization_clip_to_unit_range: Clip normalized values to [0, 1].
            normalization_zero_outside_body: Blank input channels outside the
                body mask after normalization; the target is untouched.
            crop: Training patch sampling; default smart 64³ crops.
            target_key: Disk key of the target.
            seg_key: Disk key of the segmentation.
            body_mask_key: Disk key of the body mask.
            lesion_map_key: Disk key of the lesion map, if any.
            output_dir: Run directory the normalization stats are saved in.
            train_path: Training split, the only source of the stats.
            val_path: Validation split.
            stats_filename: File name of the stats under ``output_dir``.
            passthrough_keys: Extra arrays loaded raw for evaluation.
            use_body_mask_for_percentile: Take percentiles over body voxels.
            share_input_target_scale: Scale the target with the primary input
                key's percentile.
            ct_normalization_key: Input key clamped to the CT window, if any.
            ct_normalization_min: Lower clamp, in the key's stored unit.
            ct_normalization_max: Upper clamp, in the key's stored unit.
            augment: Spatial augmentation of training patches; default none.
        """
        self._cache_rate = cache_rate
        self._num_workers = num_workers
        self._model_input_keys = tuple(dict.fromkeys(model_input_keys))
        self._normalization_method = normalization_method
        self._normalization_percentile = normalization_percentile
        self._normalization_clip_to_unit_range = normalization_clip_to_unit_range
        self._normalization_zero_outside_body = normalization_zero_outside_body
        self._crop = crop or CropSpec()
        self._augment = augment or AugmentSpec()
        self._target_key = target_key
        self._seg_key = seg_key
        self._body_mask_key = body_mask_key
        self._lesion_map_key = lesion_map_key
        self._categorical_keys = {
            SEG_KEY,
            BODY_MASK_KEY,
            self._seg_key,
            self._body_mask_key,
        }
        if self._lesion_map_key:
            self._categorical_keys.add(LESION_MAP_KEY)
        self._output_dir = output_dir
        self._train_path = train_path
        self._val_path = val_path
        self._stats_filename = stats_filename
        self._cached_percentile_stats: dict[str, float] | None = None
        self._passthrough_keys = tuple(passthrough_keys)
        self._use_body_mask_for_percentile = use_body_mask_for_percentile
        self._share_input_target_scale = share_input_target_scale
        self._ct_normalization_key = ct_normalization_key
        self._ct_normalization_min = ct_normalization_min
        self._ct_normalization_max = ct_normalization_max

    @classmethod
    def from_config(cls, config: "ExperimentConfig") -> "NiftiAdapter":
        """The adapter an experiment's data, normalization and crop settings ask for."""
        data, norm = config.data, config.input_normalization
        return cls(
            cache_rate=config.training.cache_rate,
            model_input_keys=data.model_input_keys,
            normalization_method=norm.method,
            normalization_percentile=norm.percentile,
            normalization_clip_to_unit_range=norm.clip_to_unit_range,
            normalization_zero_outside_body=norm.zero_outside_body,
            crop=crop_spec(config.cropping),
            target_key=data.target_key,
            seg_key=data.seg_key,
            body_mask_key=data.body_mask_key,
            lesion_map_key=data.lesion_map_key,
            output_dir=data.output_dir,
            train_path=data.train_path,
            val_path=data.val_path,
            stats_filename=norm.stats_filename,
            passthrough_keys=data.passthrough_keys,
            use_body_mask_for_percentile=norm.use_body_mask,
            share_input_target_scale=norm.share_input_target_scale,
            ct_normalization_key=norm.ct.key if norm.ct.enabled else None,
            ct_normalization_min=norm.ct.min_val,
            ct_normalization_max=norm.ct.max_val,
            augment=augment_spec(config.training.augmentation),
        )

    def _normalization_artifact_path(self) -> Path:
        if self._output_dir is None:
            msg = "output_dir is required for persisted global percentile normalization"
            raise ValueError(msg)
        return self._output_dir / self._stats_filename

    def normalization_scale(self, key: str) -> float | None:
        """Return the persisted global-percentile scale for ``key`` or ``None``.

        Resolves the artifact via the adapter's *own* ``output_dir`` so callers
        (e.g. the in-training deep-val evaluator) need not reconstruct the path
        from a per-trial ``config.data.output_dir`` that may differ from where
        this adapter actually wrote/read the stats. Returns ``None`` when the
        method is not ``global_percentile`` or the scale cannot be resolved.
        """
        if self._normalization_method != "global_percentile":
            return None
        try:
            stats = self._ensure_percentile_stats()
        except (RuntimeError, ValueError):
            return None
        scale = stats.get(key)
        return float(scale) if scale is not None else None

    def _float_input_keys(self) -> tuple[str, ...]:
        return _shared_float_input_keys(self._model_input_keys, self._categorical_keys)

    def _primary_percentile_key(self) -> str | None:
        """First non-CT float input key — its scale is shared with the target."""
        for key in self._float_input_keys():
            if key != self._ct_normalization_key:
                return key
        return None

    def _apply_shared_target_scale(self, stats: dict[str, float]) -> dict[str, float]:
        """Overwrite the target scale with the primary input scale.

        Under ``global_percentile`` the input (recon) and target (true activity)
        share the physical unit kBq/ml, so an independent target percentile makes
        normalized-space RC depend on two separate round-trips. Tying both to one
        scale keeps physical-space RC scale-invariant. Applied to both the freshly
        computed stats and any loaded artifact, so it is the single source of
        truth the normalize transform and the evaluator denorm both read.
        """
        if not self._share_input_target_scale:
            return stats
        primary = self._primary_percentile_key()
        if primary is not None and primary in stats and TARGET_KEY in stats:
            stats[TARGET_KEY] = stats[primary]
        return stats

    def _percentile_keys(self) -> tuple[str, ...]:
        """Keys for which to compute & persist global percentile stats.

        For ``global_percentile`` we also normalize the target so predictions
        live in the same physical scale and can be deterministically inverted
        via the yaml stats (no per-sample target stats needed).
        CT keys handled by ClampNormalize are excluded.
        """
        keys = [k for k in self._float_input_keys() if k != self._ct_normalization_key]
        if self._normalization_method == "global_percentile" and TARGET_KEY not in keys:
            keys.append(TARGET_KEY)
        return tuple(keys)

    def _source_key_map(self) -> dict[str, str]:
        """Total pipeline-key → disk-key map for every key this adapter loads.

        Model input keys and passthrough keys are addressed by their disk key
        in the batch, so they get identity entries; the role entries come last
        so a role always wins over an input that shares its name. Being total
        matters: ``_compute_global_percentiles`` passes ``resolved_map.get(key)``
        to ``_load_volume`` — a missing entry meant ``npz_key=None`` and, on the
        flat-NPZ layout, the *first archive member* (e.g. ``rho_map``) was
        read as the input's percentile source.
        """
        source_map = {
            key: key for key in [*self._model_input_keys, *self._passthrough_keys]
        }
        source_map[TARGET_KEY] = self._target_key
        source_map[SEG_KEY] = self._seg_key
        source_map[BODY_MASK_KEY] = self._body_mask_key
        if self._lesion_map_key:
            source_map[LESION_MAP_KEY] = self._lesion_map_key
        return source_map

    def _required_source_keys(self) -> tuple[str, ...]:
        source_map = self._source_key_map()
        return tuple(
            dict.fromkeys(
                source_map.get(key, key) for key in self._required_file_keys()
            )
        )

    def _eval_required_file_keys(self) -> tuple[str, ...]:
        base = self._required_file_keys()
        return tuple(dict.fromkeys([*base, *self._passthrough_keys]))

    def _eval_required_source_keys(self) -> tuple[str, ...]:
        source_map = self._source_key_map()
        return tuple(
            dict.fromkeys(
                source_map.get(key, key) for key in self._eval_required_file_keys()
            )
        )

    def _required_file_keys(self) -> tuple[str, ...]:
        """Return the on-disk volume keys required for loading."""
        base = _required_keys(self._model_input_keys)
        if self._lesion_map_key:
            return tuple(dict.fromkeys([*base, LESION_MAP_KEY]))
        return base

    def _extract_artifact_stats(self, payload: object, path: Path) -> dict[str, float]:
        """Validate an artifact payload and return its stats mapping."""
        if not isinstance(payload, dict):
            msg = f"Invalid normalization artifact format: {path}"
            raise ValueError(msg)

        stats_raw = payload.get("stats", {})
        if not isinstance(stats_raw, dict):
            msg = f"Invalid 'stats' section in normalization artifact: {path}"
            raise ValueError(msg)

        stats = {str(key): float(value) for key, value in stats_raw.items()}
        expected = set(self._percentile_keys())
        missing = sorted(expected.difference(stats))
        if missing:
            msg = f"Normalization artifact is missing required keys {missing}: {path}"
            raise ValueError(msg)

        return stats

    def _read_percentile_artifact(self, path: Path) -> dict[str, float]:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        return self._extract_artifact_stats(payload, path)

    def _dataset_fingerprint(self) -> str | None:
        """Stable hash of the training NPZ files (name + size), or None.

        Cheap ``stat``-only fingerprint (no array reads). Lets a persisted
        artifact detect that the dataset under the same ``output_dir`` changed,
        so stale percentiles are recomputed instead of silently reused.
        Only the training split enters, because only it feeds the statistics.
        Returns None when the split is unavailable (nothing to compare).
        """
        if self._train_path is None:
            return None
        import hashlib

        parts: list[str] = []
        for base in (self._train_path,):
            base_path = Path(base)
            if not base_path.exists():
                continue
            for npz in sorted(base_path.glob("*.npz")):
                try:
                    parts.append(f"{npz.name}:{npz.stat().st_size}")
                except OSError:
                    continue
        if not parts:
            return None
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
        return digest[:16]

    def _normalized_source_keys(self) -> dict[str, str]:
        """Resolved ``{normalized key: disk key}`` — which array each scale came from.

        ``normalized_keys`` holds the literal ``"target"``, so on its own it
        cannot tell ``target_key=true_act_conc`` from ``target_key=smi_map``;
        this map can, and is what ``_artifact_matches`` compares.
        """
        source_map = self._source_key_map()
        return {key: source_map.get(key, key) for key in self._percentile_keys()}

    def _volume_schema_provenance(self) -> dict[str, Any]:
        """The resolved role → disk-key schema, recorded for provenance only."""
        return {
            "input": list(self._model_input_keys),
            "target": self._target_key,
            "seg": self._seg_key,
            "body_mask": self._body_mask_key,
            "lesion_map": self._lesion_map_key,
            "passthrough": list(self._passthrough_keys),
        }

    def _artifact_matches(self, payload: dict[str, object]) -> bool:
        """True when a persisted artifact's provenance matches current config.

        Artifacts older than v5 are never reused: they were computed over
        train+val, and the validation split must not shape preprocessing.

        Guards the denorm fallback: an artifact written for a different dataset,
        percentile, key set, body-mask policy, or shared-scale setting must not
        be reused, or physical-space metrics (RC) silently use wrong scales.

        Two fields are compared only when present, so older artifacts stay
        valid: ``normalized_source_keys`` (added in v4) and
        ``dataset_fingerprint`` (absent when the splits were unavailable).
        ``volume_schema`` is provenance only and deliberately not compared.

        A mismatch is logged with the offending field — a wrong scale is
        otherwise invisible until the metrics look wrong.
        """
        version = int(payload.get("version", 0) or 0)
        if version < 5:
            logger.info(
                "Normalization stats artifact is v%d (computed over train+val); "
                "v5 (train only) is required — recomputing.",
                version,
            )
            return False
        required: list[tuple[str, object, object]] = [
            ("method", str(payload.get("method")), str(self._normalization_method)),
            (
                "percentile",
                float(payload.get("percentile", -1.0)),
                float(self._normalization_percentile),
            ),
            (
                "input_keys",
                list(payload.get("input_keys", [])),
                list(self._model_input_keys),
            ),
            (
                "normalized_keys",
                list(payload.get("normalized_keys", [])),
                list(self._percentile_keys()),
            ),
            (
                "use_body_mask",
                bool(payload.get("use_body_mask")),
                bool(self._use_body_mask_for_percentile),
            ),
            (
                "share_input_target_scale",
                bool(payload.get("share_input_target_scale")),
                bool(self._share_input_target_scale),
            ),
        ]

        stored_sources = payload.get("normalized_source_keys")
        if stored_sources is not None:
            required.append(
                (
                    "normalized_source_keys",
                    dict(stored_sources),  # type: ignore[arg-type]
                    self._normalized_source_keys(),
                )
            )

        stored_fp = payload.get("dataset_fingerprint")
        current_fp = self._dataset_fingerprint()
        if stored_fp is not None and current_fp is not None:
            required.append(("dataset_fingerprint", stored_fp, current_fp))

        for field_name, stored, current in required:
            if stored != current:
                logger.info(
                    "Normalization artifact rejected: %s differs "
                    "(stored=%r, current=%r)",
                    field_name,
                    stored,
                    current,
                )
                return False
        return True

    def _load_artifact_if_current(self, path: Path) -> dict[str, float] | None:
        """Return persisted stats when the artifact is safe to reuse, else None.

        Reuses the artifact when provenance matches. On mismatch it returns None
        so the caller recomputes — unless the train/val splits are unavailable,
        in which case the artifact is used as-is (best effort) because
        recomputation is impossible.
        """
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            stats = self._extract_artifact_stats(payload, path)
        except (ValueError, OSError):
            return None
        can_recompute = self._train_path is not None
        if can_recompute and not self._artifact_matches(payload):
            logger.info(
                "Normalization stats at %s are stale (dataset/config changed); "
                "recomputing.",
                path,
            )
            return None
        return self._apply_shared_target_scale(stats)

    def _write_percentile_artifact(self, stats: dict[str, float]) -> None:
        artifact_path = self._normalization_artifact_path()
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            # v5: statistics come from the training split only (v4 used
            # train+val). A v4 artifact is recomputed, never reused.
            "version": 5,
            "sources": ["train"],
            "method": "global_percentile",
            "percentile": self._normalization_percentile,
            "input_keys": list(self._model_input_keys),
            "normalized_keys": list(self._percentile_keys()),
            # v4: which disk key each normalized key was read from (matched),
            # and the full role schema of the run that wrote it (provenance).
            "normalized_source_keys": self._normalized_source_keys(),
            "volume_schema": self._volume_schema_provenance(),
            "use_body_mask": self._use_body_mask_for_percentile,
            "share_input_target_scale": self._share_input_target_scale,
            "dataset_fingerprint": self._dataset_fingerprint(),
            "stats": stats,
        }
        artifact_path.write_text(
            yaml.safe_dump(payload, sort_keys=True),
            encoding="utf-8",
        )

    def _ensure_percentile_stats(self) -> dict[str, float]:
        if self._cached_percentile_stats is not None:
            return self._cached_percentile_stats

        if not self._percentile_keys():
            self._cached_percentile_stats = {}
            return self._cached_percentile_stats

        artifact_path = self._normalization_artifact_path()
        if artifact_path.exists():
            cached = self._load_artifact_if_current(artifact_path)
            if cached is not None:
                self._cached_percentile_stats = cached
                return self._cached_percentile_stats
            # Invalid, missing keys, or stale provenance (different dataset /
            # config): fall through to recompute below.

        if self._train_path is None:
            msg = (
                "Global percentile normalization requires train_path to compute "
                "statistics when the artifact is missing"
            )
            raise RuntimeError(msg)

        # Train only. The validation split drives model selection and
        # pruning; a preprocessing statistic derived from it would let that
        # split shape the model twice. Val and test are
        # normalised with the same train-derived scales.
        train_data = _build_data_list(
            self._train_path,
            model_input_keys=self._model_input_keys,
            required_file_keys=self._required_file_keys(),
            source_key_map=self._source_key_map(),
            required_flat_npz_keys=self._required_source_keys(),
        )

        stats = _compute_global_percentiles(
            data_lists=[train_data],
            keys=self._percentile_keys(),
            percentile=self._normalization_percentile,
            source_key_map=self._source_key_map(),
            body_mask_key=BODY_MASK_KEY if self._use_body_mask_for_percentile else None,
        )
        stats = self._apply_shared_target_scale(stats)
        self._write_percentile_artifact(stats)
        self._cached_percentile_stats = stats
        return self._cached_percentile_stats

    @staticmethod
    def _is_flat_npz(data_list: list[dict[str, str]]) -> bool:
        """Return True when all values in the first entry point to the same .npz."""
        if not data_list:
            return False
        values = list(data_list[0].values())
        return bool(values) and values[0].endswith(".npz") and len(set(values)) == 1

    def _make_dataset(
        self,
        path: Path,
        train: bool,
        fast_patch_size: tuple[int, int, int] | None = None,
    ) -> Dataset:
        """Build a CacheDataset for the given path and split mode.

        Training datasets use the configured ``cache_rate`` (default 1.0) because
        they serve small cropped patches that fit comfortably in RAM.
        Validation and evaluation datasets always use ``cache_rate=0.0`` to avoid
        caching full-resolution volumes, which can exhaust system RAM on large
        cohorts.
        """
        req_file_keys = (
            self._eval_required_file_keys() if not train else self._required_file_keys()
        )
        req_source_keys = (
            self._eval_required_source_keys()
            if not train
            else self._required_source_keys()
        )
        data_list = _build_data_list(
            path,
            model_input_keys=self._model_input_keys,
            required_file_keys=req_file_keys,
            source_key_map=self._source_key_map(),
            required_flat_npz_keys=req_source_keys,
        )
        percentile_stats: dict[str, float] | None = None
        if self._normalization_method == "global_percentile":
            percentile_stats = self._ensure_percentile_stats()

        # For flat-NPZ datasets every data_list entry points all canonical keys to the
        # same archive file. Pass the source_key_map so LoadNpzKeysd can extract each
        # volume by its correct internal NPZ key rather than stacking all arrays.
        npz_key_map: dict[str, str] | None = (
            self._source_key_map() if self._is_flat_npz(data_list) else None
        )

        if train:
            transform = build_train_transforms(
                model_input_keys=self._model_input_keys,
                normalization_method=self._normalization_method,
                percentile_stats=percentile_stats,
                clip_to_unit_range=self._normalization_clip_to_unit_range,
                zero_outside_body=self._normalization_zero_outside_body,
                crop=self._crop,
                augment=self._augment,
                categorical_keys=self._categorical_keys,
                lesion_map_key=LESION_MAP_KEY if self._lesion_map_key else None,
                npz_key_map=npz_key_map,
                ct_normalization_key=self._ct_normalization_key,
                ct_normalization_min=self._ct_normalization_min,
                ct_normalization_max=self._ct_normalization_max,
            )
            # Training patches are small enough to cache in RAM.
            cache_rate = self._cache_rate
        else:
            transform = build_eval_transforms(
                model_input_keys=self._model_input_keys,
                normalization_method=self._normalization_method,
                percentile_stats=percentile_stats,
                clip_to_unit_range=self._normalization_clip_to_unit_range,
                zero_outside_body=self._normalization_zero_outside_body,
                categorical_keys=self._categorical_keys,
                lesion_map_key=LESION_MAP_KEY if self._lesion_map_key else None,
                npz_key_map=npz_key_map,
                passthrough_keys=self._passthrough_keys,
                ct_normalization_key=self._ct_normalization_key,
                ct_normalization_min=self._ct_normalization_min,
                ct_normalization_max=self._ct_normalization_max,
                fast_patch_size=fast_patch_size,
            )
            cache_rate = 0.0

        if cache_rate > 0.0:
            return CacheDataset(
                data=data_list,
                transform=transform,
                cache_rate=cache_rate,
                num_workers=self._num_workers,
            )
        # Full-resolution volumes or disabled caching must NOT use CacheDataset.
        # Use a plain Dataset to avoid threading/memory overhead.
        return MonaiDataset(
            data=data_list,
            transform=transform,
        )

    def apply_crop_config(self, config: "ExperimentConfig") -> None:
        """Sync the training crop/patch parameters from *config* in place.

        The training transforms (and thus the crop strategy + patch size) are
        rebuilt from these fields every ``load_train`` call. A single adapter is
        shared across all HPO trials, so without this a trial that suggests a
        different ``cropping.strategy`` / ``patch_size`` would be silently
        ignored and train with the base-config cropping instead. Cheap:
        assignment only — ``load_train`` does the (already per-trial) rebuild.
        """
        self._crop = crop_spec(config.cropping)

    def load_train(self, path: Path) -> Dataset:
        """Return a training CacheDataset with augmentation transforms."""
        return self._make_dataset(path, train=True)

    def load_validation(self, path: Path) -> Dataset:
        """Return a validation Dataset with deterministic transforms (no caching)."""
        return self._make_dataset(path, train=False)

    def load_fast_validation(
        self, path: Path, patch_size: tuple[int, int, int]
    ) -> Dataset:
        """Tier-1 validation: one fixed anatomy-centred patch per patient.

        Same deterministic pipeline as ``load_validation`` plus a crop, so the
        patch comes from exactly the volume full-volume validation would use.
        Cheap enough to run every epoch; never feeds model selection.
        """
        return self._make_dataset(path, train=False, fast_patch_size=patch_size)

    def load_eval(self, path: Path) -> Dataset:
        """Return an evaluation Dataset with deterministic transforms (no caching)."""
        return self._make_dataset(path, train=False)
