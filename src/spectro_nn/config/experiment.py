"""Pydantic schema of an experiment, validated before any compute starts.

Every field carries its contract as an attribute docstring; ``spectro manual``
renders them. Why a default is what it is lives in
``docs/decisions/config-schema.md``.
"""

import hashlib
import json
import logging
import warnings
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectro_nn.core.labels import (
    TOTALSEG_KIDNEY_LABELS,
    TOTALSEG_NON_KIDNEY_TARGET_LABELS,
)
from spectro_nn.core.volume_roles import CATEGORICAL_ROLES, VolumeRole

logger = logging.getLogger(__name__)

CANONICAL_ROLE_NAMES: frozenset[str] = frozenset(role.value for role in VolumeRole)
"""Batch key names (``input``, ``target``, ``seg``, ``body_mask``, ``lesion_map``).

``cropping.label_key`` / ``aimed_label_key`` must be one of these: they select a
batch tensor, never a disk key."""


class _Config(BaseModel):
    """Base of every config block: unknown keys fail, field docstrings describe."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


class FSDPConfig(_Config):
    """Fully-Sharded Data Parallel policy, used when ``runtime.distributed=fsdp``.

    Shards parameters, gradients and optimizer state across ranks, so per-GPU
    weight memory drops ~1/world_size. Needs CUDA/NCCL; on CPU/Gloo the runtime
    falls back to DDP with a warning.
    """

    sharding_strategy: Literal["full_shard", "shard_grad_op", "hybrid_shard"] = (
        "full_shard"
    )
    """``full_shard``: params + grads + optimizer state (ZeRO-3);
    ``shard_grad_op``: grads + optimizer state only (ZeRO-2);
    ``hybrid_shard``: full_shard within a node, replicate across nodes."""
    cpu_offload: bool = False
    """Offload sharded params and grads to CPU between uses; frees the most VRAM
    at the cost of host-device copies every step."""
    auto_wrap_min_params: int = Field(default=100_000, ge=0)
    """Submodules with at least this many parameters become their own FSDP unit
    and are all-gathered just in time. 0 wraps the whole model as one unit."""
    mixed_precision: bool = False
    """Shard and communicate in ``training.amp_dtype``; independent of
    ``training.use_amp``."""
    limit_all_gathers: bool = True
    """Throttle overlapped all-gathers to bound peak memory."""


class RuntimeConfig(_Config):
    """Reproducibility, device and multi-process settings."""

    seed: int = 42
    """Seed for torch, numpy and the MONAI transforms."""
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    """Device for single-process runs; distributed ranks use their own GPU.
    ``auto`` resolves when the ``ExperimentConfig`` is validated, to ``cuda``,
    else ``mps``, else ``cpu``, so the saved ``config.json`` records the device
    the run actually used."""
    distributed: Literal["auto", "off", "ddp", "fsdp"] = "auto"
    """``auto``: DDP over every visible GPU (or the launcher's world size), else
    one process; ``off``: always one process; ``ddp``: a full model replica per
    rank; ``fsdp``: shard the model (see ``runtime.fsdp``)."""
    ddp_backend: Literal["auto", "nccl", "gloo"] = "auto"
    """Process-group backend; ``auto`` picks NCCL on CUDA, Gloo on CPU."""
    ddp_find_unused_parameters: bool = False
    """Passed to DDP; only needed when some parameters get no gradient on a
    forward pass."""
    fsdp: FSDPConfig = FSDPConfig()
    """FSDP policy, read only when ``distributed=fsdp``."""


def _validate_key_list(value: list[str], field: str, *, allow_empty: bool) -> list[str]:
    """Strip, reject blanks/duplicates, and (optionally) reject an empty list."""
    cleaned = [key.strip() for key in value]
    if not cleaned and not allow_empty:
        msg = f"{field} must contain at least one key"
        raise ValueError(msg)
    if any(not key for key in cleaned):
        msg = f"{field} must not contain blank keys"
        raise ValueError(msg)
    deduplicated = list(dict.fromkeys(cleaned))
    if len(deduplicated) != len(cleaned):
        msg = f"{field} must not contain duplicates"
        raise ValueError(msg)
    return deduplicated


class DatasetSchema(_Config):
    """Which on-disk key fills which pipeline role (``data.volumes``).

    The pipeline addresses volumes by role (``spectro_nn.core.volume_roles``);
    this block names the NPZ array or file stem each role is read from.
    """

    version: int = 1
    """Schema version of this block; bump when its semantics change."""
    input: list[str] = Field(default_factory=lambda: ["input"])
    """Model input channels in model order; length must equal
    ``model.in_channels``."""
    target: str = "target"
    """Training target."""
    seg: str = "segmentation"
    """TotalSegmentator organ labels."""
    body_mask: str = "segmentation_body"
    """Binary body mask."""
    lesion_map: str | None = None
    """Multi-label lesion map (0 background, 1/2 left/right kidney, >= 3 one
    label per lesion). ``None`` disables lesion-map losses and metrics."""
    passthrough: list[str] = Field(default_factory=list)
    """Extra arrays loaded raw (evaluation only) under their own disk key."""

    @field_validator("input")
    @classmethod
    def _validate_input(cls, value: list[str]) -> list[str]:
        return _validate_key_list(value, "data.volumes.input", allow_empty=False)

    @field_validator("passthrough")
    @classmethod
    def _validate_passthrough(cls, value: list[str]) -> list[str]:
        return _validate_key_list(value, "data.volumes.passthrough", allow_empty=True)

    @field_validator("target", "seg", "body_mask")
    @classmethod
    def _validate_role_key(cls, value: str) -> str:
        if not value.strip():
            msg = "data.volumes role keys must not be blank"
            raise ValueError(msg)
        return value.strip()

    def role_map(self) -> dict[str, str]:
        """``{role: disk_key}`` for the single-volume roles that are set."""
        roles: dict[str, str] = {
            VolumeRole.TARGET.value: self.target,
            VolumeRole.SEG.value: self.seg,
            VolumeRole.BODY_MASK.value: self.body_mask,
        }
        if self.lesion_map:
            roles[VolumeRole.LESION_MAP.value] = self.lesion_map
        return roles

    def source_key_map(self) -> dict[str, str]:
        """Total pipeline-key → disk-key map.

        Inputs and passthrough keys map to themselves (the batch addresses them
        by disk key); role entries come last, so a role wins over an input that
        happens to share its name.
        """
        mapping = {key: key for key in [*self.input, *self.passthrough]}
        mapping.update(self.role_map())
        return mapping

    def all_disk_keys(self) -> tuple[str, ...]:
        """Every disk key a conforming patient must provide (train + eval)."""
        return tuple(
            dict.fromkeys([*self.input, *self.role_map().values(), *self.passthrough])
        )

    def categorical_disk_keys(self) -> frozenset[str]:
        """Disk keys holding labels/masks (exempt from intensity rules)."""
        roles = self.role_map()
        return frozenset(
            roles[role.value] for role in CATEGORICAL_ROLES if role.value in roles
        )

    def fingerprint(self) -> str:
        """Stable short hash of the schema (memoizes the dataset precheck)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def describe(self) -> dict[str, str]:
        """Human-readable role → disk-key rows for reports."""
        rows = {VolumeRole.INPUT.value: ", ".join(self.input)}
        rows.update(self.role_map())
        if self.passthrough:
            rows["passthrough"] = ", ".join(self.passthrough)
        return rows


class DataCheckMode(StrEnum):
    """How much of the dataset the start-of-training check inspects."""

    OFF = "off"
    """Skip the check."""
    KEYS = "keys"
    """Layout and required keys on every patient (zip directory only)."""
    SCHEMA = "schema"
    """``keys`` plus header shapes on every patient and content rules on
    ``max_patients`` per split."""
    FULL = "full"
    """``schema`` with content rules on every patient."""


class DataCheckConfig(_Config):
    """Start-of-run dataset validation (``data.check``).

    Runs against the resolved ``data.volumes`` before any artifact or tracking
    run exists and fails the run on any ERROR. Kidney labels come from
    ``cropping.kidney_labels``.
    """

    mode: DataCheckMode = DataCheckMode.SCHEMA
    """How much to inspect; see :class:`DataCheckMode`."""
    max_patients: int = Field(default=8, ge=1)
    """Patients per split whose content is inspected in ``schema`` mode."""
    splits: list[Literal["train", "val", "eval"]] = Field(
        default_factory=lambda: ["train", "val"]
    )
    """Splits to check; ``eval`` is added automatically when the run scores the
    test split."""
    require_disjoint_splits: bool = False
    """Fail, rather than warn, when a patient appears in more than one split."""
    require_kidney_labels: bool = True
    """ERROR when a sampled segmentation lacks any of ``cropping.kidney_labels``."""
    require_non_empty_body_mask: bool = True
    """ERROR when a sampled body mask has no non-zero voxel."""
    allow_all_zero_roles: list[str] | None = None
    """Roles allowed to be all-zero; ``None`` means the categorical roles
    (seg, body_mask, lesion_map)."""
    target_value_range: tuple[float, float] | None = None
    """``(lo, hi)``: WARN when a sampled target has no voxel in the range."""
    fail_on_warning: bool = False
    """Treat WARNINGs as failures too."""

    @field_validator("allow_all_zero_roles")
    @classmethod
    def _validate_roles(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        unknown = sorted(set(value) - CANONICAL_ROLE_NAMES)
        if unknown:
            msg = (
                f"data.check.allow_all_zero_roles has unknown roles {unknown}; "
                f"expected names from {sorted(CANONICAL_ROLE_NAMES)}"
            )
            raise ValueError(msg)
        return value


_LEGACY_VOLUME_FIELDS: frozenset[str] = frozenset(
    {
        "target_key",
        "seg_key",
        "body_mask_key",
        "lesion_map_key",
        "model_input_keys",
        "passthrough_keys",
    }
)
"""Flat DataConfig fields that ``data.volumes`` supersedes."""

_WARNED_LEGACY_FIELD_SETS: set[frozenset[str]] = set()
"""Legacy field sets already warned about; a search validates once per trial."""


def _warn_legacy_volume_fields(fields: frozenset[str]) -> None:
    if fields in _WARNED_LEGACY_FIELD_SETS:
        return
    _WARNED_LEGACY_FIELD_SETS.add(fields)
    names = ", ".join(f"data.{name}" for name in sorted(fields))
    msg = (
        f"{names} are deprecated; declare the volume keys under data.volumes "
        "(input / target / seg / body_mask / lesion_map / passthrough) instead. "
        "The flat fields still work and are mirrored from data.volumes."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=6)
    logger.warning(msg)


class DataConfig(_Config):
    """Input and output locations for a training or evaluation run."""

    training_data_root: Path | None = None
    """Directory holding every dataset on this machine (set per machine in
    ``configs/hydra/data/*.yaml``)."""
    training_data: str | None = None
    """Dataset subfolder of ``training_data_root``; holds ``train/``, ``val/``
    and ``test/``."""
    train_path: Path | None = None
    """Training split; derived from ``training_data_root/training_data`` when
    unset. An explicit value wins."""
    val_path: Path | None = None
    """Validation split; derived like ``train_path``."""
    eval_path: Path | None = None
    """Test split; derived like ``train_path``."""
    output_dir: Path
    """Run directory for checkpoints, predictions, metrics and logs."""
    volumes: DatasetSchema | None = None
    """Role → disk-key schema. Built from the deprecated flat keys when unset;
    when set, the flat keys are mirrored from it."""
    check: DataCheckConfig = DataCheckConfig()
    """Start-of-run dataset validation policy."""
    target_key: str = "target"
    """Deprecated: use ``volumes.target``. Always populated after validation."""
    seg_key: str = "segmentation"
    """Deprecated: use ``volumes.seg``."""
    body_mask_key: str = "segmentation_body"
    """Deprecated: use ``volumes.body_mask``."""
    lesion_map_key: str | None = None
    """Deprecated: use ``volumes.lesion_map``."""
    model_input_keys: list[str] = Field(default_factory=lambda: ["input"])
    """Deprecated: use ``volumes.input``."""
    passthrough_keys: list[str] = Field(default_factory=list)
    """Deprecated: use ``volumes.passthrough``."""

    @model_validator(mode="after")
    def _derive_split_paths(self) -> "DataConfig":
        """Fill any unset split path from ``training_data_root``/``training_data``."""
        subdirs = {"train_path": "train", "val_path": "val", "eval_path": "test"}
        for attr, subdir in subdirs.items():
            if getattr(self, attr) is not None:
                continue
            if self.training_data_root is None or self.training_data is None:
                msg = (
                    f"data.{attr} is unset and cannot be derived: set both "
                    "data.training_data_root and data.training_data, or pass "
                    f"data.{attr} explicitly"
                )
                raise ValueError(msg)
            setattr(self, attr, self.training_data_root / self.training_data / subdir)
        return self

    def _schema_from_flat_fields(self) -> DatasetSchema:
        return DatasetSchema(
            input=list(self.model_input_keys),
            target=self.target_key,
            seg=self.seg_key,
            body_mask=self.body_mask_key,
            lesion_map=self.lesion_map_key,
            passthrough=list(self.passthrough_keys),
        )

    @model_validator(mode="after")
    def _resolve_volume_schema(self) -> "DataConfig":
        """Fold the flat ``*_key`` fields and ``volumes`` into one another.

        ``volumes`` unset: build it from the flat fields (deprecation notice if
        any was set). ``volumes`` set: mirror it onto the flat fields. Both set:
        error only on disagreement, so a persisted ``config.json`` (which
        carries both, agreeing) round-trips through ``--resume``.
        """
        legacy_set = frozenset(_LEGACY_VOLUME_FIELDS & self.model_fields_set)
        derived = self._schema_from_flat_fields()
        if self.volumes is None:
            self.volumes = derived
            if legacy_set:
                _warn_legacy_volume_fields(legacy_set)
            return self

        if legacy_set:
            exclude = {"version"}
            if derived.model_dump(exclude=exclude) != self.volumes.model_dump(
                exclude=exclude
            ):
                msg = (
                    "data.volumes disagrees with the deprecated flat keys "
                    f"({', '.join(f'data.{n}' for n in sorted(legacy_set))}): "
                    f"volumes={self.volumes.model_dump(exclude=exclude)} vs "
                    f"flat={derived.model_dump(exclude=exclude)}. Remove the "
                    "flat keys and keep data.volumes."
                )
                raise ValueError(msg)

        self.model_input_keys = list(self.volumes.input)
        self.target_key = self.volumes.target
        self.seg_key = self.volumes.seg
        self.body_mask_key = self.volumes.body_mask
        self.lesion_map_key = self.volumes.lesion_map
        self.passthrough_keys = list(self.volumes.passthrough)
        return self

    @property
    def schema(self) -> DatasetSchema:
        """The resolved volume schema (never ``None`` after validation)."""
        if self.volumes is None:  # pragma: no cover - validator guarantees it
            return self._schema_from_flat_fields()
        return self.volumes

    @field_validator("model_input_keys")
    @classmethod
    def validate_model_input_keys(cls, value: list[str]) -> list[str]:
        """Ensure model input key list is non-empty, unique, and non-blank."""
        return _validate_key_list(value, "data.model_input_keys", allow_empty=False)


class NormalizationMethod(StrEnum):
    """Supported input normalization strategies."""

    NONE = "none"
    GLOBAL_PERCENTILE = "global_percentile"


class CTNormalizationConfig(_Config):
    """Linear clamp-and-rescale of the anatomical channel to ``[0, 1]``.

    The window is in the unit the key is stored in: HU for a CT map, g/mL for a
    density map (``rho_map``). A window in the wrong unit collapses the channel
    to a near-constant; the dataset check flags it.
    """

    enabled: bool = False
    """Apply the window to ``key``."""
    key: str = "rho_map"
    """Input key the window applies to."""
    min_val: float = 0.0
    """Lower clamp, in the stored unit (default: g/mL density window)."""
    max_val: float = 2.7
    """Upper clamp, in the stored unit."""

    @model_validator(mode="after")
    def _validate_window(self) -> "CTNormalizationConfig":
        if self.max_val <= self.min_val:
            msg = (
                "input_normalization.ct requires max_val > min_val, got "
                f"min_val={self.min_val}, max_val={self.max_val}"
            )
            raise ValueError(msg)
        return self


class InputNormalizationConfig(_Config):
    """Normalization policy for the model's input and target tensors."""

    method: NormalizationMethod = NormalizationMethod.GLOBAL_PERCENTILE
    """``global_percentile``: divide each key by its training-split percentile;
    ``none``: raw values."""
    percentile: float = Field(default=99.9, gt=0.0, lt=100.0)
    """Percentile that becomes 1.0 after normalization."""
    clip_to_unit_range: bool = False
    """Clip normalized values to ``[0, 1]``. Caps hot cores at the percentile
    scale, so the network can never learn them."""
    zero_outside_body: bool = False
    """Zero input voxels outside the body mask after normalization (stats are
    unchanged); the target is untouched. NIfTI ``infer`` needs the body mask
    mapped explicitly."""
    stats_filename: str = "normalization_stats.yaml"
    """File in the run directory that persists the fitted scales."""
    use_body_mask: bool = True
    """Take percentiles over body voxels only, so background air does not pull
    the scale down."""
    share_input_target_scale: bool = True
    """Scale input and target with the primary input key's percentile (same
    unit, kBq/ml), which keeps physical-space RC scale-invariant."""
    ct: CTNormalizationConfig = CTNormalizationConfig()
    """Window for the anatomical channel."""


class ModelName(StrEnum):
    """Architectures the network factory can build."""

    UNET = "unet"
    SWINIR = "swinir"
    SWINFIR = "swinfir"
    RESTORMER = "restormer"
    MAMBA = "mamba"
    SWINUNETR = "swinunetr"


class UnetConfig(_Config):
    """UNet-specific architecture parameters."""

    num_filters: int = 64
    """Base feature channels; doubled at every level."""
    num_blocks: int = 4
    """Encoder/decoder depth; patches must be divisible by ``2**num_blocks``."""
    use_batchnorm: bool = False
    """BatchNorm instead of InstanceNorm."""
    activation: Literal["relu", "leaky_relu", "silu"] = "relu"
    """Activation after every conv/norm pair (inplace-capable functions only)."""


class SwinIRConfig(_Config):
    """SwinIR-specific architecture parameters."""

    num_filters: int = 64
    """Embedding channels."""
    num_layers: int = Field(default=4, ge=1)
    """Residual Swin groups (RSTBs)."""
    num_blocks: int = 4
    """Transformer layers per RSTB."""
    num_heads: int = 8
    """Attention heads per layer."""
    window_size: int = 8
    """Attention window edge in voxels."""


class SwinFIRConfig(_Config):
    """SwinIR with spatial-frequency blocks closing each residual group.

    Defaults are the volumetric SwinFIR of Grigas & Maskeliūnas
    (Neuroinformatics 2026, Table 5): 1.44 M parameters.
    """

    num_filters: int = 64
    """Embedding channels."""
    num_layers: int = Field(default=3, ge=1)
    """Residual Swin groups (RSTBs)."""
    num_blocks: int = 4
    """Transformer layers per RSTB."""
    num_heads: int = 4
    """Attention heads per layer."""
    window_size: int = 4
    """Attention window edge; the FFT branch carries the global context."""
    global_residual: bool = True
    """Output = first ``out_channels`` input channels + predicted correction;
    relies on ``share_input_target_scale``."""


class RestormerConfig(_Config):
    """Restormer-specific architecture parameters."""

    num_filters: int = 64
    """Base feature channels."""
    num_blocks: int = 4
    """Transformer blocks."""
    num_heads: int = 8
    """Attention heads."""
    expansion_factor: int = 4
    """Feed-forward expansion ratio."""


class MambaConfig(_Config):
    """Mamba-specific architecture parameters."""

    num_filters: int = 64
    """Base feature channels."""
    num_blocks: int = 4
    """State-space blocks."""
    num_heads: int = 8
    """Attention heads."""
    expansion_factor: int = 4
    """Feed-forward expansion ratio."""
    state_dim: int = 16
    """SSM state dimension."""


class SwinUNETRConfig(_Config):
    """SwinUNETR-specific architecture parameters."""

    num_filters: int = 64
    """Base feature channels."""
    num_blocks: int = 4
    """Transformer depth."""
    num_heads: int = 8
    """Attention heads per layer."""
    window_size: int = 8
    """Attention window edge in voxels."""


class ModelConfig(_Config):
    """Model architecture parameters.

    Every architecture's sub-config is always instantiated so the stored config
    is complete; only the one matching ``name`` is consumed. A top-level
    shorthand field (``num_filters`` …) is copied into every sub-config that
    declares it and overrides the sub-config's value.
    """

    name: ModelName = ModelName.UNET
    """Architecture to build."""
    in_channels: int = 1
    """Input channels; must equal ``len(data.volumes.input)``."""
    out_channels: int = 1
    """Output channels."""
    num_filters: int | None = None
    """Shorthand for ``<arch>.num_filters``; ``None`` leaves the sub-configs alone."""
    num_blocks: int | None = None
    """Shorthand for ``<arch>.num_blocks``."""
    num_layers: int | None = None
    """Shorthand for ``<arch>.num_layers``."""
    num_heads: int | None = None
    """Shorthand for ``<arch>.num_heads``."""
    window_size: int | None = None
    """Shorthand for ``<arch>.window_size``."""
    expansion_factor: int | None = None
    """Shorthand for ``<arch>.expansion_factor``."""
    state_dim: int | None = None
    """Shorthand for ``<arch>.state_dim``."""
    use_batchnorm: bool | None = None
    """Shorthand for ``<arch>.use_batchnorm``."""
    unet: UnetConfig = UnetConfig()
    """Used when ``name=unet``."""
    swinir: SwinIRConfig = SwinIRConfig()
    """Used when ``name=swinir``."""
    swinfir: SwinFIRConfig = SwinFIRConfig()
    """Used when ``name=swinfir``."""
    restormer: RestormerConfig = RestormerConfig()
    """Used when ``name=restormer``."""
    mamba: MambaConfig = MambaConfig()
    """Used when ``name=mamba``."""
    swinunetr: SwinUNETRConfig = SwinUNETRConfig()
    """Used when ``name=swinunetr``."""

    _SHORTHAND: ClassVar[tuple[str, ...]] = (
        "num_filters",
        "num_blocks",
        "num_layers",
        "num_heads",
        "window_size",
        "expansion_factor",
        "state_dim",
        "use_batchnorm",
    )
    _SUB_CONFIGS: ClassVar[dict[str, type[BaseModel]]] = {
        "unet": UnetConfig,
        "swinir": SwinIRConfig,
        "swinfir": SwinFIRConfig,
        "restormer": RestormerConfig,
        "mamba": MambaConfig,
        "swinunetr": SwinUNETRConfig,
    }

    @model_validator(mode="before")
    @classmethod
    def _propagate_shorthand(cls, data: Any) -> Any:  # noqa: ANN401
        """Copy top-level shorthand values into each sub-config dict.

        The shorthand wins over the sub-config block: every model group file
        writes its block explicitly, so a nested value that won would make the
        shorthand dead (see docs/decisions/config-schema.md). Only keys present
        at the top level are copied, so group defaults never override.
        """
        if not isinstance(data, dict):
            return data
        overrides = {f: data[f] for f in cls._SHORTHAND if data.get(f) is not None}
        if not overrides:
            return data
        for sub_key, sub_cls in cls._SUB_CONFIGS.items():
            valid = sub_cls.model_fields.keys()
            applicable = {k: v for k, v in overrides.items() if k in valid}
            if applicable:
                data[sub_key] = {**dict(data.get(sub_key) or {}), **applicable}
        return data


class PVCLossConfig(_Config):
    """Weights of the PVC loss terms; every term is skipped while its weight is 0.

    Field names mirror ``PVCLoss.__init__`` so ``PVCLoss.from_config`` can take
    this block directly. Region terms on the lesion map (kidney = labels 1/2,
    lesion = labels >= 3) need ``data.volumes.lesion_map``.
    """

    weight_l1_body: float = Field(default=1.0, ge=0)
    """L1 inside the body mask."""
    weight_l1_other: float = Field(default=0.1, ge=0)
    """L1 outside the body mask."""
    region_normalized_l1: bool = True
    """Average the body/outside L1 and L2 terms over the region's own voxels.
    False divides by the whole patch (the ``hyper_l1_v4`` presets' setting)."""
    weight_l2_body: float = Field(default=0.0, ge=0)
    """L2 inside the body mask; pushes hardest on hot voxels L1 undershoots."""
    weight_l2_other: float = Field(default=0.0, ge=0)
    """L2 outside the body mask."""
    weight_boundary_rmse: float = Field(default=0.0, ge=0)
    """RMSE on the organ boundary shell (``selected_indices``)."""
    weight_gradient: float = Field(default=0.0, ge=0)
    """Gradient-difference penalty."""
    weight_gaussblurred_gradient: float = Field(default=0.0, ge=0)
    """Gradient-difference L1 on Gaussian-smoothed volumes: edges without the
    high-frequency noise."""
    gauss_gradient_sigma: float = Field(default=1.0, gt=0)
    """Smoothing std in voxels for the blurred gradient term."""
    weight_rc: float = Field(default=0.0, ge=0)
    """Recovery-coefficient supervision."""
    weight_activity_conservation: float = Field(default=0.0, ge=0)
    """Total-activity conservation."""
    weight_masked_gradient: float = Field(default=0.0, ge=0)
    """Masked gradient penalty."""
    weight_l1_kidney: float = Field(default=0.0, ge=0)
    """L1 over lesion-map kidney voxels."""
    weight_l1_lesion: float = Field(default=0.0, ge=0)
    """L1 over lesion-map lesion voxels."""
    weight_l2_kidney: float = Field(default=0.0, ge=0)
    """L2 over lesion-map kidney voxels."""
    weight_l2_lesion: float = Field(default=0.0, ge=0)
    """L2 over lesion-map lesion voxels."""
    weight_false_hotspot: float = Field(default=0.0, ge=0)
    """Asymmetric penalty for overshoot in body voxels that are not lesions."""
    weight_metabolic_fidelity: float = Field(default=0.0, ge=0)
    """Per sample over body voxels: ``(1 - r) + |mean bias| / sd(target) +
    |log(sd(target) / sd(pred))|`` (Grigas & Maskeliūnas 2026, eq. 10-12)."""
    weight_focal_frequency: float = Field(default=0.0, ge=0)
    """3D focal frequency loss (Jiang et al. 2021); unweighted it equals patch
    MSE, so it sits orders of magnitude below L1."""
    focal_frequency_alpha: float = Field(default=1.0, ge=0)
    """Focus exponent of the focal frequency weight; 0 = plain spectral MSE."""
    weight_ring_rc: float = Field(default=0.0, ge=0)
    """Per sample ``|log RC|`` of the body tissue within ``ring_steps`` voxels
    outside the lesions (kidneys and lesions excluded): the lesion's residual
    spill-out, which the body terms dilute and the boundary RMSE barely
    covers. Needs ``data.volumes.lesion_map``."""
    weight_ring_overshoot: float = Field(default=0.0, ge=0)
    """Overshoot above the target averaged over the voxels of that ring
    alone: the false-hotspot term with its region narrowed to the ring, so a
    ring voxel weighs ``1 / |R|`` instead of ``1 / |O|`` and can be set against
    the lesion recovery terms' ``1 / |L|``. Needs ``data.volumes.lesion_map``."""
    ring_steps: int = Field(default=3, ge=1)
    """Width of that ring in 6-connected dilation steps; 3 is the dosimetry's
    marrow ring."""
    weight_transport: float = Field(default=0.0, ge=0)
    """Multi-scale earth mover's (transport) distance over the body, per
    sample: ``sum|d| + sum_s s * sum|G_s * d| + transport_total_weight * |sum
    d|`` for ``d = (pred - target) * body``, normalised so that a uniform level
    error of a fraction ``f`` costs ``f``. Activity moved a short distance is
    cheap, activity created or deleted costs its full NMAE; scale-free, so
    every time point weighs the same (``core.losses.transport``)."""
    transport_sigmas: list[float] = Field(default_factory=lambda: [1.0, 2.0, 4.0, 8.0])
    """Gaussian scales of the transport term in voxels (4, 8, 16 and 32 mm on
    the 4 mm grid), each weighted by its own size."""
    transport_total_weight: float = Field(default=16.0, ge=0)
    """Weight of the sample's net activity error in the transport term, the
    coarsest scale; the default, twice the largest scale, makes created or
    deleted activity cost more than moving it."""
    weight_lesion_balance: float = Field(default=0.0, ge=0)
    """Per lesion, the signed sum of ``pred - target`` over the lesion and its
    ``ring_steps`` ring (the ring voxels nearer to it than to any other
    lesion, kidneys and voxels outside the body left out), divided by the
    lesion's reference counts, as a smooth L1 averaged over the lesions of the
    batch. Activity moved inside that neighbourhood is free, activity created
    or deleted costs its size in lesions; it asks that the counts a network
    puts into a lesion are the ones it takes from the ring
    (``core.losses.lesion_balance``). Needs ``data.volumes.lesion_map``."""
    boundary_width: int = Field(default=1, ge=1)
    """Half-width in voxels of the boundary shell."""
    selected_indices: list[int] | None = None
    """Segmentation labels of the boundary term; ``None`` = kidneys plus
    ``TOTALSEG_NON_KIDNEY_TARGET_LABELS``."""
    boundary_shell: Literal["seg_and_lesion_map", "lesion_map"] = "seg_and_lesion_map"
    """Voxels of the boundary term when a lesion map is given.
    ``seg_and_lesion_map`` intersects the ``selected_indices`` organ shell with
    the shell of the lesion map's kidneys and lesions, so a lesion inside a
    bone counts only where its edge meets the bone surface (every run up to
    ``exp1_v7d2_v8c2_safe``). ``lesion_map`` takes the whole kidney and lesion
    shell."""

    @field_validator("transport_sigmas")
    @classmethod
    def _validate_transport_sigmas(cls, value: list[float]) -> list[float]:
        if any(sigma <= 0 for sigma in value):
            msg = f"losses.pvc.transport_sigmas must all be > 0, got {value}"
            raise ValueError(msg)
        return value


class LossConfig(_Config):
    """Loss weighting and behavior configuration."""

    pvc_weight: float = Field(default=1.0, ge=0)
    """Weight of the whole PVC block."""
    dice_weight: float = Field(default=1.0, ge=0)
    """Weight of the soft Dice term."""
    dice_reduction: Literal["batch", "per_sample"] = "batch"
    """``batch`` pools every voxel into one ratio (hot samples dominate);
    ``per_sample`` averages per-sample Dice so every sample weighs the same."""
    pvc: PVCLossConfig = PVCLossConfig()
    """PVC term weights."""


_RETIRED_EVALUATION_FIELDS: frozenset[str] = frozenset({"compute_psnr", "compute_pvc"})
"""Removed ``evaluation`` fields that old ``config.json`` files still carry.

Stripped with a warning so those runs stay resumable; typos still fail."""


class FastValidationConfig(_Config):
    """Tier-1 validation: one fixed patch per patient, loss only.

    A dense per-epoch signal for the loss curve, the train/val gap and,
    optionally, ReduceLROnPlateau. Never feeds model selection.
    """

    enabled: bool = True
    """Run tier-1 validation."""
    every_n_epochs: int = Field(default=1, ge=1)
    """Epochs between tier-1 passes."""
    patch_size: tuple[int, int, int] | None = None
    """Patch extent; ``None`` reuses ``cropping.resolved_patch_size``."""
    drives_lr_plateau: bool = False
    """Let tier 1, not tier 2, drive ReduceLROnPlateau."""


class EvaluationConfig(_Config):
    """Validation, final evaluation and inference settings.

    VAA and body NMAE are always computed. With a lesion map in the batch the
    region metrics (CNR, RC, NMAE, Dice per kidney/lesion region) are added;
    ``docs/evaluation_metrics.md`` defines each one.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_fields(cls, data: Any) -> Any:  # noqa: ANN401
        """Strip retired keys so a pre-removal ``config.json`` still validates."""
        if not isinstance(data, dict):
            return data
        retired = _RETIRED_EVALUATION_FIELDS & data.keys()
        if not retired:
            return data
        names = ", ".join(f"evaluation.{name}" for name in sorted(retired))
        logger.warning("%s no longer exist and are ignored.", names)
        return {key: value for key, value in data.items() if key not in retired}

    checkpoint_dir: Path | None = None
    """Checkpoint directory; ``None`` = ``data.output_dir/checkpoints``."""
    checkpoint_name: str | None = None
    """Checkpoint stem without ``.pt``; ``None`` tries ``best_model``, then
    ``final_model``, then the last ``*.pt``."""
    save_inference_outputs: bool = True
    """Write per-case predictions next to the metrics."""
    cnr_dilation_radius: int = Field(default=2, ge=1)
    """Dilation radius in voxels for the ``cnr_map_*_dilation`` metrics."""
    compute_ssim: bool = False
    """Compute SSIM."""
    compute_dice: bool = True
    """Mirror ``region.dice`` into the scalar ``dice``."""
    dice_threshold_fraction: float = Field(default=0.4, gt=0.0, le=1.0)
    """A voxel is hot above this fraction of the prediction's robust maximum
    (the clinical 40 %-of-SUVmax rule)."""
    dice_window_dilation: int = Field(default=8, ge=0)
    """Radius in voxels of the neighbourhood Dice is scored in; 0 = whole body."""
    compute_vaa: bool = True
    """Compute voxel activity agreement."""
    vaa_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)
    """Relative tolerance of VAA."""
    use_shifted_window_inference: bool = True
    """Average a second sliding-window pass shifted by half a window."""
    full_volume_inference: bool = True
    """One forward pass over the whole volume (no seams); on out-of-memory falls
    back to sliding window (overlap >= 0.75, no shifted pass). Forces batch
    size 1."""
    cpu_stage_base_prediction_for_shifted_inference: bool = False
    """Keep the base pass on CPU during the shifted pass to lower peak VRAM."""
    inference_overlap: float = Field(default=0.25, ge=0.0, lt=1.0)
    """Sliding-window overlap."""
    log_image_every_n_epochs: int = Field(default=0, ge=0)
    """Write mid-axial validation slices every N epochs; 0 disables."""
    validate_every_n_epochs: int = Field(default=1, ge=1)
    """Epochs between full-volume validations; between them the last metrics
    are re-reported."""
    selection_smoothing_window: int = Field(default=1, ge=1)
    """Validation passes whose median selects ``best_model``, drives early
    stopping and is reported to the pruner; 1 = raw value."""
    fast_validation: FastValidationConfig = Field(default_factory=FastValidationConfig)
    """Tier-1 per-epoch patch validation (``val/patch/...``)."""
    val_after_training: bool = True
    """Evaluate the validation split after training."""
    final_test_after_training: bool = False
    """Evaluate the test split after training; keep off while tuning."""
    renormalize_to_input_counts: bool = False
    """Rescale the prediction so its summed activity matches the input's
    (physical space, before metrics and export)."""
    renorm_count_scope: Literal["body", "volume"] = "body"
    """Region the counts are summed over."""
    renorm_factor_bounds: tuple[float, float] = (0.2, 5.0)
    """Skip the rescale (and warn) when the factor falls outside these bounds."""
    renorm_apply_in_scope: bool = False
    """Apply the factor only inside the count scope."""
    renorm_feather_voxels: float = Field(default=0.0, ge=0.0)
    """Taper the factor to 1 over this many voxels outside the body; 0 = hard
    edge. Needs ``renorm_apply_in_scope`` and scope ``body``."""
    renorm_zero_outside: bool = False
    """Fade the prediction to zero across the feather band and beyond."""


class LRScheduler(StrEnum):
    """Learning-rate schedules the trainer can build."""

    NoScheduler = "none"
    WarmupCosine = "warmup_cosine"
    StepLR = "step"
    MultiStepLR = "multistep"
    CosineAnnealingLR = "cosine"
    ReduceLROnPlateau = "plateau"
    PolyLR = "poly"
    OneCycleLR = "one_cycle"


class LRSchedulerConfig(_Config):
    """Configuration for learning rate scheduler."""

    scheduler_type: LRScheduler = LRScheduler.NoScheduler
    """Schedule to build."""
    warmup_epochs: int = Field(default=0, ge=0)
    """Linear warm-up length for ``warmup_cosine``."""
    step_size: int = Field(default=5, ge=1)
    """Epochs between decays for ``step``."""
    gamma: float = Field(default=0.1, gt=0)
    """Decay factor for ``step``, ``multistep`` and ``plateau``."""
    milestones: list[int] = Field(default_factory=list)
    """Decay epochs for ``multistep``."""
    max_lr_factor: float = Field(default=10.0, gt=0)
    """``one_cycle`` peak: ``learning_rate * max_lr_factor``."""
    pct_start: float = Field(default=0.3, ge=0.0, le=1.0)
    """``one_cycle`` fraction spent warming up."""


class AugmentationConfig(_Config):
    """Spatial augmentation of training patches; off by default.

    Resampling augmentations interpolate input and target alike and so blur
    the detail a deblurring network must learn to recover; flips are lossless
    but mirror anatomy. Enable per transform, deliberately.
    """

    enabled: bool = False
    """Master switch."""
    random_flip: bool = False
    """Mirror flips on all three axes."""
    random_affine: bool = False
    """Rotation and translation (resamples, so it smooths the target)."""
    flip_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    """Flip probability per axis."""
    affine_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    """Affine probability."""
    affine_rotate_deg: float = Field(default=15.0, ge=0.0)
    """Maximum rotation in degrees."""
    affine_translate_voxels: float = Field(default=10.0, ge=0.0)
    """Maximum translation in voxels."""


class TrainingConfig(_Config):
    """Training hyperparameters and scheduler-related options."""

    num_epochs: int = Field(default=10, ge=1)
    """Training epochs."""
    batch_size: int = Field(default=4, ge=1)
    """Samples per step, per rank."""
    num_workers: int = Field(default=4, ge=0)
    """DataLoader workers."""
    pin_memory: bool = True
    """Pinned host memory for the loader."""
    patch_size: int = Field(default=64, ge=1)
    """Cubic patch edge; also sizes the cubic ``img_size`` models."""
    cache_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    """Fraction of training samples cached in RAM; keep 0 for patches of 128³
    and up (``scripts/estimate_cache_ram.py`` sizes it)."""
    learning_rate: float = Field(default=1e-3, gt=0)
    """Initial learning rate."""
    optimizer_type: Literal["adam", "adamw"] = "adam"
    """Optimizer. Pair a non-zero ``weight_decay`` with ``adamw``: Adam's coupled
    L2 is divided by the second moment (the builder warns)."""
    weight_decay: float = Field(default=0.0, ge=0.0)
    """Weight decay coefficient."""
    weight_decay_skip_norm_and_bias: bool = True
    """Keep 1-D parameters (norm gains, biases) and ``no_weight_decay()`` tables
    out of the decayed group."""
    init_from_checkpoint: Path | None = None
    """Load weights only (``best_model.pt``/``final_model.pt``, never
    ``latest.pt``) before training: pretrain → fine-tune, not ``--resume``."""
    init_from_strict: bool = True
    """Require an exact architecture match for ``init_from_checkpoint``."""
    early_stopping_patience: int | None = Field(default=None, ge=1)
    """Validations without improvement before stopping; ``None`` disables."""
    gradient_clip_norm: float = Field(default=float("inf"), gt=0)
    """Maximum gradient norm; ``inf`` disables clipping."""
    use_amp: bool = False
    """Automatic mixed precision."""
    amp_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    """Autocast dtype; bfloat16 needs no loss scaling."""
    compile_model: bool = True
    """``torch.compile`` the training forward pass; falls back to eager on
    failure. Evaluation always runs eager."""
    resume_checkpoint_every: int = Field(default=1, ge=0)
    """Write the ``latest.pt`` resume bundle every N epochs; 0 = never. A
    preemption signal always forces one."""
    lr_scheduler: LRSchedulerConfig = LRSchedulerConfig()
    """Learning-rate schedule."""
    augmentation: AugmentationConfig = AugmentationConfig()
    """Spatial augmentation."""


CUBIC_IMG_SIZE_MODELS: frozenset[str] = frozenset(
    {"swinir", "swinfir", "mamba", "swinunetr"}
)
"""Models the factory builds with a cubic ``img_size`` from ``training.patch_size``.

A non-cubic crop silently mis-sizes their windows and positional embeddings.
Kept here, not imported, so config stays torch-free;
``tests/config/test_z_slider_guard.py`` checks it against the factory."""


class CroppingConfig(_Config):
    """Patch sampling settings for memory-safe volumetric training."""

    enabled: bool = True
    """Crop patches; off trains on full volumes."""
    strategy: Literal["smart", "aimed", "aimed_lesion", "none"] = "smart"
    """Where to crop: ``smart`` foreground-biased, ``aimed`` toward segmentation
    labels, ``aimed_lesion`` toward lesion-map kidneys and lesions."""
    patch_geometry: Literal["cubic", "z_slider"] = "cubic"
    """Crop shape: ``cubic`` crops ``patch_size`` on every axis; ``z_slider``
    crops ``patch_size[0]`` along z and keeps the full in-plane extent."""
    z_slider_inplane: int | None = None
    """In-plane extent ``z_slider`` memory is sized against (the cohort's
    largest, from ``scripts/dataset_shape_stats.py``); required with it."""
    reference_patch_size: int | None = Field(default=None, gt=0)
    """Visit each patient ``round(reference**3 / crop_volume)`` times per epoch,
    keeping voxels per epoch constant across patch sizes; ``None`` = once."""
    patch_size: tuple[int, int, int] = (64, 64, 64)
    """Patch extent (D, H, W)."""
    foreground_prob: float = Field(default=0.7, ge=0.0, le=1.0)
    """Fraction of patches centred inside ``label_key``."""
    label_key: str = "body_mask"
    """Batch role that defines foreground (a role name, not a disk key)."""
    aimed_label_key: str = "seg"
    """Batch role the ``aimed`` strategy reads labels from."""
    aimed_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    """Fraction of patches aimed at target labels."""
    aimed_kidney_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    """Share of aimed patches that target the kidneys."""
    kidney_labels: list[int] = Field(
        default_factory=lambda: list(TOTALSEG_KIDNEY_LABELS)
    )
    """Segmentation labels of the kidneys (also read by the dataset check)."""
    other_target_labels: list[int] = Field(
        default_factory=lambda: list(TOTALSEG_NON_KIDNEY_TARGET_LABELS)
    )
    """Other segmentation labels aimed patches target."""

    MAX_CROPS_PER_PATIENT: ClassVar[int] = 64
    """Cap on visits per patient; past it the equalisation is partial."""

    @model_validator(mode="after")
    def _validate_z_slider(self) -> "CroppingConfig":
        """``z_slider`` cannot be sized without its in-plane extent."""
        if self.patch_geometry == "z_slider" and self.z_slider_inplane is None:
            msg = (
                "cropping.patch_geometry='z_slider' requires "
                "cropping.z_slider_inplane — the in-plane extent memory is "
                "sized against. Read it off scripts/dataset_shape_stats.py "
                "(the max of axes 1/2)."
            )
            raise ValueError(msg)
        return self

    @property
    def crops_per_patient(self) -> int:
        """Visits per patient per epoch, from the crop's volume.

        Volume, not first axis, so ``z_slider`` crops are priced correctly.
        """
        if self.reference_patch_size is None:
            return 1
        depth, height, width = self.memory_patch_size
        volume = depth * height * width
        if volume <= 0:
            return 1
        visits = round(self.reference_patch_size**3 / volume)
        return max(1, min(visits, self.MAX_CROPS_PER_PATIENT))

    @property
    def memory_patch_size(self) -> tuple[int, int, int]:
        """The extent a memory calculation should assume, never ``-1``."""
        if self.patch_geometry == "z_slider":
            inplane = int(self.z_slider_inplane or 0)
            return (self.patch_size[0], inplane, inplane)
        return self.patch_size

    @property
    def resolved_patch_size(self) -> tuple[int, int, int]:
        """The crop extent per axis; ``-1`` (MONAI's sentinel) = the full axis."""
        if self.patch_geometry == "z_slider":
            return (self.patch_size[0], -1, -1)
        return self.patch_size

    @field_validator("label_key", "aimed_label_key")
    @classmethod
    def _validate_role_name(cls, value: str) -> str:
        if value not in CANONICAL_ROLE_NAMES:
            msg = (
                f"cropping key {value!r} is not a canonical volume role; expected "
                f"one of {sorted(CANONICAL_ROLE_NAMES)} (disk keys such as "
                "'segmentation_body' belong in data.volumes)"
            )
            raise ValueError(msg)
        return value


class TrackingConfig(_Config):
    """Experiment tracking in the ``spectro_db`` catalog.

    Needs ``SPECTRO_WORKSTATION`` resolvable; otherwise tracking is skipped with
    a warning and the run proceeds.
    """

    run_name: str | None = None
    """Run name and catalog model id; ``None`` uses the ``data.output_dir``
    basename."""
    allow_overwrite: bool = False
    """Allow starting in an ``output_dir`` that holds a previous run."""
    register_model: bool = True
    """Register the finished model in the catalog; search trials turn it off
    because their checkpoints are deleted."""


class FloatSearchSpaceConfig(_Config):
    """Continuous search range for Optuna float suggestions."""

    min: float
    """Lower bound."""
    max: float
    """Upper bound; must exceed ``min``."""
    log: bool = False
    """Sample on a log scale."""
    step: float | None = Field(default=None, gt=0)
    """Discretisation step."""

    @model_validator(mode="after")
    def validate_bounds(self) -> "FloatSearchSpaceConfig":
        """Ensure float ranges are strictly increasing."""
        if self.max <= self.min:
            msg = "Float search range must satisfy max > min"
            raise ValueError(msg)
        return self


class IntSearchSpaceConfig(_Config):
    """Discrete search range for Optuna integer suggestions."""

    min: int
    """Lower bound."""
    max: int
    """Upper bound; must exceed ``min``."""
    step: int = Field(default=1, ge=1)
    """Step between values."""
    log: bool = False
    """Sample on a log scale."""

    @model_validator(mode="after")
    def validate_bounds(self) -> "IntSearchSpaceConfig":
        """Ensure integer ranges are strictly increasing."""
        if self.max <= self.min:
            msg = "Integer search range must satisfy max > min"
            raise ValueError(msg)
        return self


class OptimizationSearchSpaceConfig(_Config):
    """Declarative Optuna search space.

    Every range except ``learning_rate`` is optional: ``None`` keeps the
    composed config's value fixed across trials. Loss-weight ranges map onto
    ``losses.*`` / ``losses.pvc.weight_*``, model ranges onto the active
    architecture's sub-config.
    """

    learning_rate: FloatSearchSpaceConfig = Field(
        default_factory=lambda: FloatSearchSpaceConfig(
            min=1e-5,
            max=1e-2,
            log=True,
        )
    )
    """Range of ``training.learning_rate``."""
    weight_decay: FloatSearchSpaceConfig | None = None
    """Range of ``training.weight_decay``; search it on a log scale (1e-6..1e-1),
    not with grokking-literature magnitudes."""
    optimizer_type_choices: list[Literal["adam", "adamw"]] | None = None
    """Choices for ``training.optimizer_type``."""
    pvc_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc_weight``. Prefer fixing it and searching
    ``dice_weight`` alone: the ratio is what matters."""
    dice_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.dice_weight``."""
    rc_loss_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_rc``."""
    pvc_boundary_rmse_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_boundary_rmse``."""
    pvc_gradient_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_gradient``."""
    pvc_gaussblurred_gradient_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_gaussblurred_gradient``."""
    pvc_activity_conservation_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_activity_conservation``."""
    pvc_masked_gradient_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_masked_gradient``."""
    model_num_filters: IntSearchSpaceConfig | None = None
    """Range of ``<arch>.num_filters``."""
    model_num_blocks: IntSearchSpaceConfig | None = None
    """Range of ``<arch>.num_blocks``."""
    model_num_filters_wide: IntSearchSpaceConfig | None = None
    """Wider filter range, used only when the sampled ``model_num_blocks`` is at
    most ``model_num_filters_wide_max_blocks`` (shallow nets have memory to
    spare). Needs ``model_num_blocks``."""
    model_num_filters_wide_max_blocks: int | None = None
    """Deepest ``num_blocks`` that may use ``model_num_filters_wide``."""
    model_num_layers: IntSearchSpaceConfig | None = None
    """Range of the RSTB count (SwinIR / SwinFIR)."""
    model_num_heads: IntSearchSpaceConfig | None = None
    """Range of ``<arch>.num_heads``."""
    model_window_size: IntSearchSpaceConfig | None = None
    """Range of ``<arch>.window_size``."""
    model_state_dim: IntSearchSpaceConfig | None = None
    """Range of ``mamba.state_dim``."""
    model_expansion_factor: IntSearchSpaceConfig | None = None
    """Range of ``<arch>.expansion_factor``."""
    model_use_batchnorm_choices: list[bool] | None = None
    """Choices for ``<arch>.use_batchnorm``."""
    model_activation_choices: list[Literal["relu", "leaky_relu", "silu"]] | None = None
    """Choices for ``unet.activation``."""
    lr_scheduler_type_choices: list[LRScheduler] | None = None
    """Choices for ``training.lr_scheduler.scheduler_type``."""
    warmup_fraction: FloatSearchSpaceConfig | None = None
    """Warm-up as a fraction of ``num_epochs`` (transfers from search to
    retrain). Read only by ``warmup_cosine``."""
    lr_scheduler_pct_start: FloatSearchSpaceConfig | None = None
    """Range of ``one_cycle``'s ``pct_start``; tune this, not
    ``warmup_fraction``, when ``one_cycle`` is a choice."""
    batch_size_choices: list[int] | None = None
    """Choices for ``training.batch_size``."""
    patch_size_choices: list[int] | None = None
    """Explicit patch sizes; usually leave ``None`` and set
    ``search_patch_size``."""
    search_patch_size: bool = False
    """Search every multiple of ``2**depth`` in ``[min_patch_size,
    max_patch_size]``, depth being the deepest searched ``model_num_blocks``."""
    min_patch_size: int = 64
    """Smallest auto-searched patch size."""
    gradient_clip_norm: FloatSearchSpaceConfig | None = None
    """Range of ``training.gradient_clip_norm``."""
    pvc_l1_body_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l1_body``."""
    pvc_l1_other_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l1_other``."""
    pvc_l1_kidney_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l1_kidney``."""
    pvc_l1_lesion_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l1_lesion``."""
    pvc_l2_body_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l2_body``."""
    pvc_l2_other_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l2_other``."""
    pvc_l2_kidney_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l2_kidney``."""
    pvc_l2_lesion_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_l2_lesion``."""
    pvc_false_hotspot_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_false_hotspot``."""
    pvc_metabolic_fidelity_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_metabolic_fidelity``."""
    pvc_focal_frequency_weight: FloatSearchSpaceConfig | None = None
    """Range of ``losses.pvc.weight_focal_frequency``."""
    cropping_strategy_choices: (
        list[Literal["smart", "aimed", "aimed_lesion", "none"]] | None
    ) = None
    """Choices for ``cropping.strategy``."""
    max_patch_size: int = 384
    """Memory ceiling for a searched patch size."""

    def resolved_patch_size_choices(
        self, base_num_blocks: int | None = None
    ) -> list[int] | None:
        """Patch sizes to search: the explicit list, else derived from depth.

        With ``search_patch_size`` the choices are every multiple of
        ``2**depth`` in ``[min_patch_size, max_patch_size]``, depth being the
        deepest searched ``model_num_blocks``, else ``base_num_blocks``, else
        5. ``None`` when patch size is not searched. Deterministic, so the
        Optuna distribution is identical across trials.
        """
        if self.patch_size_choices is not None:
            return self.patch_size_choices
        if not self.search_patch_size:
            return None
        if self.model_num_blocks is not None:
            depth = self.model_num_blocks.max
        elif base_num_blocks is not None:
            depth = base_num_blocks
        else:
            depth = 5
        divisor = 2**depth
        start = ((max(self.min_patch_size, divisor) + divisor - 1) // divisor) * divisor
        return list(range(start, self.max_patch_size + 1, divisor))

    @model_validator(mode="after")
    def _validate_model_num_filters_wide(self) -> "OptimizationSearchSpaceConfig":
        """model_num_filters_wide only makes sense paired with a searched depth."""
        wide_set = self.model_num_filters_wide is not None
        threshold_set = self.model_num_filters_wide_max_blocks is not None
        if wide_set != threshold_set:
            msg = (
                "model_num_filters_wide and model_num_filters_wide_max_blocks "
                "must be set together"
            )
            raise ValueError(msg)
        if wide_set and self.model_num_blocks is None:
            msg = "model_num_filters_wide requires model_num_blocks to also be searched"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_patch_size_choices(self) -> "OptimizationSearchSpaceConfig":
        """Reject explicit patch sizes a searched UNet depth cannot halve.

        Every explicit choice must be positive, within ``max_patch_size`` and
        divisible by ``2**`` the deepest searched ``model_num_blocks``.
        Auto-derived choices are valid by construction.
        """
        if self.min_patch_size <= 0 or self.min_patch_size > self.max_patch_size:
            msg = (
                f"min_patch_size ({self.min_patch_size}) must be in "
                f"(0, max_patch_size={self.max_patch_size}]."
            )
            raise ValueError(msg)
        if not self.patch_size_choices:
            return self
        for patch in self.patch_size_choices:
            if patch <= 0:
                msg = f"patch_size choice must be positive, got {patch}"
                raise ValueError(msg)
            if patch > self.max_patch_size:
                msg = (
                    f"patch_size choice {patch} exceeds the memory-safe cap "
                    f"{self.max_patch_size}; a 3D forward pass would likely OOM. "
                    "Lower it or raise max_patch_size deliberately."
                )
                raise ValueError(msg)
            if self.model_num_blocks is not None:
                divisor = 2**self.model_num_blocks.max
                if patch % divisor != 0:
                    msg = (
                        f"patch_size choice {patch} is not divisible by "
                        f"2**{self.model_num_blocks.max}={divisor} (the deepest "
                        "searched num_blocks); a UNet cannot halve it that many "
                        "times. Use multiples of that divisor "
                        "(e.g. 64, 96, 128, 160, 192, 224, 256)."
                    )
                    raise ValueError(msg)
        return self


class ObjectiveWeightsConfig(_Config):
    """Weights of the Optuna objective terms (``core.metrics.objective``).

    One definition serves the pruner, ``best_model.pt`` selection and the final
    trial score. The recovery group penalises ``|1 - x|`` per validation case
    (so over- and undershoot cannot cancel) for the region-mean, hot-core and
    per-voxel RC, per-lesion RC, contrast recovery and CNR-vs-target terms; the
    denoising group adds body/global NMAE, out-of-body leakage and overshoot
    outside kidneys and lesions. Single-objective studies minimise the sum;
    ``multi_objective`` makes the two groups a Pareto pair.
    ``docs/evaluation_metrics.md`` defines every term.
    """

    kidney_rc: float = Field(default=1.0, ge=0)
    """``|1 - RC|`` of the kidney region mean."""
    lesion_rc: float = Field(default=1.0, ge=0)
    """``|1 - RC|`` of the pooled lesion region mean."""
    kidney_rc_hotcore: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the kidney hot core (peak recovery)."""
    lesion_rc_hotcore: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the lesion hot core."""
    kidney_rc_voxel: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the kidney per-voxel ratio."""
    lesion_rc_voxel: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the lesion per-voxel ratio."""
    body_rc: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the body region mean."""
    body_rc_voxel: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the body per-voxel ratio."""
    lesion_each_rc: float = Field(default=0.0, ge=0)
    """Size-weighted mean ``|1 - RC|`` over every lesion label of every case."""
    kidney_cnr_match: float = Field(default=0.0, ge=0)
    """Distance of the kidney CNR from the target's."""
    lesion_cnr_match: float = Field(default=0.0, ge=0)
    """Distance of the lesion CNR from the target's."""
    kidney_crc: float = Field(default=0.0, ge=0)
    """``|1 - contrast recovery|`` of the kidneys (noise-blind)."""
    lesion_crc: float = Field(default=0.0, ge=0)
    """``|1 - contrast recovery|`` of the lesions."""
    body_nmae: float = Field(default=1.0, ge=0)
    """Normalized MAE inside the body."""
    global_nmae: float = Field(default=0.0, ge=0)
    """Normalized MAE over the whole volume."""
    background: float = Field(default=0.0, ge=0)
    """Out-of-body leakage."""
    false_positive: float = Field(default=0.0, ge=0)
    """Mean overshoot in body voxels that are neither kidney nor lesion."""
    ring_rc: float = Field(default=0.0, ge=0)
    """``|1 - RC|`` of the body tissue within three 6-connected steps outside
    the lesions (kidneys and lesions excluded) — the dosimetry's marrow ring,
    where a lesion's residual spill-out lands."""
    lesion_size_weight_exponent: float = Field(default=1.0 / 3.0, ge=0)
    """A lesion weighs ``max(V, lesion_min_volume_ml) ** -this``; 0 weighs
    every lesion equally, 1/3 tracks the partial-volume deficit."""
    lesion_min_volume_ml: float = Field(default=1.0, gt=0)
    """Volume floor of the size weight."""
    lesion_min_voxels: int = Field(default=8, ge=1)
    """Lesions with fewer voxels are not scored (8 voxels = 0.5 ml at 4 mm)."""
    degenerate_case_penalty: float = Field(default=1.0, ge=0)
    """Charged per term when the prediction produced NaN where the input
    scored; 1.0 is the deviation of RC = 0."""


class MemoryLevelFitConfig(_Config):
    """One block depth's three peak-memory coefficients, from a probe fit."""

    param_coef: float = Field(gt=0)
    """GB per filter**2 — parameters and Adam state."""
    act_coef: float = Field(gt=0)
    """GB per (filter * voxel * sample) — filter-scaled activations."""
    act_base: float
    """GB per (voxel * sample) — the filter-independent activation remainder."""


class MemoryGuardConfig(_Config):
    """Prune sampled trials the closed-form memory model says cannot fit.

    Evaluated right after sampling (``core.memory_model``), before any model is
    built; the overshoot is published as an Optuna constraint, so TPE learns to
    avoid the region without a fictitious objective value. Coefficients come
    from ``scripts/probe_local_memory.py --mode model`` and are GPU-specific.
    """

    enabled: bool = False
    """Turn the guard on; needs ``budget_gb`` and ``levels``."""
    budget_gb: float | None = Field(default=None, gt=0)
    """Peak allocation a trial may reach; set it below the probe's ceiling
    (the probe recommends 90 %)."""
    levels: dict[int, MemoryLevelFitConfig] = Field(default_factory=dict)
    """Fits per block depth; a depth absent here is never blocked."""

    @model_validator(mode="after")
    def _validate_enabled_has_a_fit(self) -> "MemoryGuardConfig":
        if not self.enabled:
            return self
        if self.budget_gb is None or not self.levels:
            msg = (
                "optimization.memory_guard.enabled requires budget_gb and at "
                "least one entry in levels. Run scripts/probe_local_memory.py "
                "(--mode model) and copy the per-depth coefficients from its "
                "report."
            )
            raise ValueError(msg)
        return self


class OptimizationConfig(_Config):
    """Hyperparameter optimization configuration."""

    enabled: bool = False
    """Must be true for ``spectro optimize``."""
    objective_weights: ObjectiveWeightsConfig = Field(
        default_factory=ObjectiveWeightsConfig
    )
    """Weights of the study objective."""
    multi_objective: bool = False
    """Make the recovery and denoising penalties two objectives (NSGA-II);
    forces the pruner off."""
    prune_reference_loss: LossConfig | None = None
    """Fixed loss weighting scored on validation for ``prune_metric =
    reference_loss``, so trials with different sampled weights compare on one
    scale."""
    prune_metric: Literal[
        "reference_loss", "objective", "recovery", "recovery_full_volume"
    ] = "reference_loss"
    """What the pruner, early stopping and ``best_model.pt`` rank on during a
    search: ``objective`` (the study objective on full-volume validation) or
    ``reference_loss``. ``recovery*`` are aliases of ``objective``."""
    max_step_seconds: float = Field(default=0.0, ge=0.0)
    """Wall-clock ceiling for one training step; 0 disables. An overshoot is an
    Optuna constraint violation, not a bad objective value."""
    step_time_warmup_steps: int = Field(default=1, ge=0)
    """Steps per phase excused from ``max_step_seconds`` (cuDNN autotune,
    allocator growth)."""
    study_name: str = "spectro-default-study"
    """Optuna study name."""
    n_trials: int = Field(default=20, ge=1)
    """Trials per worker."""
    timeout_seconds: int | None = Field(default=None, ge=1)
    """Per-worker wall-time limit."""
    sampler: Literal["tpe", "random"] = "tpe"
    """Optuna sampler."""
    pruner: Literal["none", "hyperband", "asha", "median"] = "none"
    """Optuna pruner."""
    storage: str | None = None
    """Study storage URL (``journal:///path`` for distributed workers)."""
    load_if_exists: bool = True
    """Continue an existing study of the same name."""
    min_resource: int = Field(default=1, ge=1)
    """ASHA/Hyperband minimum resource in epochs."""
    max_resource: int | None = Field(default=None, ge=1)
    """ASHA/Hyperband maximum resource in epochs."""
    reduction_factor: int = Field(default=3, ge=2)
    """ASHA/Hyperband promotion factor."""
    min_early_stopping_rate: int = Field(default=0, ge=0)
    """ASHA minimum early-stopping rate."""
    memory_guard: MemoryGuardConfig = Field(default_factory=MemoryGuardConfig)
    """Closed-form memory feasibility check."""
    search_space: OptimizationSearchSpaceConfig = Field(
        default_factory=OptimizationSearchSpaceConfig
    )
    """Parameter ranges."""


class ExperimentConfig(_Config):
    """Top-level validated configuration loaded from YAML."""

    runtime: RuntimeConfig = RuntimeConfig()
    """Seed, device and distribution."""
    data: DataConfig
    """Dataset locations and volume schema."""
    model: ModelConfig = ModelConfig()
    """Architecture."""
    input_normalization: InputNormalizationConfig = InputNormalizationConfig()
    """Input and target scaling."""
    training: TrainingConfig = TrainingConfig()
    """Optimisation loop."""
    cropping: CroppingConfig = CroppingConfig()
    """Patch sampling."""
    losses: LossConfig = LossConfig()
    """Loss weights."""
    evaluation: EvaluationConfig = EvaluationConfig()
    """Validation and evaluation."""
    tracking: TrackingConfig = TrackingConfig()
    """Catalog tracking."""
    optimization: OptimizationConfig = OptimizationConfig()
    """Hyperparameter search."""

    @model_validator(mode="after")
    def _resolve_auto_device(self) -> "ExperimentConfig":
        """Replace ``runtime.device=auto`` with the device this machine has.

        Here and not on ``RuntimeConfig``: the class default above builds a
        ``RuntimeConfig`` at import, and resolving there would import torch
        with the config layer.
        """
        if self.runtime.device == "auto":
            from spectro_nn.core.devices import best_available_device

            self.runtime = self.runtime.model_copy(
                update={"device": best_available_device()}
            )
        return self

    @model_validator(mode="after")
    def _validate_patch_geometry_supports_model(self) -> "ExperimentConfig":
        """Reject ``z_slider`` on models built for a cubic input.

        Nothing would raise at run time — the model trains on windows and
        embeddings sized for a cube it never receives — so this must fail at
        compose time.
        """
        if self.cropping.patch_geometry != "z_slider":
            return self
        name = str(self.model.name).lower()
        if name in CUBIC_IMG_SIZE_MODELS:
            msg = (
                f"cropping.patch_geometry='z_slider' is not supported with "
                f"model={name}: it is built with a cubic img_size derived from "
                f"training.patch_size, which a z-slider crop does not produce. "
                f"Use patch_geometry='cubic', or a fully convolutional model "
                f"(unet, restormer)."
            )
            raise ValueError(msg)
        return self
