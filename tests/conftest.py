"""Root pytest fixtures shared across every test layer.

Module level imports **only** stdlib, ``numpy`` and ``pytest``. This file is
imported for every collection — ``import spectro_nn.core.*`` pulls torch and
MONAI (~1-3 s), which would turn ``pytest tests/config`` from a sub-second run
into a multi-second one. Fixtures that need torch import it inside their body
(``tests/test_import_weight.py`` pins this invariant).

Vocabulary used throughout:

* **role** — a canonical pipeline name (``input``, ``target``, ``seg``,
  ``body_mask``, ``lesion_map``).
* **role slot** — the per-volume handle the builders accept: ``input_0``,
  ``input_1``, …, ``target``, ``seg``, ``body_mask``, ``lesion_map`` and any
  extra key name. ``key_order`` / ``omit`` / ``corrupt`` are keyed by slot.
* **disk key** — the array name inside an NPZ archive (``recon_act_conc``,
  ``smi_map``, ``segmentation_body`` …).
"""

from __future__ import annotations

import dataclasses
import signal
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------------------
# Disk-key sets
# ---------------------------------------------------------------------------

#: The key set shipped in ``configs/hydra/data/{cluster,nuk,mac}.yaml``.
PRODUCTION_DISK_KEYS: dict[str, object] = {
    "input": ["recon_act_conc", "rho_map"],
    "target": "smi_map",
    "seg": "segmentation",
    "body_mask": "segmentation_body",
    "lesion_map": "lesion_maps",
}

#: The older key set the root ``check_dataset.py`` script still assumes.
LEGACY_DISK_KEYS: dict[str, object] = {
    "input": ["recon_noisy_act_conc", "rho_map"],
    "target": "true_act_conc",
    "seg": "segmentation",
    "body_mask": "segmentation_body",
    "lesion_map": None,
}

_ROLE_SLOTS_FIXED: tuple[str, ...] = ("target", "seg", "body_mask", "lesion_map")
_CORRUPTIONS: frozenset[str] = frozenset({"nan", "inf", "zeros", "shape", "ndim"})


def _input_disk_keys(disk_keys: Mapping[str, object]) -> list[str]:
    raw = disk_keys["input"]
    return [str(raw)] if isinstance(raw, str) else [str(k) for k in raw]  # type: ignore[union-attr]


def role_slots(disk_keys: Mapping[str, object]) -> dict[str, str]:
    """Return ``{slot: disk_key}`` for every volume ``disk_keys`` declares.

    Slots are ``input_<i>`` per input channel plus the fixed auxiliary roles;
    roles mapped to ``None`` (e.g. no lesion map) are omitted.
    """
    slots: dict[str, str] = {
        f"input_{i}": key for i, key in enumerate(_input_disk_keys(disk_keys))
    }
    for role in _ROLE_SLOTS_FIXED:
        value = disk_keys.get(role)
        if value is not None:
            slots[role] = str(value)
    return slots


def _block(shape: Sequence[int], lo: float, hi: float) -> tuple[slice, ...]:
    return tuple(slice(int(n * lo), max(int(n * hi), int(n * lo) + 1)) for n in shape)


def _fill_volume(
    slot: str,
    shape: tuple[int, ...],
    rng: np.random.Generator,
    *,
    kidney_labels: Sequence[int],
    lesion_labels: Sequence[int],
) -> np.ndarray:
    """Synthesize one plausible volume for a role slot.

    * ``input_0`` / ``target``: activity-like, uniform in ``[0, 40)``.
    * ``input_1`` (and further inputs): HU-like, uniform in ``[-1000, 2000)``.
    * ``seg``: zeros with one block per kidney label and one label-5 organ.
    * ``body_mask``: 1 inside the interior, 0 on the border.
    * ``lesion_map``: kidneys as 1/2, lesions as ``lesion_labels``.
    """
    if slot in ("input_0", "target"):
        return rng.uniform(0.0, 40.0, shape).astype(np.float32)
    if slot.startswith("input_"):
        return rng.uniform(-1000.0, 2000.0, shape).astype(np.float32)
    vol = np.zeros(shape, dtype=np.float32)
    if slot == "body_mask":
        vol[_block(shape, 1 / 8, 7 / 8)] = 1.0
        return vol
    if slot == "seg":
        labels = list(kidney_labels) or [2, 3]
        vol[_block(shape, 1 / 4, 1 / 2)] = float(labels[0])
        vol[_block(shape, 1 / 2, 3 / 4)] = float(labels[-1])
        vol[_block(shape, 1 / 8, 1 / 4)] = 5.0
        return vol
    if slot == "lesion_map":
        vol[_block(shape, 1 / 4, 1 / 2)] = 1.0
        vol[_block(shape, 1 / 2, 3 / 4)] = 2.0
        for i, label in enumerate(lesion_labels):
            lo = 5 / 8 + i / 16
            vol[_block(shape, lo, lo + 1 / 8)] = float(label)
        return vol
    return rng.uniform(0.0, 1.0, shape).astype(np.float32)


def _corrupt(array: np.ndarray, kind: str) -> np.ndarray:
    if kind not in _CORRUPTIONS:
        msg = f"unknown corruption {kind!r}; expected one of {sorted(_CORRUPTIONS)}"
        raise ValueError(msg)
    if kind == "nan":
        array = array.copy()
        array.flat[0] = np.nan
        return array
    if kind == "inf":
        array = array.copy()
        array.flat[0] = np.inf
        return array
    if kind == "zeros":
        return np.zeros_like(array)
    if kind == "shape":
        return array[..., :-1].copy()
    return array[0].copy()  # ndim


def write_npz_patient(
    path: Path,
    *,
    disk_keys: Mapping[str, object] = PRODUCTION_DISK_KEYS,
    shape: tuple[int, ...] = (8, 8, 8),
    key_order: Sequence[str] | None = None,
    omit: Iterable[str] = (),
    corrupt: Mapping[str, str] | None = None,
    kidney_labels: Sequence[int] = (2, 3),
    lesion_labels: Sequence[int] = (3,),
    compressed: bool = False,
    seed: int = 0,
    extra: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Write one flat per-patient NPZ archive and return its path.

    ``key_order`` lists role slots (``input_1``, ``target`` …) in the order the
    arrays are written — ``np.savez`` preserves insertion order, which is what
    makes the first-member fallback in ``_load_volume`` deterministic to test.
    Slots not listed are appended in their natural order. ``omit`` drops slots;
    ``corrupt`` maps slot → ``nan | inf | zeros | shape | ndim``; ``extra``
    adds arbitrary disk keys after the role arrays.
    """
    rng = np.random.default_rng(seed)
    slots = role_slots(disk_keys)
    omitted = set(omit)
    corruptions = dict(corrupt or {})
    ordered = [*(key_order or ()), *(s for s in slots if s not in (key_order or ()))]

    arrays: dict[str, np.ndarray] = {}
    for slot in ordered:
        if slot in omitted:
            continue
        if slot in slots:
            disk_key = slots[slot]
            array = _fill_volume(
                slot,
                shape,
                rng,
                kidney_labels=kidney_labels,
                lesion_labels=lesion_labels,
            )
        elif extra is not None and slot in extra:
            disk_key, array = slot, np.asarray(extra[slot])
        else:
            msg = f"key_order names unknown slot {slot!r}; known: {sorted(slots)}"
            raise ValueError(msg)
        if slot in corruptions:
            array = _corrupt(array, corruptions[slot])
        arrays[disk_key] = array
    for name, array in (extra or {}).items():
        arrays.setdefault(name, np.asarray(array))

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = np.savez_compressed if compressed else np.savez
    writer(path, **arrays)
    return path


# ---------------------------------------------------------------------------
# Synthetic datasets
# ---------------------------------------------------------------------------

Layout = str  # "flat_npz" | "patient_npz" | "nifti_stub" | "nifti"
_LAYOUTS: frozenset[str] = frozenset({"flat_npz", "patient_npz", "nifti_stub", "nifti"})


@dataclasses.dataclass(frozen=True)
class SyntheticDataset:
    """A synthetic ``<root>/<split>/…`` dataset written by ``synthetic_dataset``."""

    root: Path
    layout: Layout
    splits: tuple[str, ...]
    patients: dict[str, tuple[str, ...]]
    disk_keys: dict[str, object]
    shape: tuple[int, ...]
    key_order: tuple[str, ...] | None

    def split_path(self, split: str) -> Path:
        return self.root / split

    def patient_files(self, split: str) -> list[Path]:
        """Every patient archive (flat) or directory (per-patient layouts)."""
        base = self.split_path(split)
        if self.layout == "flat_npz":
            return sorted(base.glob("*.npz"))
        return sorted(p for p in base.iterdir() if p.is_dir())

    @property
    def input_keys(self) -> list[str]:
        return _input_disk_keys(self.disk_keys)


def _write_patient_dir(
    patient_dir: Path,
    layout: Layout,
    arrays: dict[str, np.ndarray],
) -> None:
    patient_dir.mkdir(parents=True, exist_ok=True)
    for disk_key, array in arrays.items():
        if layout == "patient_npz":
            np.savez(patient_dir / f"{disk_key}.npz", array=array)
        elif layout == "nifti_stub":
            (patient_dir / f"{disk_key}.nii.gz").touch()
        elif layout == "nifti":
            import nibabel as nib

            nib.save(
                nib.Nifti1Image(array, affine=np.eye(4)),
                str(patient_dir / f"{disk_key}.nii.gz"),
            )


def _patient_arrays(tmp: Path, **kwargs: object) -> dict[str, np.ndarray]:
    """Materialise a patient via ``write_npz_patient`` and read the arrays back."""
    path = write_npz_patient(tmp, **kwargs)  # type: ignore[arg-type]
    with np.load(path) as loaded:
        arrays = {k: loaded[k] for k in loaded.files}
    path.unlink()
    return arrays


SyntheticDatasetFactory = Callable[..., SyntheticDataset]


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> SyntheticDatasetFactory:
    """Factory building a ``<root>/<split>/…`` dataset in one of four layouts.

    ``make(layout="flat_npz", patients={"train": 3, "val": 2, "test": 2},
    disk_keys=PRODUCTION_DISK_KEYS, shape=(8, 8, 8), key_order=None,
    per_patient=None, root=None)``. ``per_patient`` maps ``"<split>/<name>"``
    → extra ``write_npz_patient`` kwargs (``omit``, ``corrupt``, ``extra`` …)
    so single patients can be broken deliberately. Patient names are
    ``patient_000``, ``patient_001`` … per split.
    """

    def make(
        layout: Layout = "flat_npz",
        patients: Mapping[str, int] | None = None,
        *,
        disk_keys: Mapping[str, object] = PRODUCTION_DISK_KEYS,
        shape: tuple[int, ...] = (8, 8, 8),
        key_order: Sequence[str] | None = None,
        per_patient: Mapping[str, Mapping[str, object]] | None = None,
        root: Path | None = None,
        **patient_kwargs: object,
    ) -> SyntheticDataset:
        if layout not in _LAYOUTS:
            msg = f"unknown layout {layout!r}; expected one of {sorted(_LAYOUTS)}"
            raise ValueError(msg)
        counts = dict(patients or {"train": 3, "val": 2, "test": 2})
        base = root or tmp_path / "dataset"
        overrides = dict(per_patient or {})
        names: dict[str, tuple[str, ...]] = {}
        seed = 0
        for split, count in counts.items():
            split_names: list[str] = []
            for index in range(count):
                name = f"patient_{index:03d}"
                split_names.append(name)
                kwargs: dict[str, object] = {
                    "disk_keys": disk_keys,
                    "shape": shape,
                    "key_order": key_order,
                    "seed": seed,
                    **patient_kwargs,
                    **overrides.get(f"{split}/{name}", {}),
                }
                seed += 1
                if layout == "flat_npz":
                    write_npz_patient(base / split / f"{name}.npz", **kwargs)  # type: ignore[arg-type]
                else:
                    arrays = _patient_arrays(base / split / f"{name}.tmp.npz", **kwargs)
                    _write_patient_dir(base / split / name, layout, arrays)
            (base / split).mkdir(parents=True, exist_ok=True)
            names[split] = tuple(split_names)
        return SyntheticDataset(
            root=base,
            layout=layout,
            splits=tuple(counts),
            patients=names,
            disk_keys=dict(disk_keys),
            shape=tuple(shape),
            key_order=tuple(key_order) if key_order else None,
        )

    return make


# ---------------------------------------------------------------------------
# Config dicts
# ---------------------------------------------------------------------------

ConfigForm = str  # "legacy" | "volumes" | "both"


def _data_block_legacy(disk_keys: Mapping[str, object]) -> dict[str, object]:
    return {
        "target_key": disk_keys["target"],
        "seg_key": disk_keys["seg"],
        "body_mask_key": disk_keys["body_mask"],
        "lesion_map_key": disk_keys.get("lesion_map"),
        "model_input_keys": list(_input_disk_keys(disk_keys)),
        "passthrough_keys": list(disk_keys.get("passthrough", []) or []),  # type: ignore[arg-type]
    }


def _data_block_volumes(disk_keys: Mapping[str, object]) -> dict[str, object]:
    return {
        "volumes": {
            "input": list(_input_disk_keys(disk_keys)),
            "target": disk_keys["target"],
            "seg": disk_keys["seg"],
            "body_mask": disk_keys["body_mask"],
            "lesion_map": disk_keys.get("lesion_map"),
            "passthrough": list(disk_keys.get("passthrough", []) or []),  # type: ignore[arg-type]
        }
    }


TinyConfigFactory = Callable[..., dict[str, object]]
_FORMS: frozenset[str] = frozenset({"legacy", "volumes", "both"})


def _tiny_data_block(
    form: ConfigForm,
    keys: Mapping[str, object],
    dataset: SyntheticDataset | None,
    output_dir: Path | str | None,
) -> dict[str, object]:
    if form not in _FORMS:
        msg = f"unknown form {form!r}; expected one of {sorted(_FORMS)}"
        raise ValueError(msg)
    default_out = dataset.root / "out" if dataset else "."
    data: dict[str, object] = {
        "train_path": str(dataset.split_path("train")) if dataset else ".",
        "val_path": str(dataset.split_path("val")) if dataset else ".",
        "eval_path": str(dataset.split_path("test")) if dataset else ".",
        "output_dir": str(output_dir or default_out),
    }
    if form in ("legacy", "both"):
        data.update(_data_block_legacy(keys))
    if form in ("volumes", "both"):
        data.update(_data_block_volumes(keys))
    return data


def _tiny_config_skeleton(
    data: dict[str, object], in_channels: int, patch: int
) -> dict[str, object]:
    return {
        "runtime": {"device": "cpu", "distributed": "off"},
        "data": data,
        "model": {
            "name": "unet",
            "in_channels": in_channels,
            "out_channels": 1,
            "num_filters": 4,
            "num_blocks": 2,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 1,
            "num_workers": 0,
            "patch_size": patch,
            "use_amp": False,
            "compile_model": False,
            "cache_rate": 0.0,
        },
        "cropping": {"enabled": True, "patch_size": [patch, patch, patch]},
        "input_normalization": {"method": "none", "clip_to_unit_range": False},
        "evaluation": {"compute_ssim": False},
    }


def _merge_blocks(config: dict[str, object], blocks: Mapping[str, object]) -> None:
    for block, value in blocks.items():
        existing = config.get(block)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            existing.update(value)
        else:
            config[block] = value


@pytest.fixture
def tiny_experiment_config() -> TinyConfigFactory:
    """Factory returning a plain, torch-free ``ExperimentConfig`` dict.

    ``make(form="legacy", *, dataset=None, output_dir=None, disk_keys=None,
    patch=8, **blocks)``. ``form`` selects how volume keys are spelled:
    ``legacy`` (flat ``target_key`` …), ``volumes`` (nested ``data.volumes``)
    or ``both``. Without ``dataset`` the split paths point at ``"."``. Extra
    ``blocks`` are merged over the top-level config (``model=…``, ``training=…``).
    """

    def make(
        form: ConfigForm = "legacy",
        *,
        dataset: SyntheticDataset | None = None,
        output_dir: Path | str | None = None,
        disk_keys: Mapping[str, object] | None = None,
        patch: int = 8,
        **blocks: object,
    ) -> dict[str, object]:
        keys = dict(
            disk_keys or (dataset.disk_keys if dataset else PRODUCTION_DISK_KEYS)
        )
        data = _tiny_data_block(form, keys, dataset, output_dir)
        config = _tiny_config_skeleton(data, len(_input_disk_keys(keys)), patch)
        _merge_blocks(config, blocks)
        return config

    return make


# ---------------------------------------------------------------------------
# Trained-run factory
# ---------------------------------------------------------------------------

TrainedRunFactory = Callable[..., dict[str, Path]]


@pytest.fixture
def trained_run_factory(tiny_experiment_config: TinyConfigFactory) -> TrainedRunFactory:
    """Factory writing a tiny UNet checkpoint + YAML config into a directory.

    ``make(root, *, model_input_keys=("recon_noisy_act_conc",), patch=16,
    normalization_method="none", lesion_map_key=None, **blocks)`` returns
    ``{"config": <yaml>, "ckpt": <state_dict.pt>, "root": root}``. Replaces
    the per-file ``trained_run`` fixtures in ``test_inference.py`` /
    ``test_salience.py``; each file keeps a 3-line local ``trained_run`` that
    calls this so its tests stay untouched. torch is imported lazily.
    """

    def make(
        root: Path,
        *,
        model_input_keys: Sequence[str] = ("recon_noisy_act_conc",),
        patch: int = 16,
        normalization_method: str = "none",
        lesion_map_key: str | None = None,
        **blocks: object,
    ) -> dict[str, Path]:
        import torch
        import yaml

        from spectro_nn.config.experiment import ExperimentConfig
        from spectro_nn.core.networks.factory import build_model

        disk_keys: dict[str, object] = {
            "input": list(model_input_keys),
            "target": "true_act_conc",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
            "lesion_map": lesion_map_key,
        }
        cfg = tiny_experiment_config(
            "legacy",
            output_dir=root,
            disk_keys=disk_keys,
            patch=patch,
            model={"num_filters": 8},
            input_normalization={"method": normalization_method},
            **blocks,
        )
        data = cfg["data"]
        assert isinstance(data, dict)
        data.update(
            {
                "train_path": str(root),
                "val_path": str(root),
                "eval_path": str(root),
            }
        )
        config = ExperimentConfig.model_validate(cfg)
        config_path = root / "config.yaml"
        config_path.write_text(yaml.safe_dump(cfg))
        net = build_model(config.model, patch)
        ckpt = root / "model.pt"
        torch.save(net.state_dict(), ckpt)
        return {"config": config_path, "ckpt": ckpt, "root": root}

    return make


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


@pytest.fixture
def reset_precheck_cache() -> Iterator[None]:
    """Clear the dataset-precheck memo before and after a test (no-op pre-§5)."""
    try:
        from spectro_nn.application import data_precheck
    except ImportError:  # pragma: no cover - only before §5 lands
        yield
        return
    data_precheck.reset_precheck_cache()
    yield
    data_precheck.reset_precheck_cache()


# ---------------------------------------------------------------------------
# Working-directory hygiene
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _isolated_spectro_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point the workspace and the catalog workstation at a session tmp dir.

    Unset, ``SPECTRO_HOME`` is ``~/spectro-nn`` and an unknown host resolves
    the ``local`` catalog workstation there, so any test that trains or looks
    up an alias would create ``~/spectro-nn/.spectro/db.sqlite3``; on a site
    machine the hostname hint would reach the real site catalog instead.
    Tests of the detection itself ``delenv`` these per test.
    """
    home = tmp_path_factory.mktemp("spectro_home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SPECTRO_HOME", str(home))
        patch.setenv("SPECTRO_WORKSTATION", "local")
        yield


_SHUTDOWN_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGUSR1", "SIGTERM", "SIGINT")
    if hasattr(signal, name)
)


@pytest.fixture(autouse=True)
def _restore_signal_handlers() -> Iterator[None]:
    """Undo shutdown handlers a test installed by training in-process.

    ``spectro train`` and ``Trainer.run`` claim SIGINT among others; leaked
    into the session, the next Ctrl+C on pytest itself would only set the
    shutdown flag, and a flag left set would cut a later test's training
    loop short after its first epoch.
    """
    saved = {sig: signal.getsignal(sig) for sig in _SHUTDOWN_SIGNALS}
    yield
    for sig, handler in saved.items():
        if handler is not None:
            signal.signal(sig, handler)
    shutdown = sys.modules.get("spectro_nn.slurm_signals")
    if shutdown is not None:
        shutdown.reset_shutdown_state()


@pytest.fixture(autouse=True)
def _no_stray_repo_writes() -> Iterator[None]:
    """Fail any test that writes into the repo root instead of ``tmp_path``.

    A ``MagicMock`` config whose ``data.output_dir`` was never set makes
    ``output_dir / "checkpoints"`` a MagicMock too, and the artifact writers
    then ``mkdir(parents=True)`` a literal
    ``MagicMock/mock.data.output_dir.__truediv__()/<id>/`` tree under the
    current directory.

    Only the top level is compared — one ``iterdir`` per test, so this stays
    cheap enough to run on every one of them.
    """
    before = set(_REPO_ROOT.iterdir())
    yield
    strays = sorted(p.name for p in set(_REPO_ROOT.iterdir()) - before)
    assert not strays, (
        f"test created {strays} in the repo root; write to tmp_path instead"
    )
