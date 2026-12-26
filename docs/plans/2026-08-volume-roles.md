# Phase A — Typed volume roles, versioned dataset schema, start-of-training data checker

> **Status:** Historical · implemented by 2026-09-17 — `core/volume_roles.py`, `data.volumes`
> (`DatasetSchema`), `data.check`, `application/data_precheck.py` and
> `spectro check-data` are on `main`. Current user-facing reference:
> [../cli/check-data.md](../cli/check-data.md) and
> [../hydra.md](../hydra.md#data). This document is the delivery plan as written;
> line numbers and file names below are from before the change.

## Context

Three separate namespaces name the same physical volumes, and nothing translates between them consistently:

1. **Canonical pipeline keys** — `core/data/transforms.py:34-39`: `INPUT_KEY="input"`, `TARGET_KEY="target"`, `SEG_KEY="seg"`, `BODY_MASK_KEY="body_mask"`, `LESION_MAP_KEY="lesion_map"`.
2. **On-disk NPZ keys** — `DataConfig` in `config/experiment.py:96-105`: `target_key` (`"smi_map"` in shipped configs), `seg_key="segmentation"`, `body_mask_key="segmentation_body"`, `lesion_map_key="lesion_maps"`, `model_input_keys=["recon_act_conc","rho_map"]`, `passthrough_keys`.
3. **Derived keys** built by f-string — `{key}_norm_mean`, `{key}_fg_indices`, `{key}_aimed_kidney_coords`, plus written outputs `inference`, `inference_denormalized`, `salience`, …

`model_input_keys` and `passthrough_keys` live in **both** namespaces at once and are never translated. `CroppingConfig.label_key`/`aimed_label_key` (`experiment.py:575-576`) hold *canonical* names while `DataConfig` holds *disk* names, with nothing enforcing either. Six independent alias tables exist for the same volumes (`_source_key_map`, `_dosimetry._pick_key` chains, `_evalpreds._npz_get` pairs, `check_dataset.REQUIRED_KEYS`, `check_calibration_gap._RECON_KEYS`, frontend substring heuristics), and `check_dataset.py`'s copy is already stale against the shipped data configs.

The cost is not stylistic. Verified during planning:

**Live bug — percentile stats read the wrong array.** `_source_key_map()` (`adapters/npz_nifti_adapter.py:521-529`) maps only TARGET/SEG/BODY_MASK/LESION_MAP; model input keys have **no entry**. `_compute_global_percentiles` (`:264-299`) passes `resolved_map.get(key)` → `None` for `recon_act_conc`, and on the flat-NPZ layout `entry["recon_act_conc"]` is the whole archive path. `_load_volume(archive, npz_key=None)` (`:229-256`) then falls through `"array"` to **`loaded[loaded.files[0]]`** — an arbitrary archive member in `np.savez` insertion order. With `share_input_target_scale=True` (default) that number is then copied onto the target scale too (`_apply_shared_target_scale`, `:490-505`). If `rho_map` (HU, −1000…2000) happens to be written first, the global scale is off by orders of magnitude with no error. Masked today only by luck of write order.

**Second hole.** `_artifact_matches` (`:611-645`) compares `normalized_keys`, which contains the literal `"target"` — so it cannot tell `target_key=true_act_conc` from `target_key=smi_map`. With `share_input_target_scale=False`, a stale `normalization_stats.yaml` is reused against a different target volume.

**Failures land late.** A missing NPZ key on patient N>1 raises `KeyError` lazily inside `LoadNpzKeysd.__call__` (`transforms.py:118-124`) — mid-CacheDataset-fill or mid-epoch, long after the tracking run was created and artifacts written. A patient directory missing one volume is **silently dropped** (`:203-205`). `_detect_format` inspects only the first patient.

Intended outcome: one canonical role vocabulary, one versioned schema declaring which disk key fills which role, one hard-failing data check that runs before any run artifact exists, and the two silent-wrong-number bugs closed — with every existing `config.json` under `outputs/` and every `models.config` row in the catalog still loading, so no trained model is stranded.

This is phase 1 of a larger restructure (RunBundle manifest, dosimetry re-layering, frontend regroup, trainer/evaluator split, script consolidation are all out of scope — see §7).

---

## Branch

```bash
git switch -c refactor/volume-roles      # off frontend/flow-overhaul, HEAD 3cd44ed
```

HEAD moved during planning (`3cd44ed`, not `72a6dba`). Branch off current HEAD.

---

## 1. Test foundation — before any `src/` change

The repo has **zero `conftest.py`** files, 56 test files, ~685 tests, four duplicated synthetic-NPZ builders, two duplicated `trained_run` fixtures, and no test that runs a real training loop.

### `tests/conftest.py` (new — the first in the repo)

Module level imports **only** stdlib + `numpy` + `pytest`. Every fixture needing torch/monai/`spectro_nn.core` imports **inside its body** — the established idiom (`tests/adapters/test_sqlite_catalog_adapter.py:54`). A root conftest is imported for every collection; `import spectro_nn.core.*` costs 2.9 s and pulls torch (measured), which would turn `pytest tests/config` from ~0.3 s into ~5 s.

Contents:

- `PRODUCTION_DISK_KEYS` / `LEGACY_DISK_KEYS` — the shipped key set (`configs/hydra/data/mac.yaml`) and the older one `check_dataset.py` still assumes.
- `write_npz_patient(path, *, disk_keys, shape, key_order, omit, corrupt, kidney_labels, lesion_labels, compressed, seed, extra) -> Path` — module function. `key_order` is load-bearing: it makes the percentile bug deterministically testable by putting `rho_map` first. `omit` drives silent-drop and late-`KeyError` tests; `corrupt` (`"nan"|"inf"|"zeros"|"shape"|"ndim"`) drives content rules. Seeded via `default_rng`.
- `synthetic_dataset` fixture → factory returning a frozen `SyntheticDataset(root, layout, splits, patients, disk_keys, shape, key_order)`. Layouts: `flat_npz` (production), `patient_npz`, `nifti_stub` (touched-empty, matching today's `_make_dummy_nifti_files`), `nifti` (real, function-local `import nibabel`).
- `tiny_experiment_config` fixture → returns a plain `dict` (torch-free, usable for both `model_validate` and `yaml.safe_dump`). Parameter `form: "legacy" | "volumes" | "both"` is what makes the back-compat matrix testable.
- `trained_run_factory` fixture — replaces the two duplicated `trained_run` fixtures. A **factory**, not a plain fixture: `test_inference.py` needs `input_normalization.method="none"`, `test_salience.py` needs `lesion_map_key`. Each file keeps a 3-line local `trained_run` calling it, so the ~20 tests taking `trained_run: dict[str, Path]` are untouched.

Builders replaced: `tests/adapters/test_nifti_adapter.py:14,21`, `tests/application/test_inference.py:251,346`, `tests/application/test_salience.py:51`.
Builder **kept**: `tests/cli/test_dosimetry.py:52 _write_timepoints` — it encodes mono-exponential decay physics and fixed L2/L3 vertebra geometry that 30+ dosimetry tests assert against. A generic factory should not own that.

### `tests/test_import_weight.py` (new)

Executable invariant, not a convention. Subprocess-based so other tests' imports don't pollute `sys.modules`:

- `test_config_layer_does_not_import_torch` — `python -c "import spectro_nn.config.experiment; print('torch' in sys.modules)"` must print `False`.
- `test_root_conftest_does_not_import_torch` — same, importing `tests/conftest.py` by path.

### Characterization tests — must pass against **unchanged** `src/`

These are the regression contract. After every later phase they pass with **no assertion edits**, except the three deliberate inversions in §4 and the updates in §1.1.

| File | Pins |
|---|---|
| `tests/adapters/test_npz_adapter_format_detection.py` (new) | `_detect_format` all three branches (`npz`, `nifti`, `npz_flat`), the `"array"`-sentinel special case, **the first-patient-only shortcut** (patient 000 npz + patient 001 nifti → format `npz`, 001 dropped), first-flat-archive-decides-required-keys, and the three raise paths. Zero tests today. |
| `tests/adapters/test_npz_adapter_load_volume.py` (new) | `_load_volume`'s silent fallback chain: explicit key used; **missing explicit key falls back to `"array"`**; **missing explicit key falls back to `files[0]`** (via `key_order`); `None` key paths; empty archive raises. Docstrings say "characterizes pre-fix behaviour; §4 turns this into a KeyError". Zero tests today. |
| `tests/adapters/test_npz_adapter_percentiles.py` (new) | **The bug.** `key_order=("input_1","input_0",…)` puts `rho_map` (HU) first; assert `stats["recon_act_conc"] > 100` — i.e. read from the wrong volume. Sibling test with `input_0` first asserts `<= 40`, showing the masking condition. Plus `_apply_shared_target_scale` propagation, body-mask restriction, and `_percentile_keys()`'s mixed-namespace output `("recon_act_conc","target")`. |
| `tests/adapters/test_npz_adapter_stats_artifact.py` (new) | Artifact round-trip (`version: 3` payload shape), reuse-without-recompute, the full `_artifact_matches` staleness matrix, the asymmetric `None`-fingerprint policy (`:640-645`), `_dataset_fingerprint` is `name:size` only, and **`test_changed_target_key_does_not_invalidate_the_artifact`** — the second bug. All zero tests today. |
| `tests/adapters/test_npz_adapter_source_keys.py` (new) | `_source_key_map`'s key set is exactly `{target, seg, body_mask}` (+`lesion_map`), and `"input"` / every `model_input_key` is **absent**. Changes in §4; docstring says so. Plus `_required_file_keys` dedup and untranslated `passthrough_keys`. |
| `tests/adapters/test_nifti_adapter.py` (extend) | Incomplete patient dir dropped **with nothing logged** (`caplog`); flat archive missing a key on a later patient not detected by `_build_data_list`; that missing key raising lazily from `LoadNpzKeysd` on the *third* sample. |
| `tests/core/test_volume_role_registry.py` (new) | Alias-drift guard. Every entry in all six alias tables is covered by `DEFAULT_ROLE_ALIASES`, **and each site's tuple ordering is snapshotted**. Deliberately does not unify orderings — `_evalpreds` prefers `("target","true_act_conc")` while `_dosimetry` prefers `("true_act_conc","smi_map","true")`; collapsing them is a behavior change belonging to the dosimetry phase. Requires extracting the inline tuples in `_dosimetry.py` / `_evalpreds.py` into module constants (pure extract-constant, no behavior change). |
| `tests/config/test_data_config_volume_keys.py` (new) | `DataConfig` role-key defaults (zero tests today); `test_old_form_config_json_still_validates` parameterized over the three machine key sets **and the two root `configs/exp1_*.yaml` `data` blocks read from disk** — the "no stranded models" proof; `_derive_split_paths`; `CroppingConfig` keys are canonical not disk. |
| `tests/scripts/test_check_dataset.py` (new) | One test per rule in the root script — missing keys, shape mismatch, ndim short-circuit, NaN, Inf, all-zero (with the segmentation exemption), kidney labels `{2,3}`, empty body mask, SMI range gaps, both layouts, severity classification, **`test_main_exits_zero_even_with_errors`** (the behavior the promotion inverts), and `test_required_keys_do_not_match_the_shipped_data_configs` (pins that the script is stale). Renamed to `tests/core/test_dataset_checks.py` in §5, assertions carried over 1:1 — that is the promotion discipline. |
| `tests/application/test_trainer_run_ordering.py` (new) | `attach_mock` on a shared parent to pin that `_guard_against_overwrite` precedes `tracking_port.start_run`. In §5 the precheck becomes call index 0. |

### `tests/application/test_train_e2e.py` (new) — the real training run

```python
@pytest.mark.slow
def test_tiny_cpu_training_run_writes_checkpoint_stats_and_metrics(...)
```

Drives the **real Typer CLI** (`CliRunner().invoke(app, ["train", *overrides])`), not `Trainer` directly — so it exercises `compose_config` → `hydra.compose` → `hydra_zen.instantiate` → `ExperimentConfig` → `TrainingService` → `NiftiAdapter` → real MONAI transforms → real UNet → `Evaluator`. No `MagicMock` anywhere.

Dataset built with `PRODUCTION_DISK_KEYS` (3 train / 2 val / 2 test, shape `(16,16,16)`) so the test proves the **shipped default config** trains on a conforming dataset. Overrides: split paths + `output_dir`, `runtime.device=cpu`, `runtime.distributed=off`, `training.num_epochs=2 batch_size=1 num_workers=0 patch_size=8 use_amp=false compile_model=false cache_rate=0.0`, `cropping.patch_size=[8,8,8]`, `model.unet.num_filters=4 num_blocks=2` (`model.unet.*`, not `model.*` — the top-level shorthand is ignored), `evaluation.compute_ssim=false`.

`monkeypatch.setenv("SPECTRO_WORKSTATION", str(tmp_path))` so the real SQLite catalog is exercised too; fall back to unset-and-degrade (`training_service.py:117-125`) if it needs more setup. `monkeypatch.chdir(tmp_path)`, `HYDRA_FULL_ERROR=1`.

Asserts: `exit_code == 0`; `checkpoints/{best_model,final_model}.pt`, `checkpoints/config.json`, `checkpoints/dataset_names.json` exist; `normalization_stats.yaml` has `version >= 3` and `set(stats["stats"]) >= {"recon_act_conc","target"}`; `metrics.json` exists (**verify the exact path against `Evaluator._write_metrics_json:1017` before pinning**).

Second slow test `test_second_run_into_the_same_output_dir_is_refused` — pins `_guard_against_overwrite` end-to-end; in §5 it becomes the ordering proof that the data check fires first.

### 1.1 Existing tests updated, not deleted

| File | Change |
|---|---|
| `tests/core/data/test_transforms.py:81-92 TestKeyConstants` | Keep all four assertions **verbatim** (constants stay plain `str` with identical values). Add `test_key_constants_equal_the_volume_role_values`. |
| `tests/adapters/test_nifti_adapter.py:98` | Keep as-is. Add sibling passing the *total* `source_key_map` from §4 and asserting the same result — the partial map must keep working (`.get(key, key)` unchanged). |
| `tests/adapters/test_nifti_adapter.py` `test_skips_incomplete_directories` | Keep count assertion; add `caplog` WARNING assertion (red in §1, green after §4). |
| `tests/application/test_trainer.py` | **One** module-level `@pytest.fixture(autouse=True)` patching `run_dataset_precheck` to a no-op. Do not edit the 13 `MagicMock` configs — a Mock's `config.data.check.mode` would blow up the checker. Real wiring is covered by `test_trainer_run_ordering.py`. |
| `tests/application/test_inference.py`, `test_salience.py` | Bodies swapped to conftest calls; assertions untouched. |
| `tests/cli/test_hydra_compose.py` | Add `test_data_auto_yields_a_volume_schema`, `test_every_experiment_preset_composes` (glob), `test_partial_volumes_override_keeps_the_other_roles`. |
| `tests/config/test_manual.py` | Assert `"data.volumes"` and `"data.check"` appear in `render_manual` output. |

---

## 2. `VolumeRole` — `src/spectro_nn/core/volume_roles.py` (new)

Stdlib-only. `VolumeRole(StrEnum)` with INPUT/TARGET/SEG/BODY_MASK/LESION_MAP; `AUXILIARY_ROLES`; `CATEGORICAL_ROLES`; `DEFAULT_ROLE_ALIASES` (descriptive registry of every disk key ever used per role); `derived_key(role_or_key, suffix)` replacing the scattered f-strings.

**Layer:** `core/`. It is domain vocabulary — the names the pipeline uses to talk about volumes — and `core` is the innermost layer everything may depend on. `core/memory_model.py` is the precedent for a torch-free domain module there. Putting it in `config/` would force `core/data/transforms.py` to import `config`, inverting the dependency rule.

**Blocker:** `core/__init__.py` eagerly imports `core.data` → `transforms` → torch/monai, so importing *any* `spectro_nn.core.X` costs 2.9 s and drags torch (measured). Placing `VolumeRole` in `core` and importing it from `config/experiment.py` would pull torch into the config layer — regressing `spectro manual`, `spectro validate`, `spectro db`, and the whole frontend.

**Fix:** make `core/__init__.py` lazy via PEP 562 `__getattr__` over a `_LAZY: dict[str, str]` name→module map, with the existing names under `TYPE_CHECKING` for IDEs. Risk near-zero — grep shows nobody does `from spectro_nn.core import X` outside `core/__init__.py` itself, so those re-exports are pure cost today. Side benefit: `spectro --help`, `manual`, `validate`, `db` and the frontend all get materially faster, and `core/memory_model.py`'s "Torch-free" docstring becomes true. Pinned by `tests/test_import_weight.py`.

*Fallback if the lazy `__init__` feels like scope creep:* keep `VolumeRole` in `core/volume_roles.py`, give `config/experiment.py` a module-level `CANONICAL_ROLE_NAMES: frozenset[str]`, and assert equality in `tests/core/test_volume_role_registry.py`. Costs one duplicated frozenset.

`core/data/transforms.py:34-41` becomes derived from the enum but the constants **stay plain `str`** (`INPUT_KEY: str = VolumeRole.INPUT.value`), so every `== "input"` comparison, dict key, MONAI `keys=` argument, `yaml.safe_dump` and `json.dump` is byte-identical. `TestKeyConstants` passes unchanged.

---

## 3. `DatasetSchema` + config folding — `src/spectro_nn/config/experiment.py`

**Field name is `data.volumes`, not `data.schema`.** Verified: pydantic v2 emits `Field name "schema" ... shadows an attribute in parent "BaseModel"` at class-definition time, which would fire on every import including `-W error` runs.

**Layer:** `config/`. `DatasetSchema` is a validated runtime setting — the config layer's stated job. `VolumeRole` is vocabulary and stays in `core`. That split is the only placement satisfying both directions of the dependency rule.

```python
class DatasetSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    input: list[str] = ["input"]          # channel order; must match model.in_channels
    target: str = "target"
    seg: str = "segmentation"
    body_mask: str = "segmentation_body"
    lesion_map: str | None = None
    passthrough: list[str] = []

    def role_map(self) -> dict[str, str]: ...
    def source_key_map(self) -> dict[str, str]:   # TOTAL, incl. identity for inputs
    def all_disk_keys(self) -> tuple[str, ...]: ...
    def fingerprint(self) -> str: ...             # memoizes the precheck across HPO trials
```

Named fields, not `dict[VolumeRole, str]` — gives `extra="forbid"` typo protection, dotted Hydra overrides (`data.volumes.target=smi_map`), automatic `spectro manual` rendering, and a clean JSON round-trip into `config.json`.

### Folding (back-compat)

`DataConfig` gains `volumes: DatasetSchema | None = None`. **The six legacy fields stay, keep their types and defaults, and are always populated** — that makes all ~25 `config.data.*_key` consumers (`training_service.py:262-270`, `inference.py:388/412/415/428/430/474`, `salience.py:82/88/300/306`, `evaluator.py:1112/1123/1388/1500/1725`, `trainer.py:1823-1826/1947`, `frontend/scripts/run_inference.py:51/59`) a zero-diff.

A `@model_validator(mode="after") _resolve_volume_schema` runs after `_derive_split_paths` (declaration order; in-validator assignment is already this file's idiom and does not recurse without `validate_assignment`):

- `volumes` unset → build it from the flat fields, emit the deprecation notice if any flat field was explicitly set.
- `volumes` set → mirror it **down** onto the flat fields so legacy readers stay correct.
- Both set → error **only on genuine disagreement**, comparing the derived `DatasetSchema` against `self.volumes` (so the message can show the two conflicting values).

**The subtlest point in the phase:** `_save_config_json` will write *both* forms, and `--resume` reloads that file — so `model_fields_set` contains both on every resume. A naive "both set → error" fires every time. Write `test_resume_config_with_both_forms_round_trips` **before** writing the validator.

Deprecation surfaces on both channels, deduplicated per distinct field set (an Optuna search validates one config per trial): a `DeprecationWarning` (assertable via `pytest.warns`, catchable with `-W error`) *and* a `logger.warning` (what humans see in SLURM logs and `run.log`).

Also add a `CroppingConfig` field validator restricting `label_key`/`aimed_label_key` to canonical role names — today `cropping.label_key=segmentation_body` composes fine and then silently samples crops from a key absent from the batch. Use a module-level `CANONICAL_ROLE_NAMES: frozenset[str]`, keeping the field type `str` (OmegaConf 2.3 does not support `Literal` in a typed structured node, and `cropping` is typed because it has a default).

---

## 4. Close the two bugs — `adapters/npz_nifti_adapter.py`

**`_source_key_map` becomes total** (`:521-529`) — add `{key: key for key in self._model_input_keys}` and the passthrough keys, ordered so explicit role entries win. Behavior-neutral for `_build_data_list` and `LoadNpzKeysd` (both use `.get(key, key)`); it is what stops `_load_volume` falling back to an arbitrary member. Add `test_role_entries_win_when_an_input_key_shadows_a_role_name`.

**`_load_volume` raises on an explicitly-requested missing key** (`:229-256`). The `npz_key=None` chain is preserved for the per-key directory layout (`patient/target.npz` holding one arbitrarily-named array); only the *ambiguous* case — multiple members, no `"array"` sentinel, no explicit key — becomes a `ValueError`. Error text names the available keys and points at `spectro check-data`.

**`_build_data_list` drops loudly.** Extract `_discover_patients(root, filenames_dict, format_name) -> (complete_entries, dropped_names)` out of `:186-215`; `_build_data_list` logs one WARNING per dropped patient and discards the list, so **its signature and return type are unchanged** and no caller or existing test breaks. Keeps dropping — the hard failure belongs in the checker, which gives a far better report.

**`_detect_format` unchanged.** The first-patient shortcut is a performance choice; O(n) verification belongs in the checker's `keys` mode. Add the docstring note.

**`normalization_stats.yaml` → `version: 4`**, adding `volume_schema` (provenance) and `normalized_source_keys` (the resolved role→disk map). `_artifact_matches` gets **one** new comparison — `normalized_source_keys`, compared only when present, mirroring the file's existing `dataset_fingerprint` `None` policy at `:640-645`. That closes the stale-target-scale hole while keeping every v3 artifact on disk valid. `volume_schema` is deliberately **not** in the match predicate: including it would invalidate every existing artifact and force a full dataset re-read on the first run in every `output_dir`, and for inference-only run dirs (splits absent) the mismatch would be unactionable noise.

Three §1 characterization tests **invert here, each in its own commit naming the bug**: the two `_load_volume` fallback tests → `pytest.raises(KeyError)`; `test_percentile_for_input_key_reads_first_archive_member_not_the_input` → asserts the correct volume; `test_changed_target_key_does_not_invalidate_the_artifact` → asserts it *does* invalidate.

---

## 5. The data checker

Four modules, split per the architecture doc's placement checklist.

### `src/spectro_nn/core/dataset_checks.py` (new) — pure rules

Torch-free, numpy-only, no I/O. This is where `check_dataset.py` moves. `Severity(StrEnum)`, frozen `DatasetIssue(severity, code, split, patient, message)`, frozen `ContentPolicy(expected_ndim, kidney_labels, require_kidney_labels, require_non_empty_body_mask, allow_all_zero_roles, smi_kidney_range, smi_lesion_range)`, and one function per rule returning `list[DatasetIssue]`.

One-to-one mapping from the old script:

| `check_dataset.py` | New |
|---|---|
| `:147-149` missing `REQUIRED_KEYS` | `check_required_keys(available, schema.all_disk_keys(), …)` |
| `_check_shapes:37-51` | `check_shapes_agree` — driven by header-only shapes, not decompressed arrays |
| `_check_one_array:54-66` | `check_array` — all-zero exemption becomes `policy.allow_all_zero_roles` (default: the schema's categorical roles) instead of the hardcoded `("segmentation","segmentation_body")` |
| `_check_segmentation:84-98` `KIDNEY_LABELS={2,3}` | `check_segmentation_labels` reading `config.cropping.kidney_labels` — no second copy of `[2,3]` |
| `_check_body_mask:101-110` | `check_body_mask_non_empty` |
| `_check_smi:113-136` `SMI_*_LO/HI` | `check_value_range_coverage`, **default `None` = skip**. Those hardcoded ranges are dataset-specific and already stale; opt-in config removes a class of false alarm |
| `_severity` / `_ERROR_MARKERS` substring sniffing | `Severity` on the dataclass |
| `check_split:160-180` layout discovery | moves to the adapter (it is I/O) |
| `main()` never raising | inverted — the application layer raises |

### `src/spectro_nn/ports/dataset_check_port.py` (new)

`DatasetCheckPort(Protocol)` with `inspect_split(split, root, schema, *, mode, max_patients, policy) -> list[DatasetIssue]`.

### `src/spectro_nn/adapters/dataset_inspector.py` (new)

`NpzDatasetInspector` — I/O and layout. Reuses `_detect_format` / the extracted `_discover_patients` from `npz_nifti_adapter` **on purpose**, so the checker sees exactly the patient set training will see, including the ones the adapter would silently drop.

Tiering, pre-decomposed into `_check_layout` / `_check_patient_keys` / `_check_patient_shapes` / `_check_patient_content` (complexipy max is 15 and a single five-phase method would blow past it):

1. layout + dropped patients → ERROR `incomplete_patient`; empty split → ERROR `empty_split`
2. **all patients**: `_list_npz_members(path)` — zip central directory only, no decompression → `check_required_keys`. `mode="keys"` stops here.
3. **all patients**: `_npz_member_shape(path, member)` — `.npy` header only, ~128 bytes → `check_shapes_agree`. Verified viable with numpy 2.3.5 via public `np.lib.format.read_magic` + `read_array_header_1_0`/`read_array_header_2_0` (the private `_read_array_header` does **not** exist in numpy 2.x); unknown format version falls back to a full load of that one member.
4. content: sampled subset (`mode="schema"`, default) or all (`mode="full"`), via `_sample_patients` — evenly spaced over sorted names so the sample spans the cohort rather than always hitting the first N.

### `src/spectro_nn/application/data_precheck.py` (new) — the use case

Frozen `DatasetCheckReport(mode, schema_fingerprint, splits_checked, patients_seen, patients_content_checked, issues)` with `.errors`, `.warnings`, `.render(max_per_code=5)`, `.to_dict()`. `DatasetCheckError(RuntimeError)` carrying the report.

`run_dataset_precheck(config, port, *, splits=None, force=False) -> DatasetCheckReport | None` — returns `None` when off or unwired, raises on any ERROR (and on WARNINGs under `fail_on_warning`). **Memoized** on (split paths, schema fingerprint, mode, max_patients): an Optuna search reuses one `Trainer` across hundreds of trials on the same dataset. `reset_precheck_cache()` for tests.

`render()` leads with a resolved **role → disk-key table**, so the first thing a user sees is what the run *thinks* it is loading, then per-split issues grouped by code with `… and N more` truncation, then a one-line bypass hint (`data.check.mode=keys / off`).

### Wiring

`Trainer.__init__` gains `dataset_check_port: DatasetCheckPort | None = None`; `TrainingService.__init__` constructs `NpzDatasetInspector()` alongside the existing `NiftiAdapter`/`Evaluator`/`Trainer` (`adapters/training_service.py:307-318`).

The call is the **first statement** in `Trainer.run` (`application/trainer.py:1941`), before the `in_channels` check — so it precedes `install_shutdown_handlers` (`:1958`), `_guard_against_overwrite` (`:1980`), `start_run` (`:1999`) and `_save_config_json` (`:2024`). A broken dataset then never leaves a half-created tracking run or clobbers a prior run's artifacts.

Then, in the existing rank-0 artifact block (`:2022-2029`), write `checkpoints/data_check.json` and `log_artifact(..., artifact_path="config")`.

Two explicit decisions:
- **`port=None` → skip with a `logger.warning`.** This is what keeps the 13 `MagicMock` configs in `test_trainer.py` working untouched, and it is the honest hexagonal answer — the application layer must not construct adapters. Ordering is covered by `test_trainer_run_ordering.py`.
- **Run on every rank, log/write from rank 0 only.** The check is read-only and in `keys`/`schema` mode is a zip-directory listing per file — cheap enough that per-rank duplication beats the divergence risk of a rank-0-only check followed by a hang at the first collective.

**Note on "before the output dir is written":** not achievable inside `Trainer.run`. `cli/app.py:143-147` calls `add_file_logging(output_dir / "run.log")`, and `logging_setup.add_file_logging:89` does `mkdir(parents=True, exist_ok=True)` — so `spectro train` creates the directory at compose time. The requirement that matters — before any *run artifact* and before the tracking run exists — is met. Moving `add_file_logging` after the check is a one-line follow-up; leave the seam.

### Config

`DataCheckMode(StrEnum)`: `off | keys | schema | full`. `DataCheckConfig(mode=SCHEMA, max_patients=8, splits=["train","val"], require_kidney_labels, require_non_empty_body_mask, allow_all_zero_roles, target_value_range=None, fail_on_warning=False)`, attached as `DataConfig.check` → `data.check.mode=off`, `data.check.max_patients=32`. `kidney_labels` is **not** duplicated here — the checker reads `config.cropping.kidney_labels`.

### `tests/scripts/test_check_dataset.py` → `tests/core/test_dataset_checks.py`

Rules re-driven through the role-based API with a schema whose roles map to the exact legacy key names, so **every assertion carries over 1:1**. `test_main_exits_zero_even_with_errors` and `test_required_keys_do_not_match_the_shipped_data_configs` are deleted (the promotion inverts one and fixes the other).

---

## 6. `spectro check-data`

New `src/spectro_nn/cli/_checkdata.py` (mirrors `_dosimetry.py` / `_evalpreds.py`) plus a thin command in `cli/app.py`:

```
spectro check-data exp1_l1                      # the composed config's splits
spectro check-data --path /data/ds --mode full  # any directory
```

Options: `--path`, `--mode`, `--max-patients`, `--split` (repeatable), `--strict`, `--json`. Uses `compose_config(overrides, attach_file_log=False)` — must **not** create `output_dir/run.log`, same as `validate`. Exit codes **0** clean / **1** issues (warnings too under `--strict`) / **2** compose failure, matching the existing convention. `--path` on a root containing `train/`/`val/`/`test/` checks all three; a bare split dir checks that one.

Delete root `check_dataset.py` in the same commit — grep confirms nothing in `.py`/`.md`/`.sh`/`.toml`/`.yaml` references it. Add `docs/cli/check-data.md` and its row in `docs/cli/index.md` (the repo has one doc per command); run the `cli-guidelines` and `docs-guidelines` skills for house style.

---

## 7. Config migration

**`configs/hydra/data/{cluster,nuk,mac}.yaml`** — six flat keys → a `volumes:` block, values byte-identical. Keep the load-bearing prose comments (the lesion-map label semantics).

**`configs/hydra/data/auto.yaml`** — **per-leaf interpolation, not whole-block.** Verified: a resolver returning a nested dict *does* resolve through `OmegaConf.to_container(resolve=True)`, and Hydra never type-checks under `data:` (it renders as `MISSING` because `ExperimentConfig.data` has no default), so arbitrary nesting is free. But `volumes: ${auto_data:volumes}` is a single node — when a preset merges `data: {volumes: {target: smi_map}}` onto it, OmegaConf **replaces** the node and the other five roles vanish. Use one interpolation per leaf (`${auto_data:volumes.target}`, …), which needs dotted lookup in `_resolve_key` (`config/data_locations.py:82-90`): walk `key.split(".")` through the detected dict, still rejecting `_INTERNAL_KEYS`. Return annotation widens to `object`; flat single-segment keys keep resolving unchanged. Tests in `tests/config/test_data_locations.py`.

**`configs/hydra/experiment/*.yaml`** — 14 files override volume keys (`eval_exp1`, `hyper_l1_best_unet_smi_map`, three `hyper_l1_v4_best_unet_smi_map*`, nine `hyper_l1_v4_t96_*`). `data.target_key` → `data.volumes.target`, `data.passthrough_keys` → `data.volumes.passthrough`. Several carry comments explaining *why* `target_key` is `smi_map` and why `smi_map` is also a passthrough — those are load-bearing and move with the keys. **Pin the merge behavior first** with `test_partial_volumes_override_keeps_the_other_roles`.

**`configs/hydra/cropping/*.yaml`** — values unchanged (already canonical role names); add a comment now that the validator enforces it.

**Root `configs/exp1_l1_retrain_local.yaml`, `configs/exp1_mamba_best_search_nmae_search.yaml`** — leave in old form. Generated artifacts; the deprecation path handles them. Add both to `test_old_form_config_json_still_validates` as real on-disk fixtures — the closest thing available to a real persisted config, since no `checkpoints/config.json` exists on this machine.

**`scripts/write_retrain_config.py`** — **no change.** It injects only Optuna params via `PARAM_TO_CONFIG_KEY`/`_MODEL_PARAM_FIELDS`, none of which are volume keys, and none of the seven `*retrain*.yaml` templates currently sets one.

---

## 8. Out of scope — and the seam each gets

| Deferred | Seam left |
|---|---|
| **RunBundle manifest** | `checkpoints/data_check.json` next to `config.json` and `dataset_names.json`, all under `artifact_path="config"`; `normalization_stats.yaml` v4 carries `volume_schema`. A future manifest absorbs three well-formed files instead of reverse-engineering them. |
| **Dosimetry re-layering** (`cli/_dosimetry.py` 1419 lines, `_evalpreds.py:348-368`) | `DEFAULT_ROLE_ALIASES` + `tests/core/test_volume_role_registry.py` asserting coverage and snapshotting each site's ordering. The only change now is extracting inline alias tuples into module constants so the drift test can import them. |
| **Frontend regroup** | None needed — the flat `config.data.*_key` fields stay populated, so `frontend/scripts/run_inference.py:51/59` is untouched. (`components/run_selector.py:19` is *not* a volume-key table — it classifies run names.) |
| **Trainer/evaluator split** | The precheck is its own `application/data_precheck.py` + port injected into `Trainer`, not a `Trainer` method — it moves with whichever half. |
| **Script consolidation** (`scripts/check_calibration_gap.py:40-61`, root `read_data.py`, `fix_config.py`, `view-predictions.py`) | Same alias-coverage test, importing `scripts.check_calibration_gap._RECON_KEYS`/`_TRUTH_KEYS`/`_BODY_KEYS` (`tests/scripts/__init__.py` exists, `pythonpath=["src","."]`). |
| **Renaming `cropping.label_key` → `label_role`** | The canonical-role-name validator converts the confusion into a compose-time error at zero migration cost. |
| **Moving `add_file_logging` after the precheck** | Precheck is already first in `Trainer.run`; making it precede directory creation is a one-line move in `cli/app.py:143`. |

---

## 9. Verification

Each step is red-then-green, and §1 tests must survive every later step **with no assertion edits** except the three §4 inversions and the §1.1 updates. Any other edit to a §1 assertion means the refactor changed behavior it was not supposed to.

| # | Step | Expected |
|---|---|---|
| 0 | Branch; `tests/conftest.py` + all §1 characterization tests | `uv run pytest` green against **unchanged** `src/`. Every assertion documents *current* behavior, including the two bugs. |
| 0b | `uv run pytest -m slow` | Green on today's code. If it fails here, fix the test, not `src/`. |
| 1 | `core/volume_roles.py`, lazy `core/__init__.py`, `DatasetSchema`, `DataCheckConfig`, `DataConfig` folding, `CroppingConfig` validator, extract alias constants | New config tests green; all §1 tests still green; `test_import_weight.py` green |
| 2 | Total `_source_key_map`, loud `_load_volume`, `_discover_patients` + warning, artifact v4 | Three §1 tests invert by design, one commit each naming the bug. Everything else green. |
| 3 | `core/dataset_checks.py`, port, `adapters/dataset_inspector.py`, `application/data_precheck.py`, Trainer + TrainingService wiring, `test_trainer.py` autouse fixture | Check tests move with assertions carried 1:1; `test_trainer_run_ordering.py` gains the precheck as call 0 |
| 4 | `cli/_checkdata.py`, command, docs, delete `check_dataset.py` | `spectro check-data --help` works |
| 5 | Config YAML migration + dotted `auto_data` resolver | `test_hydra_compose.py` green including the merge test |

```bash
uv run ruff check .          # ANN is on — every conftest fixture needs annotations
uv run ruff format --check .
uv run complexipy .          # max 15 — check the baseline for _detect_format / _build_data_list before editing
uv run pyright               # src/ only, basic
uv run pytest -q             # ~685 existing + ~90 new
uv run pytest -q -m slow     # the real 2-epoch CPU training run
uv run skylos .              # catches anything the promotion left behind
```

Manual smoke:

```bash
uv run spectro validate
uv run spectro validate +experiment=hyper_l1_v4_best_unet_smi_map     # prints data.volumes
uv run spectro train --dry-run hyper_l1_v4_best_unet_smi_map          # resolved YAML has both forms
uv run spectro manual | grep -A6 'data.volumes'
uv run spectro check-data --path <synthetic dir> --mode full          # 0
uv run spectro check-data --path <deliberately broken dir>            # 1, readable report
uv run spectro --help                                                 # faster after lazy core/__init__
```

**A real `spectro train` is not possible on this machine** — `~/data/spectro-nn/training_data` does not exist (only `outputs/` and `spectro_pipeline.db`), and no run dir under `outputs/` holds `normalization_stats.yaml` or `checkpoints/config.json`. The `@pytest.mark.slow` e2e test is the substitute. Run the real smoke on `nuk`/`cluster` before merging if reachable.

Proving no regression, beyond the §1 suite:

1. **Config parity** — `test_old_form_config_json_still_validates` over the three machine key sets and the two root `configs/exp1_*.yaml` data blocks: the "no trained model is stranded" proof.
2. **Compose parity** — snapshot `{preset: config.data.model_dump(exclude={"volumes","check"})}` for all 14 presets on the base commit into `tests/cli/data/expected_data_blocks.json`, assert against it after migration. Exclude the machine-dependent path fields (`training_data_root`, `output_dir`, the three split paths) since `data=auto` resolves per host.
3. **Import weight** — proves `config` stayed torch-free after gaining a `core` import.
4. **Alias coverage** — proves no site invented an alias the registry does not know, and no ordering silently changed.

---

## Critical files

- `src/spectro_nn/adapters/npz_nifti_adapter.py` — both bugs, `_source_key_map`, `_load_volume`, `_discover_patients`, stats artifact
- `src/spectro_nn/config/experiment.py` — `DatasetSchema`, `DataCheckConfig`, `DataConfig` folding, `CroppingConfig` validator
- `src/spectro_nn/core/volume_roles.py` (new) + `src/spectro_nn/core/__init__.py` (lazy)
- `src/spectro_nn/core/dataset_checks.py` (new) ← `check_dataset.py`
- `src/spectro_nn/adapters/dataset_inspector.py`, `ports/dataset_check_port.py`, `application/data_precheck.py` (new)
- `src/spectro_nn/application/trainer.py:1941` — precheck insertion point
- `src/spectro_nn/core/data/transforms.py:34-41` — constants derived from the enum
- `tests/conftest.py` (new — first in the repo)
