"""Compose-time validation of the Hydra config groups.

Every group combination shipped in configs/hydra must compose against the
hydra-zen-generated schema and instantiate into a valid Pydantic
ExperimentConfig — this is the fail-before-compute guarantee the Hydra
entrypoints rely on.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from hydra_zen import instantiate

from spectro_nn.config import data_locations
from spectro_nn.config.data_locations import register_data_location_resolver
from spectro_nn.config.experiment import ExperimentConfig, ModelName
from spectro_nn.config.hydra_schema import register_schemas

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "hydra"

register_schemas()
# data=auto interpolates ${auto_data:...}; register the resolver like the
# CLI entrypoints do at import.
register_data_location_resolver()


@pytest.fixture(autouse=True)
def _site_data_defaults(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Resolve ``data=auto`` to a site config, whatever machine runs the suite.

    The session fixture's ``SPECTRO_HOME`` would otherwise pick ``local``, whose
    default ``training_data`` is the synthetic corpus, and every preset that
    inherits the sites' shared default dataset would leave the snapshot.
    """
    monkeypatch.setattr(data_locations, "_detect_machine", lambda: "cluster")
    data_locations.detect_locations.cache_clear()
    yield
    data_locations.detect_locations.cache_clear()


def _compose_and_validate(overrides: list[str]) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="base", overrides=overrides)
    config = instantiate(cfg)
    assert isinstance(config, ExperimentConfig)
    return config


def test_default_composition_is_schema_valid() -> None:
    config = _compose_and_validate([])
    assert config.model.name == ModelName.UNET
    assert config.optimization.enabled is False


@pytest.mark.parametrize(
    "model", ["unet", "swinunetr", "swinir", "swinfir", "restormer", "mamba"]
)
def test_every_model_group_is_schema_valid(model: str) -> None:
    config = _compose_and_validate([f"model={model}"])
    assert config.model.name == ModelName(model)


@pytest.mark.parametrize("training", ["standard"])
def test_every_training_group_is_schema_valid(training: str) -> None:
    config = _compose_and_validate([f"training={training}"])
    assert config.training.num_epochs >= 1


@pytest.mark.parametrize(
    "losses", ["baseline", "l1", "dice", "boundary_rmse", "pvc_heavy", "denoise_only"]
)
def test_every_losses_group_is_schema_valid(losses: str) -> None:
    _compose_and_validate([f"losses={losses}"])


@pytest.mark.parametrize("cropping", ["smart", "aimed"])
def test_every_cropping_group_is_schema_valid(cropping: str) -> None:
    config = _compose_and_validate([f"cropping={cropping}"])
    assert config.cropping.strategy == cropping


@pytest.mark.parametrize("data", ["cluster", "nuk", "mac", "local"])
def test_every_data_group_is_schema_valid(data: str) -> None:
    _compose_and_validate([f"data={data}"])


@pytest.mark.parametrize(
    ("optimization", "model"),
    [
        ("disabled", "unet"),
        ("archived/search_l1_v6", "unet"),
        ("archived/search_swinunetr", "swinunetr"),
        ("archived/search_swinir", "swinir"),
        ("archived/search_restormer", "restormer"),
        ("archived/search_mamba", "mamba"),
    ],
)
def test_every_optimization_group_is_schema_valid(
    optimization: str, model: str
) -> None:
    config = _compose_and_validate([f"optimization={optimization}", f"model={model}"])
    assert config.optimization.enabled is (optimization != "disabled")


def _experiment_names() -> list[str]:
    # Group-relative names, so archived/ presets are composed too.
    exp_dir = CONFIG_DIR / "experiment"
    return sorted(
        p.relative_to(exp_dir).with_suffix("").as_posix()
        for p in exp_dir.rglob("*.yaml")
    )


@pytest.mark.parametrize("experiment", _experiment_names())
def test_every_experiment_preset_is_schema_valid(experiment: str) -> None:
    _compose_and_validate([f"+experiment={experiment}"])


def test_experiment_preset_accepts_group_override() -> None:
    # The whole point of the preset: tweak a group on top of it.
    config = _compose_and_validate(
        ["+experiment=archived/exp1_unet_l1_leg", "losses=dice", "model=swinunetr"]
    )
    assert config.model.name == ModelName.SWINUNETR
    assert config.losses.dice_weight == 1.0


def test_cli_override_reaches_validated_config() -> None:
    config = _compose_and_validate(
        ["model=swinunetr", "training.num_epochs=120", "training.batch_size=2"]
    )
    assert config.training.num_epochs == 120
    assert config.training.batch_size == 2


def test_typo_in_override_fails_at_compose_time() -> None:
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    with pytest.raises((HydraException, OmegaConfBaseException)):
        _compose_and_validate(["training.num_epochz=120"])


def test_wrong_type_fails_before_compute() -> None:
    """A type error in an override is rejected at instantiation (pre-compute)."""
    with pytest.raises(InstantiationException):
        _compose_and_validate(["training.num_epochs=notanumber"])


def test_constraint_violation_fails_before_compute() -> None:
    """Pydantic field constraints (ge=1) run at instantiation time."""
    with pytest.raises(InstantiationException):
        _compose_and_validate(["training.num_epochs=0"])


def test_data_auto_yields_a_volume_schema() -> None:
    """Whatever form the data group is written in, ``data.volumes`` resolves."""
    config = _compose_and_validate([])
    schema = config.data.volumes
    assert schema is not None
    assert schema.input == config.data.model_input_keys
    assert schema.target == config.data.target_key
    assert schema.lesion_map == config.data.lesion_map_key
    assert config.data.check.mode == "schema"


def test_search_swinfir_starts_from_the_paper_network() -> None:
    """Grigas & Maskeliunas (2026) Table 5, with the new axes searched on top."""
    config = _compose_and_validate(["+experiment=search_swinfir"])

    net = config.model.swinfir
    assert config.model.name == ModelName.SWINFIR
    assert (
        net.num_filters,
        net.num_layers,
        net.num_blocks,
        net.num_heads,
        net.window_size,
    ) == (64, 3, 4, 4, 4)
    assert net.global_residual
    search = config.optimization.search_space
    assert search.optimizer_type_choices == ["adamw"]
    assert search.weight_decay is not None
    assert search.pvc_metabolic_fidelity_weight is not None
    assert search.pvc_focal_frequency_weight is not None
    assert search.model_num_layers is not None
    # The window stays at 4: the FFT branch carries the global context.
    assert search.model_window_size is None
    assert config.training.patch_size % net.window_size == 0


def test_search_swinfir_head_counts_divide_every_filter_count() -> None:
    """SwinIR3D rejects an embed_dim its head count does not divide."""
    search = _compose_and_validate(
        ["+experiment=search_swinfir"]
    ).optimization.search_space
    assert search.model_num_filters is not None
    assert search.model_num_heads is not None
    filters = range(
        search.model_num_filters.min,
        search.model_num_filters.max + 1,
        search.model_num_filters.step or 1,
    )
    heads = range(
        search.model_num_heads.min,
        search.model_num_heads.max + 1,
        search.model_num_heads.step or 1,
    )
    assert all(f % h == 0 for f in filters for h in heads)


def test_every_experiment_preset_composes() -> None:
    for experiment in _experiment_names():
        config = _compose_and_validate([f"+experiment={experiment}"])
        assert config.data.volumes is not None


def test_data_check_mode_override_composes() -> None:
    config = _compose_and_validate(["data.check.mode=off"])
    assert config.data.check.mode == "off"


def test_cropping_key_must_be_a_canonical_role() -> None:
    with pytest.raises(InstantiationException):
        _compose_and_validate(["cropping.label_key=segmentation_body"])


def test_partial_volumes_override_keeps_the_other_roles() -> None:
    """A preset's ``data.volumes.target`` merges leaf-wise onto ``data=auto``.

    ``auto.yaml`` interpolates one leaf at a time on purpose — a whole-block
    ``volumes: ${auto_data:volumes}`` would be replaced by the partial block.
    """
    base = _compose_and_validate([]).data.volumes
    assert base is not None
    config = _compose_and_validate(
        ["+experiment=archived/hyper_l1_v4_best_unet_smi_map"]
    )
    schema = config.data.volumes
    assert schema is not None
    assert schema.target == "smi_map"
    assert schema.passthrough == ["smi_map"]
    assert schema.input == base.input
    assert schema.seg == base.seg
    assert schema.body_mask == base.body_mask
    assert schema.lesion_map == base.lesion_map


def test_dotted_volume_override_on_the_cli() -> None:
    config = _compose_and_validate(["data.volumes.target=true_act_conc"])
    assert config.data.volumes is not None
    assert config.data.volumes.target == "true_act_conc"
    assert config.data.target_key == "true_act_conc"


def test_migrated_presets_do_not_emit_the_legacy_key_deprecation() -> None:
    import warnings

    from spectro_nn.config import experiment as exp

    exp._WARNED_LEGACY_FIELD_SETS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for experiment in _experiment_names():
            _compose_and_validate([f"+experiment={experiment}"])


def test_compose_parity_with_the_pre_migration_snapshot() -> None:
    """Every preset's flat ``data.*`` block equals the pre-migration snapshot.

    ``tests/cli/data/expected_data_blocks.json`` was generated on the base
    commit, before ``configs/hydra/data/*.yaml`` and the presets moved to
    ``data.volumes``. Machine-dependent path fields are excluded.

    Two entries deliberately deviate from the original snapshot:

    * ``exp1_unet_l1_leg_all_timepoints`` gained the ``training_data`` it always
      should have carried. Without it the preset overrode only ``output_dir``
      and trained on the single-timepoint cohort, so the single-vs-all
      comparison it exists to support was two runs on identical data.
    * ``exp1`` is new. README, docs/hydra.md, docs/cli/train.md, base.yaml,
      `spectro manual` and every generated run_job_*.sh already named it as the
      canonical UNet/L1 preset, but the file had never existed. Its block is a
      byte-for-byte copy of ``__default__`` here, which is the point: the
      preset only pins the groups that are already the base defaults plus the
      ``outputs/exp1`` that ``+experiment=eval_exp1`` reads back, so it cannot
      silently mean something other than what the docs promise.
    * ``hyper_l1_v4_t96_best_unet_wd`` is new: the v4-t96 reference with
      weight decay turned on and nothing else changed. Its ``data`` block is
      byte-identical to the parent's, which is the point — the composed
      configs differ in two ``training`` lines and nowhere else.
    * ``synth_grok_probe`` and ``finetune_real`` are new. The first trains on a
      generated corpus (``spectro synth``) rather than on the patient cohort,
      so its ``training_data`` names a directory that does not exist until one
      is generated — that is the preset working as intended, not a broken
      path. The second is the fine-tune half of the same pair and reads the
      ordinary cohort.
    * ``search_wd_v9`` is new — the first study to search ``weight_decay``. Its
      ``data`` block is the same cohort every other ``smi_map`` preset trains
      on, with ``smi_map`` as an eval-only passthrough exactly as in
      ``hyper_l1_v4_t96_best_unet_smi_map_body_masked``, whose configuration it
      pins so the regulariser is the only difference between the two.
    * ``search_swinfir`` is new — the 3D-PET SwinFIR study. Same cohort and
      ``smi_map`` passthrough as ``search_wd_v9``, whose loss balance it pins.
      ``exp1_swinfir_retrain`` is its retrain template and, like every other
      template, carries no ``data`` block of its own.
    * ``search_loss_v8c`` is new — the v8b restart. Its ``data`` block is a
      copy of ``search_loss_v8b``'s; the two differ in the optimization
      preset and two ``training`` lines (AdamW, searched decay) only.
    * ``search_arch_v7c`` is new — stage 1 re-run on the new cohort. Its block is
      ``archived/search_arch_v7``'s with the new ``training_data``. It was
      aborted after an hour and archived; ``search_arch_v7d`` (no patch 64)
      replaces it with the same block.
    * ``exp1_swinfir_v8bloss`` is new — a single SwinFIR training under
      ``search_arch_v7d``'s loss; its ``data`` block is ``search_arch_v7d``'s.
    * ``exp1_swinfir_v8c2loss`` is new — the same SwinFIR recipe under
      ``exp1_v7d2_v8c2_safe``'s loss, 300 epochs; its ``data`` block is
      ``exp1_swinfir_v8bloss``'s.
    * ``exp1_v7d2_v8c2_safe``, ``exp1_v7d2_v8c6_bold``, ``exp1_v7d2_paperloss``
      and ``exp1_v7d2_l1body`` are new — single UNet trainings of
      ``search_arch_v7d`` trial #2's network under four losses (two
      ``search_loss_v8c`` trials, the 3D-PET paper's loss, plain body L1); their
      ``data`` block is ``search_arch_v7d``'s.
    * ``exp1_v7d2_v8c2_safe_{24h,48h,72h,168h}`` are new — the timepoint-specific
      models. They inherit ``exp1_v7d2_v8c2_safe`` and point ``training_data`` at
      the per-timepoint dataset ``scripts/split_dataset_by_timepoint.py`` writes.
    * ``exp1_v7d2_v8c2_safe_nobeta_noblur`` and ``exp1_v7d2_v8c2_safe_beta005_noblur``
      are new — recon-arm variants. They inherit ``exp1_v7d2_v8c2_safe`` and
      point ``training_data`` at the same cohort reconstructed without a PSF
      model (plain OSEM, and penalised OSEM).
    * ``exp1_v7d2_v8c2_safe_d2`` is new — the depth-2 variant. It inherits
      ``exp1_v7d2_v8c2_safe`` and changes ``model.unet.num_blocks`` and the
      output directory only, so its ``data`` block is the parent's.
    * ``exp1_v7d2_v8c2_safe_f64d2`` is new — the 64 × 2 rung of the same ladder;
      it inherits ``exp1_v7d2_v8c2_safe`` and changes the network size and the
      output directory only.
    * ``exp1_v7d2_v8c2_safe_f16d2`` is new — the 16 × 2 rung, same construction.
    * ``exp1_v7d2_v8c2_safe_mf`` is new — safe's loss plus the metabolic-fidelity
      term; it inherits ``exp1_v7d2_v8c2_safe`` and keeps its ``data`` block.
    * ``exp1_v7d2_v8c2_safe_ring`` is new — safe plus the ring-RC loss term and
      the ring in checkpoint selection; it keeps safe's ``data`` block.
    * ``exp1_v7d2_v8c2_safe_ringovershoot`` is new — safe plus the overshoot
      term averaged over the peri-lesion ring; it keeps safe's ``data`` block.
    * ``exp1_v7d2_v8c2_safe_lesionshell`` is new — safe with the boundary RMSE on
      the whole kidney and lesion shell; it keeps safe's ``data`` block.
    * ``exp1_v7d2_l1body_adamw`` is new — safe with the loss replaced by plain
      body L1; it inherits ``exp1_v7d2_v8c2_safe`` and keeps its ``data`` block.
    * ``exp1_v7d2_transport`` is new — ``exp1_v7d2_l1body_adamw`` with the body
      L1 replaced by the multi-scale transport distance; it keeps the ``data``
      block of both.
    * ``exp1_v7d2_v8c2_safe_transport`` is new — safe plus the transport
      distance; it keeps safe's ``data`` block.
    * ``exp1_v7d2_v8c2_safe_ft`` is new — a 40-epoch fine-tune of safe's
      ``best_model`` with safe's loss (the control), and
      ``exp1_v7d2_v8c2_safe_ft_balance01`` / ``_balance05`` / ``_balance25`` add
      the per-lesion count-balance term at weight 0.1 / 0.5 / 2.5; all four
      keep safe's ``data`` block.
    * ``exp1_v7d2_v8c2_safe_balance05`` is new — safe plus the per-lesion
      count-balance term (weight 0.5), trained from scratch; it keeps safe's
      ``data`` block.
    * ``exp1_v7d18_v8c2`` is new — v7d #18's network and crop on safe's recipe;
      it inherits ``exp1_v7d2_v8c2_safe`` and keeps its ``data`` block.
    * ``quickstart`` is new — the first run on a fresh install. It trains on the
      corpus ``spectro synth`` writes, so its ``training_data`` is that
      default name, not the cohort.
    * ``search_loss_v8c``, ``search_wd_v9`` and ``search_swinfir`` moved to the
      ``..._all_timepoints_intermitten`` cohort. Every finished study and older
      preset moved under ``archived/`` and is keyed by that group-relative name.
    """
    import json

    expected = json.loads(
        (Path(__file__).parent / "data" / "expected_data_blocks.json").read_text()
    )
    exclude = {
        "volumes",
        "check",
        "training_data_root",
        "output_dir",
        "train_path",
        "val_path",
        "eval_path",
    }
    actual = {
        name: _compose_and_validate([f"+experiment={name}"]).data.model_dump(
            mode="json", exclude=exclude
        )
        for name in _experiment_names()
    }
    actual["__default__"] = _compose_and_validate([]).data.model_dump(
        mode="json", exclude=exclude
    )
    assert actual == expected
