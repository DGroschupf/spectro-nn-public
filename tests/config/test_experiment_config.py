from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectro_nn.config.experiment import (
    ExperimentConfig,
    FloatSearchSpaceConfig,
    ModelName,
    OptimizationSearchSpaceConfig,
)


def _load(config_path: Path) -> ExperimentConfig:
    """Validate a YAML config file against the strict schema (test helper)."""
    return ExperimentConfig.model_validate(
        yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    )


def test_load_experiment_config_returns_validated_model(tmp_path: Path) -> None:
    # Arrange
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
runtime:
  seed: 7
  device: cpu
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
model:
  name: swinir
  in_channels: 2
  out_channels: 2
input_normalization:
  method: global_percentile
  percentile: 99.0
  clip_to_unit_range: true
training:
  num_epochs: 5
  batch_size: 2
  patch_size: 16
  learning_rate: 0.0005
losses:
  pvc_weight: 0.8
  dice_weight: 0.2
evaluation:
  compute_ssim: true
  compute_dice: false
  compute_vaa: true
  vaa_tolerance: 0.15
tracking:
  run_name: unit-test
optimization:
  enabled: false
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert isinstance(config, ExperimentConfig)
    assert config.runtime.device == "cpu"
    assert config.model.name is ModelName.SWINIR
    assert config.training.num_epochs == 5
    assert config.training.num_workers == 4
    assert config.training.pin_memory is True
    assert config.data.output_dir == Path("outputs/run1")
    assert config.data.model_input_keys == ["input"]
    assert config.input_normalization.method.value == "global_percentile"
    assert config.evaluation.compute_vaa is True
    assert config.evaluation.vaa_tolerance == 0.15
    assert config.tracking.run_name == "unit-test"
    assert config.tracking.allow_overwrite is False


def test_load_experiment_config_accepts_tracking_allow_overwrite_flag(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "allow_overwrite.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
tracking:
  allow_overwrite: true
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert config.tracking.allow_overwrite is True


def test_load_experiment_config_accepts_evaluation_checkpoint_fields(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "eval_checkpoint.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
evaluation:
  checkpoint_dir: outputs/run1/checkpoints
  checkpoint_name: model_best
  save_inference_outputs: true
  cpu_stage_base_prediction_for_shifted_inference: true
  log_image_every_n_epochs: 5
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert config.evaluation.checkpoint_dir == Path("outputs/run1/checkpoints")
    assert config.evaluation.checkpoint_name == "model_best"
    assert config.evaluation.save_inference_outputs is True
    assert config.evaluation.cpu_stage_base_prediction_for_shifted_inference is True
    assert config.evaluation.log_image_every_n_epochs == 5


def test_load_experiment_config_raises_on_unknown_field(tmp_path: Path) -> None:
    # Arrange
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
training:
  num_epochs: 5
unexpected: true
""".strip(),
        encoding="utf-8",
    )

    # Act / Assert
    with pytest.raises(ValidationError):
        _load(config_path)


def test_load_experiment_config_raises_on_invalid_device(tmp_path: Path) -> None:
    # Arrange
    config_path = tmp_path / "invalid_device.yaml"
    config_path.write_text(
        """
runtime:
  device: gpu0
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
""".strip(),
        encoding="utf-8",
    )

    # Act / Assert
    with pytest.raises(ValidationError):
        _load(config_path)


def test_load_experiment_config_accepts_custom_model_input_keys(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "custom_inputs.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
  model_input_keys:
    - recon_act_conc
    - seg
model:
  in_channels: 2
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert config.data.model_input_keys == ["recon_act_conc", "seg"]


def test_load_experiment_config_raises_on_duplicate_model_input_keys(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "duplicate_inputs.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
  model_input_keys:
    - input
    - input
""".strip(),
        encoding="utf-8",
    )

    # Act / Assert
    with pytest.raises(ValidationError):
        _load(config_path)


def test_load_experiment_config_accepts_hyperband_search_space(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "hyperband_search.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
optimization:
  enabled: true
  study_name: unit-hyperband
  n_trials: 12
  sampler: tpe
  pruner: hyperband
  min_resource: 1
  max_resource: 10
  reduction_factor: 3
  search_space:
    learning_rate:
      min: 0.00001
      max: 0.01
      log: true
    rc_loss_weight:
      min: 0.1
      max: 4.0
    model_num_filters:
      min: 32
      max: 128
      step: 32
    model_use_batchnorm_choices:
      - true
      - false
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert config.optimization.enabled is True
    assert config.optimization.pruner == "hyperband"
    assert config.optimization.max_resource == 10
    assert config.optimization.search_space.rc_loss_weight.max == 4.0
    assert config.optimization.search_space.model_num_filters is not None
    assert config.optimization.search_space.model_num_filters.step == 32
    assert config.optimization.search_space.model_use_batchnorm_choices == [
        True,
        False,
    ]


def test_load_experiment_config_accepts_extended_pvc_search_space(
    tmp_path: Path,
) -> None:
    # Arrange
    config_path = tmp_path / "hyperband_extended_pvc.yaml"
    config_path.write_text(
        """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
optimization:
  enabled: true
  search_space:
    pvc_gradient_weight:
      min: 0.1
      max: 2.0
    pvc_boundary_rmse_weight:
      min: 0.0
      max: 1.0
    pvc_activity_conservation_weight:
      min: 0.0
      max: 1.0
    pvc_masked_gradient_weight:
      min: 0.0
      max: 1.0
""".strip(),
        encoding="utf-8",
    )

    # Act
    config = _load(config_path)

    # Assert
    assert config.optimization.search_space.pvc_gradient_weight is not None
    assert config.optimization.search_space.pvc_gradient_weight.max == 2.0
    assert config.optimization.search_space.pvc_boundary_rmse_weight is not None
    assert config.optimization.search_space.pvc_boundary_rmse_weight.max == 1.0
    assert config.optimization.search_space.pvc_activity_conservation_weight is not None
    assert config.optimization.search_space.pvc_masked_gradient_weight is not None


def test_input_normalization_defaults_no_clip_high_percentile() -> None:
    """Clip is off and percentile is 99.9 by default.

    Clipping to [0, 1] caps the target at the percentile scale, so the network
    can never learn the hot cores — the default must not clip. Guards against a
    silent regression to the old clip=True / p99 behaviour.
    """
    from spectro_nn.config.experiment import InputNormalizationConfig

    cfg = InputNormalizationConfig()
    assert cfg.clip_to_unit_range is False
    assert cfg.percentile == 99.9


def test_ct_normalization_defaults_to_the_density_window() -> None:
    """rho_map holds g/mL, not HU.

    A HU window over a density map maps every voxel into a ~0.001-wide band,
    i.e. a constant channel. Guards against a regression to [-1000, 2000].
    """
    from spectro_nn.config.experiment import CTNormalizationConfig

    cfg = CTNormalizationConfig()
    assert (cfg.min_val, cfg.max_val) == (0.0, 2.7)


def test_ct_normalization_rejects_an_inverted_window() -> None:
    from spectro_nn.config.experiment import CTNormalizationConfig

    with pytest.raises(ValidationError, match="max_val > min_val"):
        CTNormalizationConfig(min_val=2.7, max_val=0.0)


def test_search_space_rejects_indivisible_patch_size() -> None:
    """patch_size must be divisible by 2**max(num_blocks) when both are searched."""
    from pydantic import ValidationError

    from spectro_nn.config.experiment import (
        IntSearchSpaceConfig,
        OptimizationSearchSpaceConfig,
    )

    with pytest.raises(ValidationError, match="not divisible"):
        OptimizationSearchSpaceConfig(
            patch_size_choices=[64, 200],  # 200 % 32 != 0
            model_num_blocks=IntSearchSpaceConfig(min=2, max=5, step=1),
        )


def test_search_space_rejects_patch_size_over_memory_cap() -> None:
    from pydantic import ValidationError

    from spectro_nn.config.experiment import OptimizationSearchSpaceConfig

    with pytest.raises(ValidationError, match="memory-safe cap"):
        OptimizationSearchSpaceConfig(patch_size_choices=[512])  # > 384 cap


def test_search_space_accepts_valid_multiples() -> None:
    from spectro_nn.config.experiment import (
        IntSearchSpaceConfig,
        OptimizationSearchSpaceConfig,
    )

    cfg = OptimizationSearchSpaceConfig(
        patch_size_choices=[64, 96, 128, 160, 192, 224, 256],
        model_num_blocks=IntSearchSpaceConfig(min=2, max=5, step=1),
    )
    assert cfg.patch_size_choices == [64, 96, 128, 160, 192, 224, 256]


def test_search_space_auto_patch_range_from_searched_depth() -> None:
    from spectro_nn.config.experiment import (
        IntSearchSpaceConfig,
        OptimizationSearchSpaceConfig,
    )

    cfg = OptimizationSearchSpaceConfig(
        search_patch_size=True,
        min_patch_size=64,
        max_patch_size=384,
        model_num_blocks=IntSearchSpaceConfig(min=2, max=5, step=1),
    )
    # depth 5 -> divisor 32 -> 64..384 step 32
    assert cfg.resolved_patch_size_choices() == list(range(64, 385, 32))


def test_search_space_auto_patch_range_from_base_depth() -> None:
    from spectro_nn.config.experiment import OptimizationSearchSpaceConfig

    cfg = OptimizationSearchSpaceConfig(search_patch_size=True, max_patch_size=256)
    # num_blocks not searched -> use base depth 3 -> divisor 8
    choices = cfg.resolved_patch_size_choices(base_num_blocks=3)
    assert choices[0] == 64 and choices[-1] == 256
    assert all(c % 8 == 0 for c in choices)


def test_search_space_patch_off_and_override() -> None:
    from spectro_nn.config.experiment import OptimizationSearchSpaceConfig

    assert OptimizationSearchSpaceConfig().resolved_patch_size_choices() is None
    override = OptimizationSearchSpaceConfig(
        patch_size_choices=[128], search_patch_size=True
    )
    assert override.resolved_patch_size_choices() == [128]


class TestSearchSpaceLossWeightsAreOptIn:
    """A study that does not list pvc/dice weights must not sample them."""

    def test_omitted_loss_weights_default_to_not_searched(self) -> None:
        """They used to default to a live 0.1..2.0 range.

        That silently sampled them in any study omitting them, which turned
        search_arch_v7 — an architecture-only search whose whole premise is a
        loss held identical across trials — into one where the PVC:Dice ratio
        also swung by a factor of 400.
        """
        space = OptimizationSearchSpaceConfig()
        assert space.pvc_weight is None
        assert space.dice_weight is None

    def test_explicit_loss_weights_are_still_searched(self) -> None:
        """A study that asks for them keeps getting them."""
        space = OptimizationSearchSpaceConfig(
            pvc_weight=FloatSearchSpaceConfig(min=0.9, max=1.4),
        )
        assert space.pvc_weight is not None
        assert space.pvc_weight.max == 1.4


class TestRetiredEvaluationFields:
    """A config.json saved before a field was removed must still load."""

    def test_retired_fields_are_stripped_not_rejected(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """compute_psnr / compute_pvc never had an implementation.

        Removing them from the schema made every run started earlier
        unresumable (and un-inferable): its saved config.json still carries
        them, and EvaluationConfig forbids extras.
        """
        from spectro_nn.config.experiment import EvaluationConfig

        with caplog.at_level("WARNING"):
            evaluation = EvaluationConfig.model_validate(
                {"compute_psnr": True, "compute_pvc": False, "compute_ssim": True}
            )

        assert evaluation.compute_ssim is True
        assert not hasattr(evaluation, "compute_pvc")
        assert "evaluation.compute_psnr" in caplog.text
        assert "evaluation.compute_pvc" in caplog.text

    def test_unknown_field_still_rejected(self) -> None:
        """Only the named retired keys pass; a typo must still fail."""
        from spectro_nn.config.experiment import EvaluationConfig

        with pytest.raises(ValidationError, match="compute_dise"):
            EvaluationConfig.model_validate({"compute_dise": True})

    def test_full_config_with_retired_field_validates(self, tmp_path: Path) -> None:
        """The end-to-end path a --resume takes through the full schema."""
        config_path = tmp_path / "experiment.yaml"
        config_path.write_text(
            """
data:
  train_path: data/train
  val_path: data/val
  eval_path: data/eval
  output_dir: outputs/run1
evaluation:
  compute_pvc: false
""".strip(),
            encoding="utf-8",
        )

        config = _load(config_path)

        assert config.evaluation.compute_dice is True


class TestRegularisationConfig:
    """Defaults must leave every existing experiment bit-for-bit unchanged."""

    def test_defaults_are_plain_adam_without_decay(self) -> None:
        from spectro_nn.config.experiment import TrainingConfig

        training = TrainingConfig()

        assert training.optimizer_type == "adam"
        assert training.weight_decay == 0.0
        assert training.weight_decay_skip_norm_and_bias is True

    def test_negative_weight_decay_is_rejected(self) -> None:
        import pydantic

        from spectro_nn.config.experiment import TrainingConfig

        with pytest.raises(pydantic.ValidationError):
            TrainingConfig(weight_decay=-0.1)

    def test_unknown_optimizer_is_rejected_at_config_time(self) -> None:
        import pydantic

        from spectro_nn.config.experiment import TrainingConfig

        with pytest.raises(pydantic.ValidationError):
            TrainingConfig(optimizer_type="sgd")

    def test_config_optimizer_names_match_what_core_can_build(self) -> None:
        """The schema must not accept a name the builder would then reject."""
        import typing

        from spectro_nn.config.experiment import TrainingConfig
        from spectro_nn.core.optimizers import OPTIMIZER_NAMES

        annotation = TrainingConfig.model_fields["optimizer_type"].annotation

        assert set(typing.get_args(annotation)) == set(OPTIMIZER_NAMES)

    def test_search_space_leaves_regularisation_alone_by_default(self) -> None:
        from spectro_nn.config.experiment import OptimizationSearchSpaceConfig

        search = OptimizationSearchSpaceConfig()

        assert search.weight_decay is None
        assert search.optimizer_type_choices is None


def test_auto_device_resolves_to_what_the_machine_has(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``auto`` never reaches the trainer: config.json records the real device,
    whether ``auto`` was given or left as the default."""
    monkeypatch.setattr("spectro_nn.core.devices.best_available_device", lambda: "mps")
    data = {
        "training_data_root": str(tmp_path),
        "training_data": "d",
        "output_dir": str(tmp_path / "out"),
    }
    assert ExperimentConfig.model_validate({"data": data}).runtime.device == "mps"
    explicit = {"data": data, "runtime": {"device": "auto"}}
    assert ExperimentConfig.model_validate(explicit).runtime.device == "mps"
    pinned = {"data": data, "runtime": {"device": "cpu"}}
    assert ExperimentConfig.model_validate(pinned).runtime.device == "cpu"
