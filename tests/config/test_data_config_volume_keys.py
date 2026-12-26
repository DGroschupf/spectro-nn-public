"""``DataConfig`` volume-key behaviour and the no-stranded-models proof.

Every ``checkpoints/config.json`` under ``outputs/`` and every
``models.config`` row in the catalog is in the flat (legacy) form. These
tests pin that the flat form keeps validating — over the three machine key
sets and the two root ``configs/exp1_*.yaml`` data blocks read from disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from spectro_nn.config.experiment import CroppingConfig, DataConfig
from tests.conftest import LEGACY_DISK_KEYS, PRODUCTION_DISK_KEYS

_REPO = Path(__file__).resolve().parents[2]
_MACHINE_CONFIGS = ("cluster", "nuk", "mac")
# Generated retrain configs from before data.volumes existed, kept as old-form
# fixtures: the closest thing to a real persisted config.json.
_OLD_FORM_CONFIGS = (
    "exp1_l1_retrain_local.yaml",
    "exp1_mamba_best_search_nmae_search.yaml",
)


def _machine_data_block(name: str) -> dict[str, object]:
    """The machine config rewritten in the *old* flat form.

    The shipped YAML now uses ``volumes:``; a persisted ``config.json`` from
    before the migration spells the same keys flat, so that is what is
    validated here.
    """
    path = _REPO / "configs" / "hydra" / "data" / f"{name}.yaml"
    block = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    volumes = dict(block.pop("volumes"))
    block.pop("check", None)
    block.update(
        {
            "model_input_keys": list(volumes["input"]),
            "target_key": volumes["target"],
            "seg_key": volumes["seg"],
            "body_mask_key": volumes["body_mask"],
            "lesion_map_key": volumes.get("lesion_map"),
            "passthrough_keys": list(volumes.get("passthrough") or []),
        }
    )
    return block


def _old_form_data_block(name: str) -> dict[str, object]:
    path = Path(__file__).parent / "fixtures" / name
    return dict(yaml.safe_load(path.read_text(encoding="utf-8"))["data"])


class TestDefaults:
    def test_role_key_defaults(self) -> None:
        cfg = DataConfig(train_path=".", val_path=".", eval_path=".", output_dir=".")
        assert cfg.target_key == "target"
        assert cfg.seg_key == "segmentation"
        assert cfg.body_mask_key == "segmentation_body"
        assert cfg.lesion_map_key is None
        assert cfg.model_input_keys == ["input"]
        assert cfg.passthrough_keys == []


class TestOldFormStillValidates:
    @pytest.mark.parametrize("machine", _MACHINE_CONFIGS)
    def test_machine_key_sets(self, machine: str) -> None:
        block = _machine_data_block(machine)
        assert "volumes" not in block
        cfg = DataConfig.model_validate(block)
        assert cfg.target_key == "smi_map"
        assert cfg.volumes is not None and cfg.volumes.target == "smi_map"
        assert cfg.model_input_keys == PRODUCTION_DISK_KEYS["input"]
        assert cfg.lesion_map_key == "lesion_maps"

    @pytest.mark.parametrize("name", _OLD_FORM_CONFIGS)
    def test_old_form_configs_from_disk(self, name: str) -> None:
        cfg = DataConfig.model_validate(_old_form_data_block(name))
        assert cfg.target_key == LEGACY_DISK_KEYS["target"]
        assert cfg.passthrough_keys == ["smi_map"]

    def test_legacy_disk_key_set(self) -> None:
        cfg = DataConfig(
            train_path=".",
            val_path=".",
            eval_path=".",
            output_dir=".",
            target_key="true_act_conc",
            model_input_keys=["recon_noisy_act_conc", "rho_map"],
        )
        assert cfg.model_input_keys == ["recon_noisy_act_conc", "rho_map"]


class TestDeriveSplitPaths:
    def test_derived_from_root_and_dataset(self) -> None:
        cfg = DataConfig(training_data_root="/data", training_data="ds", output_dir=".")
        assert cfg.train_path == Path("/data/ds/train")
        assert cfg.val_path == Path("/data/ds/val")
        assert cfg.eval_path == Path("/data/ds/test")

    def test_explicit_path_wins(self) -> None:
        cfg = DataConfig(
            training_data_root="/data",
            training_data="ds",
            train_path="/elsewhere/train",
            output_dir=".",
        )
        assert cfg.train_path == Path("/elsewhere/train")
        assert cfg.val_path == Path("/data/ds/val")

    def test_unset_and_underivable_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot be derived"):
            DataConfig(output_dir=".")


class TestCroppingKeysAreCanonical:
    def test_defaults_are_role_names_not_disk_keys(self) -> None:
        cfg = CroppingConfig()
        assert cfg.label_key == "body_mask"
        assert cfg.aimed_label_key == "seg"


def _base(**extra: object) -> dict[str, object]:
    return {
        "train_path": ".",
        "val_path": ".",
        "eval_path": ".",
        "output_dir": ".",
        **extra,
    }


class TestVolumesForm:
    def test_volumes_mirror_down_onto_the_flat_fields(self) -> None:
        cfg = DataConfig.model_validate(
            _base(
                volumes={
                    "input": ["recon_act_conc", "rho_map"],
                    "target": "smi_map",
                    "lesion_map": "lesion_maps",
                    "passthrough": ["smi_map"],
                }
            )
        )
        assert cfg.model_input_keys == ["recon_act_conc", "rho_map"]
        assert cfg.target_key == "smi_map"
        assert cfg.seg_key == "segmentation"
        assert cfg.body_mask_key == "segmentation_body"
        assert cfg.lesion_map_key == "lesion_maps"
        assert cfg.passthrough_keys == ["smi_map"]

    def test_flat_fields_build_the_schema(self) -> None:
        cfg = DataConfig.model_validate(
            _base(target_key="true_act_conc", model_input_keys=["a", "b"])
        )
        assert cfg.volumes is not None
        assert cfg.volumes.target == "true_act_conc"
        assert cfg.volumes.input == ["a", "b"]
        assert cfg.schema is cfg.volumes

    def test_both_forms_agreeing_is_fine(self) -> None:
        cfg = DataConfig.model_validate(
            _base(
                target_key="smi_map",
                model_input_keys=["a"],
                volumes={"target": "smi_map", "input": ["a"]},
            )
        )
        assert cfg.target_key == "smi_map"

    def test_both_forms_disagreeing_raises_with_both_values(self) -> None:
        with pytest.raises(
            ValueError, match=r"smi_map.*true_act_conc|true_act_conc.*smi_map"
        ):
            DataConfig.model_validate(
                _base(target_key="true_act_conc", volumes={"target": "smi_map"})
            )

    def test_resume_config_with_both_forms_round_trips(self) -> None:
        """``config.json`` carries both forms; reloading must not raise."""
        original = DataConfig.model_validate(
            _base(
                volumes={
                    "input": ["recon_act_conc", "rho_map"],
                    "target": "smi_map",
                    "passthrough": ["smi_map"],
                }
            )
        )
        dumped = original.model_dump(mode="json")
        assert (
            dumped["target_key"] == "smi_map"
            and dumped["volumes"]["target"] == "smi_map"
        )
        reloaded = DataConfig.model_validate(dumped)
        assert reloaded.model_dump(mode="json") == dumped

    def test_typo_in_volumes_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="extra"):
            DataConfig.model_validate(_base(volumes={"targt": "smi_map"}))

    def test_schema_helpers(self) -> None:
        from spectro_nn.config.experiment import DatasetSchema

        schema = DatasetSchema(
            input=["recon_act_conc", "rho_map"],
            target="smi_map",
            lesion_map="lesion_maps",
            passthrough=["smi_map", "extra"],
        )
        assert schema.role_map() == {
            "target": "smi_map",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
            "lesion_map": "lesion_maps",
        }
        assert schema.source_key_map() == {
            "recon_act_conc": "recon_act_conc",
            "rho_map": "rho_map",
            "smi_map": "smi_map",
            "extra": "extra",
            "target": "smi_map",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
            "lesion_map": "lesion_maps",
        }
        assert schema.all_disk_keys() == (
            "recon_act_conc",
            "rho_map",
            "smi_map",
            "segmentation",
            "segmentation_body",
            "lesion_maps",
            "extra",
        )
        assert schema.categorical_disk_keys() == {
            "segmentation",
            "segmentation_body",
            "lesion_maps",
        }
        assert len(schema.fingerprint()) == 16
        assert schema.fingerprint() != DatasetSchema().fingerprint()

    def test_role_entry_wins_over_an_input_named_like_a_role(self) -> None:
        from spectro_nn.config.experiment import DatasetSchema

        schema = DatasetSchema(input=["target", "rho_map"], target="smi_map")
        assert schema.source_key_map()["target"] == "smi_map"


class TestDeprecation:
    @pytest.fixture(autouse=True)
    def _reset_warned(self) -> None:
        from spectro_nn.config import experiment as exp

        exp._WARNED_LEGACY_FIELD_SETS.clear()

    def test_explicit_flat_field_warns_on_both_channels(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            caplog.at_level("WARNING", logger="spectro_nn.config.experiment"),
            pytest.warns(DeprecationWarning, match="data.target_key"),
        ):
            DataConfig.model_validate(_base(target_key="smi_map"))
        assert any("data.target_key" in r.getMessage() for r in caplog.records)

    def test_same_field_set_warns_once(self) -> None:
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            DataConfig.model_validate(_base(target_key="smi_map"))
            DataConfig.model_validate(_base(target_key="true_act_conc"))
        assert sum(issubclass(w.category, DeprecationWarning) for w in caught) == 1

    def test_volumes_form_does_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            DataConfig.model_validate(_base(volumes={"target": "smi_map"}))

    def test_defaults_only_do_not_warn(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            DataConfig.model_validate(_base())


class TestCroppingValidator:
    @pytest.mark.parametrize("key", ["segmentation_body", "smi_map", ""])
    def test_disk_key_is_rejected(self, key: str) -> None:
        with pytest.raises(ValueError, match="canonical volume role"):
            CroppingConfig(label_key=key)

    @pytest.mark.parametrize(
        "key", ["body_mask", "seg", "lesion_map", "input", "target"]
    )
    def test_role_names_are_accepted(self, key: str) -> None:
        assert CroppingConfig(aimed_label_key=key).aimed_label_key == key


class TestDataCheckConfig:
    def test_defaults(self) -> None:
        from spectro_nn.config.experiment import DataCheckConfig, DataCheckMode

        cfg = DataCheckConfig()
        assert cfg.mode is DataCheckMode.SCHEMA
        assert cfg.max_patients == 8
        assert cfg.splits == ["train", "val"]
        assert cfg.allow_all_zero_roles is None
        assert cfg.target_value_range is None
        assert cfg.fail_on_warning is False

    def test_unknown_role_in_allow_all_zero_is_rejected(self) -> None:
        from spectro_nn.config.experiment import DataCheckConfig

        with pytest.raises(ValueError, match="unknown roles"):
            DataCheckConfig(allow_all_zero_roles=["segmentation"])

    def test_attached_to_data_config(self) -> None:
        cfg = DataConfig.model_validate(_base(check={"mode": "off"}))
        assert cfg.check.mode == "off"
