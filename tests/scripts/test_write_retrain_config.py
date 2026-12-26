"""A retrain must train the winning trial under the recipe it was selected with.

The retrain preset used to be a standalone template with the best trial's
parameters injected, which silently replaced every value the search had
pinned: ``exp1_l1_retrain`` ran at a tenth of the trial's peak learning rate
(``max_lr_factor`` 1.0 vs the searches' 10.0), a different warm-up, batch and
patch size, and selected its checkpoint on the validation loss. These tests
compose the search and the generated retrain side by side and allow them to
differ only where a full-length retrain is meant to.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra_zen import instantiate

from spectro_nn.config.data_locations import register_data_location_resolver
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.config.hydra_schema import register_schemas

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "write_retrain_config.py"
_CONFIG_DIR = _REPO / "configs" / "hydra"
_TEMPLATES = sorted(
    p.stem for p in (_CONFIG_DIR / "experiment").glob("exp1_*_retrain.yaml")
)
_BEST_PARAMS: dict[str, object] = {
    "learning_rate": 2.5e-4,
    "dice_weight": 0.4,
    "pvc_l1_other_weight": 0.3,
    "warmup_fraction": 0.1,
}
_PARAM_KEYS = (
    "training.learning_rate",
    "losses.dice_weight",
    "losses.pvc.weight_l1_other",
    "training.lr_scheduler.warmup_epochs",
)

register_schemas()
register_data_location_resolver()


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_write_retrain_config", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _preset(name: str) -> dict[str, Any]:
    return yaml.safe_load((_CONFIG_DIR / "experiment" / f"{name}.yaml").read_text())


def _compose(config_dir: Path, experiment: str) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name="base", overrides=[f"+experiment={experiment}"])
    config = instantiate(cfg)
    assert isinstance(config, ExperimentConfig)
    return config


def _flat(node: object, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for key, value in node.items():
            out.update(_flat(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: node}


def _covered(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(key == p or key.startswith(f"{p}.") for p in prefixes)


@pytest.fixture(scope="module")
def composed(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ExperimentConfig, ExperimentConfig]:
    """``(search, retrain)`` for search_loss_v8b and the shipped L1 template."""
    config, unmapped = script.build_retrain_config(
        _preset("archived/search_loss_v8b"),
        _preset("exp1_l1_retrain"),
        _BEST_PARAMS,
        model_name="unet",
        default_num_epochs=300,
    )
    assert unmapped == []
    config_dir = tmp_path_factory.mktemp("configs") / "hydra"
    shutil.copytree(_CONFIG_DIR, config_dir)
    (config_dir / "experiment" / "retrain_under_test.yaml").write_text(
        "# @package _global_\n" + yaml.safe_dump(config, sort_keys=False)
    )
    return (
        _compose(config_dir, "archived/search_loss_v8b"),
        _compose(config_dir, "retrain_under_test"),
    )


class TestRetrainKeepsTheSearchRecipe:
    def test_it_differs_from_the_search_only_where_a_retrain_may(
        self, composed: tuple[ExperimentConfig, ExperimentConfig]
    ) -> None:
        search, retrain = (_flat(c.model_dump(mode="json")) for c in composed)
        allowed = (
            *script.RETRAIN_TEMPLATE_KEYS,
            *_PARAM_KEYS,
            "optimization.enabled",
            # journal://${data.output_dir}/optuna/... follows the output dir;
            # unused, since optimization is disabled.
            "optimization.storage",
        )

        changed = sorted(
            key
            for key in search.keys() | retrain.keys()
            if search.get(key) != retrain.get(key) and not _covered(key, allowed)
        )

        assert changed == []

    def test_the_values_the_old_template_replaced_now_match(
        self, composed: tuple[ExperimentConfig, ExperimentConfig]
    ) -> None:
        search, retrain = composed
        schedule = retrain.training.lr_scheduler

        assert schedule.max_lr_factor == search.training.lr_scheduler.max_lr_factor
        assert schedule.pct_start == search.training.lr_scheduler.pct_start
        assert retrain.training.batch_size == search.training.batch_size == 4
        assert retrain.cropping.patch_size == search.cropping.patch_size
        assert retrain.model.unet.num_filters == search.model.unet.num_filters
        assert retrain.optimization.prune_metric == search.optimization.prune_metric
        assert (
            retrain.evaluation.selection_smoothing_window
            == search.evaluation.selection_smoothing_window
        )

    def test_it_is_a_full_length_run_of_the_best_trial(
        self, composed: tuple[ExperimentConfig, ExperimentConfig]
    ) -> None:
        search, retrain = composed

        assert retrain.optimization.enabled is False
        assert retrain.training.num_epochs == 1000
        assert retrain.training.learning_rate == pytest.approx(2.5e-4)
        assert retrain.training.lr_scheduler.warmup_epochs == 100
        assert str(retrain.data.output_dir) == f"{search.data.output_dir}-retrain"


class TestTemplateContract:
    @pytest.mark.parametrize("template", _TEMPLATES)
    def test_every_shipped_template_only_sets_retrain_keys(self, template: str) -> None:
        assert script.disallowed_template_keys(_preset(template)) == []

    def test_a_template_that_pins_the_recipe_is_rejected(self) -> None:
        template = {
            "defaults": [{"override /model": "unet"}],
            "training": {"num_epochs": 1000, "lr_scheduler": {"max_lr_factor": 1.0}},
        }

        with pytest.raises(ValueError, match="max_lr_factor") as excinfo:
            script.build_retrain_config(
                _preset("archived/search_loss_v8b"), template, {}, "unet", 300
            )
        assert "defaults" in str(excinfo.value)

    def test_a_template_output_dir_wins_over_the_derived_one(self) -> None:
        config, _ = script.build_retrain_config(
            _preset("archived/search_loss_v8b"),
            {"data": {"output_dir": "outputs/retrain"}},
            {},
            "unet",
            300,
        )

        assert config["data"]["output_dir"] == "outputs/retrain"


class TestEveryOptimizerParamIsMapped:
    """Every param the optimizer can suggest has a retrain-config key.

    An unmapped param makes the script refuse to write the retrain (or, with
    ``--allow-unmapped``, fall back to the search preset's value). The L2
    region weights (searched by v8/v8b) and ``weight_decay`` /
    ``optimizer_type`` (searched by v9) were all unmapped when this was added,
    so none of those studies could be retrained. ``lr_scheduler_pct_start``
    (v8c) and ``model_activation`` (v7d) then slipped past a hand-kept list of
    names, which is why the list is now read from the optimizer's source.
    """

    @staticmethod
    def _suggested_params() -> set[str]:
        """Every param name the optimizer can suggest.

        Literal names come from the suggest calls in the module source, so a
        new search axis cannot bypass this test. The spec tables and the
        ``pvc_weight`` / ``dice_weight`` loop name theirs indirectly.
        ``patch_size`` and ``warmup_fraction`` are translated by
        ``apply_best_params`` itself, not through the key map.
        """
        import inspect
        import re

        from spectro_nn.application import optimizer_search_space

        literal = set(
            re.findall(
                r"suggest_(?:categorical|float|int)\(\s*(?:trial,\s*)?\"(\w+)\"",
                inspect.getsource(optimizer_search_space),
            )
        )
        # Guards the scan itself: a renamed helper must not make it vacuous.
        assert {"learning_rate", "lr_scheduler_pct_start", "model_activation"} <= (
            literal
        )
        return (
            literal
            | {"pvc_weight", "dice_weight"}
            | {name for _, name, _ in optimizer_search_space._PVC_WEIGHT_SPECS}
            | {name for _, name, _ in optimizer_search_space._MODEL_INT_SPECS}
        ) - {"patch_size", "warmup_fraction"}

    def test_every_suggested_param_resolves_to_a_config_key(self) -> None:
        unmapped = sorted(
            param
            for param in self._suggested_params()
            if script._config_key_for(param, "swinfir") is None
        )
        assert unmapped == []

    def test_schedule_and_activation_axes_land_where_the_schema_reads_them(
        self,
    ) -> None:
        assert script._config_key_for("lr_scheduler_pct_start", "unet") == (
            "training.lr_scheduler.pct_start"
        )
        assert script._config_key_for("model_activation", "unet") == (
            "model.unet.activation"
        )

    def test_swinfir_search_axes_land_where_the_schema_reads_them(self) -> None:
        assert script._config_key_for("model_num_layers", "swinfir") == (
            "model.swinfir.num_layers"
        )
        assert script._config_key_for("weight_decay", "swinfir") == (
            "training.weight_decay"
        )
        assert script._config_key_for("pvc_focal_frequency_weight", "swinfir") == (
            "losses.pvc.weight_focal_frequency"
        )
