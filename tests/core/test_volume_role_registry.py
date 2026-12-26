"""Alias-drift guard for ``spectro_nn.core.volume_roles``.

Every disk key any site uses for a role must be known to
``DEFAULT_ROLE_ALIASES``, and each site's *ordering* is snapshotted. The
orderings are deliberately not unified — ``_evalpreds`` prefers
``("target", "true_act_conc")`` while ``_dosimetry`` prefers
``("true_act_conc", "smi_map", "true")``; collapsing them is a behaviour
change that belongs to the dosimetry re-layering phase.

The two *prediction* tables also disagree — ``_evalpreds`` accepts ``pred``
while the dosimetry adapter accepts ``prediction`` — which went unnoticed
until ``VolumeRole.PREDICTION`` was added, because neither was covered.
Both spellings are registered; the orderings stay pinned per site.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from spectro_nn.core.volume_roles import (
    AUXILIARY_ROLES,
    CATEGORICAL_ROLES,
    DEFAULT_ROLE_ALIASES,
    VolumeRole,
    derived_key,
    known_aliases,
    written_aliases,
)

_REPO = Path(__file__).resolve().parents[2]


def _load_script(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestEnum:
    def test_values_are_the_pipeline_keys(self) -> None:
        assert [r.value for r in VolumeRole] == [
            "input",
            "target",
            "seg",
            "body_mask",
            "lesion_map",
        ]

    def test_prediction_is_not_a_role(self) -> None:
        """It is written, never read, so DatasetSchema must not offer it."""
        assert "inference" not in {r.value for r in VolumeRole}
        assert "inference" in written_aliases("prediction")

    def test_roles_are_plain_strings_for_dict_access(self) -> None:
        batch = {"target": 1}
        assert batch[VolumeRole.TARGET] == 1
        assert f"{VolumeRole.SEG}" == "seg"

    def test_auxiliary_and_categorical_sets(self) -> None:
        assert AUXILIARY_ROLES == (
            VolumeRole.TARGET,
            VolumeRole.SEG,
            VolumeRole.BODY_MASK,
        )
        assert {
            VolumeRole.SEG,
            VolumeRole.BODY_MASK,
            VolumeRole.LESION_MAP,
        } == CATEGORICAL_ROLES

    def test_derived_key(self) -> None:
        assert derived_key(VolumeRole.TARGET, "norm_mean") == "target_norm_mean"
        assert (
            derived_key("recon_act_conc", "fg_indices") == "recon_act_conc_fg_indices"
        )

    def test_every_role_has_aliases_including_its_own_name(self) -> None:
        for role in VolumeRole:
            assert role.value in known_aliases(role)


class TestAliasCoverage:
    """Each alias table in the repo is covered by the registry, ordering pinned."""

    @staticmethod
    def _assert_covered(role: VolumeRole, site: tuple[str, ...]) -> None:
        missing = set(site) - set(DEFAULT_ROLE_ALIASES[role])
        assert not missing, f"{role}: aliases {missing} unknown to the registry"

    def test_dosimetry_npz_reader(self) -> None:
        from spectro_nn.io import dosimetry_npz as d

        assert d._AUTO_TRUE_KEYS == ("true_act_conc", "smi_map", "true")
        # Order matters, not just membership: the first hit becomes the
        # "uncorrected" baseline every dose comparison is measured against, so
        # it must be the volume the network actually saw. recon_act_conc is
        # the configured model input; recon_noiseless_act_conc is a fallback
        # for archives that carry nothing else, and preferring it silently
        # reversed the sign of the reported improvement.
        assert d._AUTO_INPUT_KEYS == (
            "recon_act_conc",
            "input",
            "recon_noiseless_act_conc",
        )
        assert d._AUTO_LESION_MAP_KEYS == ("lesion_maps", "lesion_map")
        self._assert_covered(VolumeRole.TARGET, d._AUTO_TRUE_KEYS)
        self._assert_covered(VolumeRole.INPUT, d._AUTO_INPUT_KEYS)
        self._assert_covered(VolumeRole.LESION_MAP, d._AUTO_LESION_MAP_KEYS)
        self._assert_covered(VolumeRole.TARGET, d.TRUE_SOURCE_CHOICES[1:])
        assert d._AUTO_PREDICTION_KEYS == ("inference", "prediction")
        assert not set(d._AUTO_PREDICTION_KEYS) - set(written_aliases("prediction"))

    def test_eval_preds_npz_reader(self) -> None:
        from spectro_nn.io import eval_preds_npz as e

        assert e._PREDICTION_KEYS == ("inference", "pred")
        assert e._TARGET_KEYS == ("target", "true_act_conc", "smi_map", "true")
        assert e._SEG_KEYS == ("segmentation", "seg")
        assert e._BODY_MASK_KEYS == ("segmentation_body", "body_mask")
        assert e._LESION_MAP_KEYS == ("lesion_maps", "lesion_map")
        assert not set(e._PREDICTION_KEYS) - set(written_aliases("prediction"))
        self._assert_covered(VolumeRole.TARGET, e._TARGET_KEYS)
        self._assert_covered(VolumeRole.SEG, e._SEG_KEYS)
        self._assert_covered(VolumeRole.BODY_MASK, e._BODY_MASK_KEYS)
        self._assert_covered(VolumeRole.LESION_MAP, e._LESION_MAP_KEYS)

    def test_check_calibration_gap_script(self) -> None:
        mod = _load_script(
            _REPO / "scripts" / "check_calibration_gap.py", "check_calibration_gap"
        )
        assert mod._RECON_KEYS == (
            "recon_act_conc",
            "recon_noiseless_act_conc",
            "recon_noisy_act_conc",
        )
        assert mod._TRUTH_KEYS == ("true_act_conc", "smi_map")
        assert mod._BODY_KEYS == ("segmentation_body",)
        self._assert_covered(VolumeRole.INPUT, mod._RECON_KEYS)
        self._assert_covered(VolumeRole.TARGET, mod._TRUTH_KEYS)
        self._assert_covered(VolumeRole.BODY_MASK, mod._BODY_KEYS)

    def test_config_defaults_are_registered(self) -> None:
        from spectro_nn.config.experiment import DatasetSchema

        schema = DatasetSchema()
        assert schema.target in DEFAULT_ROLE_ALIASES[VolumeRole.TARGET]
        assert schema.seg in DEFAULT_ROLE_ALIASES[VolumeRole.SEG]
        assert schema.body_mask in DEFAULT_ROLE_ALIASES[VolumeRole.BODY_MASK]

    def test_canonical_role_names_match_the_enum(self) -> None:
        from spectro_nn.config.experiment import CANONICAL_ROLE_NAMES

        assert frozenset(r.value for r in VolumeRole) == CANONICAL_ROLE_NAMES
