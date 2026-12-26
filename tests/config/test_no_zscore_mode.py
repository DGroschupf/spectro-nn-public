"""The per-sample z-score normalization mode no longer exists."""

from __future__ import annotations

import pytest

from spectro_nn.config.experiment import InputNormalizationConfig, NormalizationMethod
from spectro_nn.core.data import transforms


def test_enum_has_no_zscore_member() -> None:
    assert {m.value for m in NormalizationMethod} == {"none", "global_percentile"}


def test_config_rejects_zscore() -> None:
    with pytest.raises(ValueError):
        InputNormalizationConfig(method="nonzero_zscore")  # type: ignore[arg-type]


def test_transform_builders_reject_zscore() -> None:
    with pytest.raises(ValueError, match="Unsupported normalization_method"):
        transforms.build_train_transforms(
            model_input_keys=("recon_act_conc",),
            normalization_method="nonzero_zscore",
            npz_key_map={"recon_act_conc": "recon_act_conc"},
        )


def test_no_store_stats_transform_is_left() -> None:
    assert not hasattr(transforms, "NormalizeIntensityStoreStatsd")
