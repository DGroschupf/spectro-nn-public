"""Property-based tests (hypothesis) for config model invariants."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectro_nn.config.experiment import (
    FloatSearchSpaceConfig,
    IntSearchSpaceConfig,
    ModelConfig,
    ObjectiveWeightsConfig,
)

finite_floats = st.floats(
    allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
)


class TestFloatSearchSpaceBounds:
    @given(low=finite_floats, high=finite_floats)
    def test_accepts_iff_max_greater_min(self, low: float, high: float) -> None:
        """Any finite pair is accepted exactly when max > min."""
        if high > low:
            config = FloatSearchSpaceConfig(min=low, max=high)
            assert config.min == low
            assert config.max == high
        else:
            with pytest.raises(ValidationError):
                FloatSearchSpaceConfig(min=low, max=high)


class TestIntSearchSpaceBounds:
    @given(
        low=st.integers(min_value=-1000, max_value=1000),
        high=st.integers(min_value=-1000, max_value=1000),
    )
    def test_accepts_iff_max_greater_min(self, low: int, high: int) -> None:
        if high > low:
            assert IntSearchSpaceConfig(min=low, max=high).max == high
        else:
            with pytest.raises(ValidationError):
                IntSearchSpaceConfig(min=low, max=high)


class TestObjectiveWeights:
    @given(weight=st.floats(allow_nan=False, max_value=-1e-9))
    def test_rejects_negative_weights(self, weight: float) -> None:
        with pytest.raises(ValidationError):
            ObjectiveWeightsConfig(kidney_rc=weight)

    @given(
        kidney=st.floats(min_value=0, max_value=100),
        lesion=st.floats(min_value=0, max_value=100),
        body=st.floats(min_value=0, max_value=100),
    )
    def test_accepts_any_non_negative_combination(
        self, kidney: float, lesion: float, body: float
    ) -> None:
        weights = ObjectiveWeightsConfig(
            kidney_rc=kidney, lesion_rc=lesion, body_nmae=body
        )
        assert (weights.kidney_rc, weights.lesion_rc, weights.body_nmae) == (
            kidney,
            lesion,
            body,
        )


class TestModelShorthandPropagation:
    @given(
        num_filters=st.integers(min_value=1, max_value=512),
        num_blocks=st.integers(min_value=1, max_value=12),
    )
    def test_shorthand_reaches_every_subconfig(
        self, num_filters: int, num_blocks: int
    ) -> None:
        """Top-level shorthand must propagate into all architecture configs."""
        config = ModelConfig.model_validate(
            {"num_filters": num_filters, "num_blocks": num_blocks}
        )
        for sub in (
            config.unet,
            config.swinir,
            config.swinfir,
            config.restormer,
            config.mamba,
            config.swinunetr,
        ):
            assert sub.num_filters == num_filters
            assert sub.num_blocks == num_blocks

    @given(num_filters=st.integers(min_value=1, max_value=512))
    def test_shorthand_wins_over_the_group_default(self, num_filters: int) -> None:
        """Reversed deliberately — the old precedence made the shorthand dead.

        Every ``configs/hydra/model/*.yaml`` writes its sub-config block
        explicitly, so with the sub-config merged last a top-level
        ``model.num_filters=...`` could NEVER take effect — including the
        example at docs/hydra.md:153, which promises "same result, more
        specific". The dead value was still written into the run's config.json,
        so a CLI depth ablation produced four identical models with four
        distinct-looking configs.

        No shipped config sets the shorthand form, so nothing changes meaning;
        only a CLI override starts working as documented.
        """
        config = ModelConfig.model_validate(
            {"num_filters": num_filters, "unet": {"num_filters": 7}}
        )
        assert config.unet.num_filters == num_filters
        assert config.swinir.num_filters == num_filters


class TestPerLesionObjectiveParameters:
    """The per-lesion term's parameters live beside the weights they shape."""

    def test_defaults_track_the_partial_volume_deficit(self) -> None:
        weights = ObjectiveWeightsConfig()
        assert weights.lesion_each_rc == 0.0
        assert weights.lesion_size_weight_exponent == pytest.approx(1 / 3)
        assert weights.lesion_min_volume_ml == 1.0
        assert weights.lesion_min_voxels == 8

    @pytest.mark.parametrize(
        "field, value",
        [
            ("lesion_each_rc", -0.1),
            ("lesion_size_weight_exponent", -0.1),
            ("lesion_min_volume_ml", 0.0),
            ("lesion_min_voxels", 0),
        ],
    )
    def test_rejects_out_of_range_parameters(self, field: str, value: float) -> None:
        with pytest.raises(ValidationError):
            ObjectiveWeightsConfig(**{field: value})

    def test_objective_prune_metric_and_its_aliases_compose(self) -> None:
        from spectro_nn.config.experiment import OptimizationConfig

        for name in ("objective", "recovery", "recovery_full_volume"):
            assert OptimizationConfig(prune_metric=name).prune_metric == name
        with pytest.raises(ValidationError):
            OptimizationConfig(prune_metric="loss")
