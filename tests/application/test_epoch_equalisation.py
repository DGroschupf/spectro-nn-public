"""An epoch must hold comparable data whatever patch size a trial sampled.

One crop per patient means the data a model sees per epoch scales with the
patch VOLUME. Searching patch size against a fixed epoch budget would then
compare architectures fed 27x different amounts — at a 192 reference a 64 patch
sees 3% of what a 192 patch sees — and Hyperband's early rungs would cut the
starved ones first. The search would reliably answer "large patch wins" for a
reason that has nothing to do with the patch.
"""

from __future__ import annotations

import pytest
from torch.utils.data import Dataset

from spectro_nn.application.trainer import _repeat_epoch, _RepeatedEpochDataset
from spectro_nn.config.experiment import CroppingConfig


class _Counting(Dataset):
    """Records which base indices were asked for."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.seen: list[int] = []

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> int:
        self.seen.append(index)
        return index


def _cropping(patch: int, reference: int | None = 192) -> CroppingConfig:
    return CroppingConfig(
        patch_size=(patch, patch, patch), reference_patch_size=reference
    )


class TestVisitCount:
    @pytest.mark.parametrize(
        ("patch", "expected"), [(192, 1), (160, 2), (128, 3), (64, 27)]
    )
    def test_visits_scale_with_the_inverse_patch_volume(
        self, patch: int, expected: int
    ) -> None:
        assert _cropping(patch).crops_per_patient == expected

    def test_data_per_epoch_lands_within_a_third_of_the_reference(self) -> None:
        """Exactly constant is impossible — visits are integers. Close is the goal."""
        reference = 124 * 192**3
        for patch in (192, 160, 128, 64):
            cropping = _cropping(patch)
            seen = 124 * cropping.crops_per_patient * patch**3
            assert 0.66 <= seen / reference <= 1.33

    def test_no_reference_means_one_visit(self) -> None:
        """The historical behaviour has to survive untouched."""
        assert _cropping(64, reference=None).crops_per_patient == 1


class TestRepeatWrapper:
    def test_length_multiplies_but_the_base_does_not(self) -> None:
        """Wrapping, not duplicating — a cached base stays cached once."""
        base = _Counting(10)
        wrapped = _RepeatedEpochDataset(base, 3)
        assert len(wrapped) == 30
        assert len(base) == 10

    def test_every_patient_is_visited_exactly_repeats_times(self) -> None:
        base = _Counting(10)
        wrapped = _RepeatedEpochDataset(base, 3)
        for i in range(len(wrapped)):
            wrapped[i]
        assert sorted(base.seen) == sorted(list(range(10)) * 3)

    def test_batch_semantics_are_untouched(self) -> None:
        """The reason this is index-level and not RandCropByPosNegLabeld's
        num_samples: that returns k crops per item, which pad_list_data_collate
        flattens, so one batch would hold batch_size * k patches — multiplying
        the exact allocation the memory guard prices."""
        wrapped = _RepeatedEpochDataset(_Counting(4), 5)
        assert all(not isinstance(wrapped[i], list) for i in range(len(wrapped)))


class TestRepeatEpoch:
    def test_applies_the_wrapper_when_a_reference_is_set(self) -> None:
        from types import SimpleNamespace

        base = _Counting(124)
        config = SimpleNamespace(cropping=_cropping(64))
        assert len(_repeat_epoch(base, config)) == 124 * 27

    def test_leaves_the_dataset_alone_without_a_reference(self) -> None:
        from types import SimpleNamespace

        base = _Counting(124)
        config = SimpleNamespace(cropping=_cropping(64, reference=None))
        assert _repeat_epoch(base, config) is base

    def test_a_stand_in_config_never_rescales_the_budget(self) -> None:
        """Only a validated CroppingConfig may multiply an epoch's length."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        base = _Counting(124)
        assert _repeat_epoch(base, MagicMock()) is base
        assert _repeat_epoch(base, SimpleNamespace(cropping=None)) is base
