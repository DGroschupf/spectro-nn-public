"""Random transforms are seeded and independent across DataLoader workers.

Finding N2: MONAI ``Randomizable`` transforms keep their RNG in a class-level
``np.random.RandomState``. A plain ``torch.utils.data.DataLoader`` forks that
state unchanged into every worker, so all workers draw the same sequence of
crop centres, and nothing follows ``runtime.seed``. The trainer therefore
uses ``monai.data.DataLoader``; these tests pin the two properties that
matter — worker independence and seed determinism — on a real
``RandCropByPosNegLabeld`` pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.data.dataloader import DataLoader as MonaiDataLoader
from monai.transforms import Compose, RandCropByPosNegLabeld

from spectro_nn.application import distributed as dist_helpers


def _pipeline(patch: int = 8) -> Compose:
    return Compose(
        [
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=(patch, patch, patch),
                pos=1.0,
                neg=0.0,
                num_samples=1,
            )
        ]
    )


def _dataset(n_items: int) -> MonaiDataset:
    """``n_items`` *identical* volumes: any crop difference is the RNG's doing."""
    volume = np.arange(64**3, dtype=np.float32).reshape(1, 64, 64, 64)
    label = np.ones((1, 64, 64, 64), dtype=np.uint8)
    return MonaiDataset(
        data=[{"image": volume.copy(), "label": label.copy()} for _ in range(n_items)],
        transform=_pipeline(),
    )


def _crop_origins(loader: MonaiDataLoader) -> list[float]:
    """First voxel of every crop — a proxy for the sampled crop centre."""
    return [float(batch["image"][0].reshape(-1)[0]) for batch in loader]


def test_workers_draw_independent_crops() -> None:
    """Two forked workers cropping identical items must not agree."""
    dist_helpers.seed_everything(0)
    loader = MonaiDataLoader(
        _dataset(8), batch_size=1, num_workers=2, shuffle=False, persistent_workers=True
    )
    origins = _crop_origins(loader)
    even, odd = origins[0::2], origins[1::2]  # worker 0 / worker 1 (round robin)
    assert even != odd, "both workers produced the same crop sequence"
    assert len(set(origins)) > 1


def test_same_seed_gives_same_crops_across_runs() -> None:
    def run() -> list[float]:
        dist_helpers.seed_everything(1234)
        loader = MonaiDataLoader(
            _dataset(6), batch_size=1, num_workers=0, shuffle=False
        )
        return _crop_origins(loader)

    assert run() == run()


def test_different_seeds_give_different_crops() -> None:
    def run(seed: int) -> list[float]:
        dist_helpers.seed_everything(seed)
        loader = MonaiDataLoader(
            _dataset(6), batch_size=1, num_workers=0, shuffle=False
        )
        return _crop_origins(loader)

    assert run(1) != run(2)


@pytest.mark.parametrize("workers", [0, 2])
def test_trainer_loader_carries_monai_worker_init(workers: int) -> None:
    """The trainer's loader is MONAI's, i.e. it re-seeds transforms per worker.

    ``dataloader_worker_init`` wraps MONAI's ``worker_init_fn`` (it only adds
    SIGINT immunity; ``tests/application/test_worker_runtime.py`` pins that it
    still calls MONAI's seeding).
    """
    from spectro_nn.application.trainer import _iter_training_batches
    from spectro_nn.application.worker_runtime import dataloader_worker_init

    loader, has_batches = _iter_training_batches(
        _dataset(4), batch_size=1, num_workers=workers, pin_memory=False
    )
    assert has_batches
    assert isinstance(loader, MonaiDataLoader)
    assert loader.worker_init_fn is dataloader_worker_init
    assert isinstance(next(iter(loader))["image"], torch.Tensor)
