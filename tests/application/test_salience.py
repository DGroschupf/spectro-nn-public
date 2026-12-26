"""Tests for gradient salience mapping (``spectro_nn.application.salience``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectro_nn.application.salience import (
    _crop_to_patch,
    _patch_bounds,
    run_salience,
)
from tests.conftest import TrainedRunFactory

_PATCH = 16


@pytest.fixture
def trained_run(
    tmp_path: Path, trained_run_factory: TrainedRunFactory
) -> dict[str, Path]:
    """A tiny UNet checkpoint + config on disk, ready for salience mapping."""
    return trained_run_factory(tmp_path, patch=_PATCH, lesion_map_key="lesion_map")


def _make_npz(path: Path, *, with_lesion: bool = False) -> None:
    rng = np.random.default_rng(0)
    vol = rng.random((24, 24, 24)).astype("float32")
    arrays = {"recon_noisy_act_conc": vol, "true_act_conc": vol}
    if with_lesion:
        lm = np.zeros((24, 24, 24), dtype="float32")
        lm[8:12, 8:12, 8:12] = 1.0  # a kidney blob (label 1)
        lm[14:16, 14:16, 14:16] = 3.0  # a lesion blob (label 3)
        arrays["lesion_map"] = lm
    np.savez(path, **arrays)


def test_single_npz_writes_salience_and_png(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    out = run_salience(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
    )
    npz_paths = [p for p in out if p.suffix == ".npz"]
    png_paths = [p for p in out if p.suffix == ".png"]
    assert len(npz_paths) == 1 and len(png_paths) == 1
    assert npz_paths[0].name == "sample_salience.npz"

    payload = np.load(npz_paths[0])
    assert payload["salience"].shape == (24, 24, 24)
    assert payload["salience_channels"].shape == (1, 24, 24, 24)
    assert "inference" in payload  # also_infer defaults on
    # Salience is non-negative and non-trivial for an untrained-but-live net.
    assert float(payload["salience"].min()) >= 0.0
    assert float(payload["salience"].max()) > 0.0
    assert png_paths[0].stat().st_size > 0


def test_no_png_no_infer(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    out = run_salience(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
        make_png=False,
        also_infer=False,
    )
    assert all(p.suffix == ".npz" for p in out)
    assert "inference" not in np.load(out[0])


def test_kidney_target_uses_lesion_map(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src, with_lesion=True)
    out = run_salience(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
        target="kidney",
        make_png=False,
    )
    payload = np.load(out[0])
    assert str(payload["salience_target"]) == "kidney"
    assert payload["salience"].max() > 0.0


def test_missing_lesion_map_errors(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src, with_lesion=False)  # no lesion_map array
    with pytest.raises(ValueError, match="lesion-map"):
        run_salience(
            config_path=trained_run["config"],
            checkpoint=trained_run["ckpt"],
            npz_input=src,
            output=trained_run["root"] / "out",
            device="cpu",
            target="lesion",
            make_png=False,
        )


def test_smoothgrad_runs(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    out = run_salience(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
        method="smoothgrad",
        samples=3,
        make_png=False,
    )
    assert np.load(out[0])["salience"].max() > 0.0


class TestZSliderPatchBounds:
    """``patch_geometry: z_slider`` puts MONAI's -1 sentinel in the patch size.

    ``CroppingConfig.resolved_patch_size`` returns ``(patch_size[0], -1, -1)``
    for such a run, and ``spectro salience`` crops with plain slicing rather
    than through MONAI, so the sentinel has to be honoured here too.
    """

    def test_a_negative_extent_takes_the_axis_in_full(self) -> None:
        """It produced an INVERTED slice, so the crop came out empty.

        For centre 102 in a 204-voxel axis: lo = clip(102 - (-1)//2, 0, 205)
        = 103, hi = 103 + (-1) = 102 -- slice(103, 102). `spectro salience`
        then handed the network a zero-extent volume, so the command was
        broken for every z_slider run.
        """
        assert _patch_bounds(center=102, size=-1, extent=204) == (0, 204)

    def test_the_crop_keeps_the_full_in_plane_field_of_view(self) -> None:
        x = torch.zeros(1, 2, 200, 204, 204)
        weight = np.zeros((200, 204, 204), dtype=np.float32)

        x_crop, w_crop, sl = _crop_to_patch(x, weight, (100, 102, 102), (160, -1, -1))

        assert tuple(x_crop.shape) == (1, 2, 160, 204, 204)
        assert w_crop.shape == (160, 204, 204)
        assert [(s.start, s.stop) for s in sl] == [(20, 180), (0, 204), (0, 204)]

    def test_a_cubic_patch_is_unchanged(self) -> None:
        x = torch.zeros(1, 2, 200, 204, 204)
        weight = np.zeros((200, 204, 204), dtype=np.float32)

        x_crop, _w, sl = _crop_to_patch(x, weight, (100, 102, 102), (160, 160, 160))

        assert tuple(x_crop.shape) == (1, 2, 160, 160, 160)
        assert [(s.start, s.stop) for s in sl] == [(20, 180), (22, 182), (22, 182)]
