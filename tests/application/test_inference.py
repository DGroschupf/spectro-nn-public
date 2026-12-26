"""Tests for pure inference (``spectro_nn.application.inference``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from spectro_nn.application.inference import (
    _renorm_to_input_counts,
    _stack_inputs,
    run_inference,
)
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.networks.factory import build_model
from tests.conftest import TrainedRunFactory

_PATCH = 16


def _renorm_config(**eval_kw: object) -> ExperimentConfig:
    """Minimal config exercising the count-renorm knobs."""
    cfg = {
        "data": {
            "train_path": ".",
            "val_path": ".",
            "eval_path": ".",
            "output_dir": ".",
            "model_input_keys": ["recon_noisy_act_conc"],
            "body_mask_key": "segmentation_body",
        },
        "model": {"name": "unet", "in_channels": 1, "out_channels": 1},
        "evaluation": {"renormalize_to_input_counts": True, **eval_kw},
    }
    return ExperimentConfig.model_validate(cfg)


def test_renorm_global_scales_whole_volume() -> None:
    pred = np.ones((4, 4, 4), dtype=np.float32)
    ref = np.full((4, 4, 4), 2.0, dtype=np.float32)
    out = _renorm_to_input_counts(pred, ref, None, _renorm_config())
    # Whole-volume factor = sum(ref)/sum(pred) = 2.0 everywhere.
    assert np.allclose(out, 2.0)


def test_renorm_in_scope_matches_body_and_leaves_outside() -> None:
    pred = np.ones((6, 6, 6), dtype=np.float32)
    ref = np.ones((6, 6, 6), dtype=np.float32)
    body = np.zeros((6, 6, 6), dtype=np.float32)
    body[1:5, 1:5, 1:5] = 1.0  # interior block, no border voxels
    ref[body > 0] = 3.0  # body factor = 3.0

    cfg = _renorm_config(
        renorm_apply_in_scope=True,
        renorm_feather_voxels=0.0,
        renorm_factor_bounds=(0.0, 100.0),
    )
    out = _renorm_to_input_counts(pred, ref, body, cfg)

    m = body > 0
    # In-body activity now equals the input's; out-of-body untouched.
    assert np.isclose(out[m].sum(), ref[m].sum())
    assert np.allclose(out[~m], 1.0)


def test_renorm_feather_tapers_factor_outside() -> None:
    pred = np.ones((12, 12, 12), dtype=np.float32)
    ref = np.ones((12, 12, 12), dtype=np.float32)
    body = np.zeros((12, 12, 12), dtype=np.float32)
    body[2:10, 2:10, 2:10] = 1.0
    ref[body > 0] = 3.0

    cfg = _renorm_config(
        renorm_apply_in_scope=True,
        renorm_feather_voxels=3.0,
        renorm_factor_bounds=(0.0, 100.0),
    )
    out = _renorm_to_input_counts(pred, ref, body, cfg)

    assert np.allclose(out[body > 0], 3.0)  # full factor inside
    assert np.isclose(out[0, 0, 0], 1.0)  # far corner: back to 1.0
    # A voxel one step outside the body sits in the taper band: between 1 and 3.
    assert 1.0 < out[1, 6, 6] < 3.0


def test_renorm_zero_outside_fades_values() -> None:
    pred = np.ones((12, 12, 12), dtype=np.float32)
    ref = np.ones((12, 12, 12), dtype=np.float32)
    body = np.zeros((12, 12, 12), dtype=np.float32)
    body[2:10, 2:10, 2:10] = 1.0
    ref[body > 0] = 2.0

    cfg = _renorm_config(
        renorm_apply_in_scope=True,
        renorm_feather_voxels=3.0,
        renorm_zero_outside=True,
    )
    out = _renorm_to_input_counts(pred, ref, body, cfg)

    assert np.allclose(out[body > 0], 2.0)  # body preserved
    assert np.isclose(out[0, 0, 0], 0.0)  # beyond band -> zeroed


def test_renorm_factor_out_of_bounds_skipped() -> None:
    pred = np.ones((4, 4, 4), dtype=np.float32)
    ref = np.full((4, 4, 4), 10.0, dtype=np.float32)  # factor 10 >> hi
    out = _renorm_to_input_counts(pred, ref, None, _renorm_config())
    assert np.allclose(out, 1.0)  # rescale refused, pred unchanged


def _mask_config(zero_outside_body: bool) -> ExperimentConfig:
    """Minimal config toggling the outside-body input masking."""
    cfg = {
        "data": {
            "train_path": ".",
            "val_path": ".",
            "eval_path": ".",
            "output_dir": ".",
            "model_input_keys": ["recon_noisy_act_conc"],
            "body_mask_key": "segmentation_body",
        },
        "model": {"name": "unet", "in_channels": 1, "out_channels": 1},
        "input_normalization": {
            "method": "none",
            "zero_outside_body": zero_outside_body,
        },
    }
    return ExperimentConfig.model_validate(cfg)


def test_stack_inputs_zeroes_outside_body_when_enabled() -> None:
    arrays = {"recon_noisy_act_conc": np.full((4, 4, 4), 3.0, dtype=np.float32)}
    body = np.zeros((4, 4, 4), dtype=np.float32)
    body[1:3, 1:3, 1:3] = 1.0

    x = _stack_inputs(
        arrays,
        ["recon_noisy_act_conc"],
        {},
        _mask_config(zero_outside_body=True),
        body_mask=body,
    )

    out = x.numpy()[0, 0]
    assert np.allclose(out[body > 0], 3.0)
    assert np.allclose(out[body == 0], 0.0)


def test_stack_inputs_keeps_outside_body_when_disabled() -> None:
    arrays = {"recon_noisy_act_conc": np.full((4, 4, 4), 3.0, dtype=np.float32)}
    body = np.zeros((4, 4, 4), dtype=np.float32)

    x = _stack_inputs(
        arrays,
        ["recon_noisy_act_conc"],
        {},
        _mask_config(zero_outside_body=False),
        body_mask=body,
    )

    assert np.allclose(x.numpy(), 3.0)


def test_stack_inputs_without_body_mask_refuses() -> None:
    """A body-masked model must never be served an unmasked volume.

    This used to warn and feed the unmasked input, which produced predictions
    that looked plausible but were computed off-distribution.
    """
    arrays = {"recon_noisy_act_conc": np.full((4, 4, 4), 3.0, dtype=np.float32)}

    with pytest.raises(ValueError, match="zero_outside_body"):
        _stack_inputs(
            arrays,
            ["recon_noisy_act_conc"],
            {},
            _mask_config(zero_outside_body=True),
            body_mask=None,
        )


def test_stack_inputs_applies_ct_clamp_like_training() -> None:
    """The CT channel must get the same (HU - min) / range clamp as training.

    Regression test: inference used to skip the clamp entirely for the CT key
    (it is deliberately absent from the percentile stats), feeding raw Hounsfield
    units on a channel the network expects in [0, 1].
    """
    from spectro_nn.config.experiment import ExperimentConfig

    cfg = ExperimentConfig.model_validate(
        {
            "data": {
                "train_path": ".",
                "val_path": ".",
                "eval_path": ".",
                "output_dir": ".",
                "model_input_keys": ["recon_act_conc", "rho_map"],
            },
            "model": {"name": "unet", "in_channels": 2, "out_channels": 1},
            "input_normalization": {
                "method": "global_percentile",
                "ct": {
                    "enabled": True,
                    "key": "rho_map",
                    "min_val": -1000.0,
                    "max_val": 2000.0,
                },
            },
        }
    )

    hu = np.array([-1000.0, -500.0, 0.0, 1000.0, 2000.0], dtype=np.float32)
    arrays = {
        "recon_act_conc": np.full((1, 1, 5), 2.0, dtype=np.float32),
        "rho_map": hu.reshape(1, 1, 5),
    }

    x = _stack_inputs(
        arrays, ["recon_act_conc", "rho_map"], {"recon_act_conc": 4.0}, cfg
    )

    assert np.allclose(x.numpy()[0, 0], 0.5)  # percentile-normalized channel
    assert np.allclose(x.numpy()[0, 1].ravel(), (hu + 1000.0) / 3000.0)


@pytest.mark.parametrize("zero_outside_body", [False, True])
def test_stack_inputs_matches_eval_pipeline(
    tmp_path: Path, zero_outside_body: bool
) -> None:
    """``spectro infer`` must feed the network exactly what evaluation feeds it.

    Runs one NPZ through ``build_eval_transforms`` (the evaluator's path) and
    through ``_stack_inputs`` (the infer / salience path) and requires the model
    input tensors to be bit-identical. Any future divergence in normalization,
    CT clamping, masking or channel assembly fails here.
    """
    from spectro_nn.core.data.transforms import (
        BODY_MASK_KEY,
        INPUT_KEY,
        SEG_KEY,
        TARGET_KEY,
        build_eval_transforms,
    )

    rng = np.random.default_rng(0)
    shape = (6, 6, 6)
    recon = rng.uniform(0.0, 40.0, shape).astype(np.float32)
    rho = rng.uniform(-1000.0, 2000.0, shape).astype(np.float32)
    body = np.zeros(shape, dtype=np.float32)
    body[1:5, 1:5, 1:5] = 1.0

    npz = tmp_path / "case.npz"
    np.savez(
        npz,
        recon_act_conc=recon,
        rho_map=rho,
        true_act_conc=rng.uniform(0.0, 40.0, shape).astype(np.float32),
        segmentation=np.ones(shape, dtype=np.float32),
        segmentation_body=body,
    )

    keys = ["recon_act_conc", "rho_map"]
    stats = {"recon_act_conc": 12.5, "target": 12.5}
    ct = {"enabled": True, "key": "rho_map", "min_val": -1000.0, "max_val": 2000.0}

    eval_pipeline = build_eval_transforms(
        model_input_keys=keys,
        normalization_method="global_percentile",
        percentile_stats=stats,
        clip_to_unit_range=False,
        zero_outside_body=zero_outside_body,
        npz_key_map={
            TARGET_KEY: "true_act_conc",
            SEG_KEY: "segmentation",
            BODY_MASK_KEY: "segmentation_body",
        },
        ct_normalization_key=ct["key"],
        ct_normalization_min=ct["min_val"],
        ct_normalization_max=ct["max_val"],
    )
    sample = dict.fromkeys([*keys, TARGET_KEY, SEG_KEY, BODY_MASK_KEY], str(npz))
    expected = torch.as_tensor(eval_pipeline(sample)[INPUT_KEY]).float()

    cfg = ExperimentConfig.model_validate(
        {
            "data": {
                "train_path": ".",
                "val_path": ".",
                "eval_path": ".",
                "output_dir": ".",
                "model_input_keys": keys,
            },
            "model": {"name": "unet", "in_channels": 2, "out_channels": 1},
            "input_normalization": {
                "method": "global_percentile",
                "zero_outside_body": zero_outside_body,
                "ct": ct,
            },
        }
    )
    actual = _stack_inputs(
        {"recon_act_conc": recon, "rho_map": rho},
        keys,
        stats,
        cfg,
        body_mask=body,
    )

    assert actual.shape == (1, *expected.shape)
    assert torch.equal(actual[0], expected)


@pytest.fixture
def trained_run(
    tmp_path: Path, trained_run_factory: TrainedRunFactory
) -> dict[str, Path]:
    """A tiny UNet checkpoint + config on disk, ready for inference."""
    return trained_run_factory(
        tmp_path,
        patch=_PATCH,
        evaluation={"use_shifted_window_inference": False, "inference_overlap": 0.25},
    )


def _make_npz(path: Path) -> None:
    vol = np.random.rand(24, 24, 24).astype("float32")
    np.savez(path, recon_noisy_act_conc=vol, true_act_conc=vol)


def test_single_npz_writes_pred(trained_run: dict[str, Path]) -> None:
    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    out = run_inference(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
    )
    assert len(out) == 1
    assert out[0].name == "sample_pred.npz"
    payload = np.load(out[0])
    assert "inference" in payload
    assert payload["inference"].shape == (24, 24, 24)


def test_folder_npz_writes_one_per_file(trained_run: dict[str, Path]) -> None:
    folder = trained_run["root"] / "preds"
    folder.mkdir()
    for i in range(3):
        _make_npz(folder / f"s{i}.npz")
    out = run_inference(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=folder,
        output=trained_run["root"] / "out",
        device="cpu",
    )
    assert len(out) == 3
    assert all(p.name.endswith("_pred.npz") for p in out)


def test_nifti_map_writes_nifti(trained_run: dict[str, Path]) -> None:
    import nibabel as nib

    spect = trained_run["root"] / "spect.nii.gz"
    vol = np.random.rand(24, 24, 24).astype("float32")
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(spect))
    out = run_inference(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        nifti_map=[f"recon_noisy_act_conc={spect}"],
        output=trained_run["root"] / "pred.nii.gz",
        device="cpu",
    )
    assert out[0].exists()
    assert out[0].name == "pred.nii.gz"


def test_count_renorm_matches_input_total(trained_run: dict[str, Path]) -> None:
    """With renormalize_to_input_counts, the prediction total equals the input."""
    import yaml

    cfg = yaml.safe_load(trained_run["config"].read_text())
    cfg["evaluation"]["renormalize_to_input_counts"] = True
    cfg["evaluation"]["renorm_count_scope"] = "volume"
    # Untrained net -> arbitrary prediction scale; widen bounds so the
    # count-matching math is exercised rather than rejected as "broken".
    cfg["evaluation"]["renorm_factor_bounds"] = [0.0, 1e9]
    trained_run["config"].write_text(yaml.safe_dump(cfg))

    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    out = run_inference(
        config_path=trained_run["config"],
        checkpoint=trained_run["ckpt"],
        npz_input=src,
        output=trained_run["root"] / "out",
        device="cpu",
    )
    payload = np.load(out[0])
    input_total = float(payload["recon_noisy_act_conc"].sum())
    pred_total = float(payload["inference"].sum())
    assert pred_total == pytest.approx(input_total, rel=1e-4)


def test_requires_exactly_one_input(trained_run: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        run_inference(
            config_path=trained_run["config"],
            checkpoint=trained_run["ckpt"],
            output=trained_run["root"] / "out",
            device="cpu",
        )


def test_missing_run_and_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--run"):
        run_inference(npz_input=tmp_path / "x.npz", output=tmp_path, device="cpu")


def test_normalization_method_without_stats_raises(
    trained_run: dict[str, Path],
) -> None:
    """method != none but no stats loaded -> hard fail, not silent passthrough."""
    cfg = yaml.safe_load(trained_run["config"].read_text())
    cfg["input_normalization"]["method"] = "global_percentile"
    norm_cfg = trained_run["root"] / "config_norm.yaml"
    norm_cfg.write_text(yaml.safe_dump(cfg))

    src = trained_run["root"] / "sample.npz"
    _make_npz(src)
    # config_path mode has no run dir, so stats can never be loaded.
    with pytest.raises(ValueError, match="no normalization stats"):
        run_inference(
            config_path=norm_cfg,
            checkpoint=trained_run["ckpt"],
            npz_input=src,
            output=trained_run["root"] / "out",
            device="cpu",
        )


def test_normalization_with_stats_from_run_dir(tmp_path: Path) -> None:
    """A run dir carrying stats normalizes without error (guard passes)."""
    cfg = {
        "data": {
            "train_path": str(tmp_path),
            "val_path": str(tmp_path),
            "eval_path": str(tmp_path),
            "output_dir": str(tmp_path),
            "model_input_keys": ["recon_noisy_act_conc"],
        },
        "model": {
            "name": "unet",
            "in_channels": 1,
            "out_channels": 1,
            "num_filters": 8,
            "num_blocks": 2,
        },
        "training": {"patch_size": _PATCH},
        "cropping": {"enabled": True, "patch_size": [_PATCH, _PATCH, _PATCH]},
        "input_normalization": {
            "method": "global_percentile",
            "clip_to_unit_range": False,
        },
        "evaluation": {
            "use_shifted_window_inference": False,
            "inference_overlap": 0.25,
        },
    }
    config = ExperimentConfig.model_validate(cfg)

    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    (run_dir / "normalization_stats.yaml").write_text(
        yaml.safe_dump({"stats": {"recon_noisy_act_conc": 2.0, "target": 3.0}})
    )
    net = build_model(config.model, _PATCH)
    torch.save(net.state_dict(), ckpt_dir / "best_model.pt")

    src = tmp_path / "sample.npz"
    _make_npz(src)
    out = run_inference(
        run_dir=run_dir,
        npz_input=src,
        output=tmp_path / "out",
        device="cpu",
    )
    assert len(out) == 1
    payload = np.load(out[0])
    # global_percentile -> output denormalized by stats['target'].
    assert bool(payload["inference_denormalized"]) is True
    assert float(payload["inference_target_scale"]) == 3.0
