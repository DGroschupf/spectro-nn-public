"""Unit tests for model checkpoint I/O, including the resume-state bundle."""

from pathlib import Path

import pytest
import torch
from torch import nn

from spectro_nn.application import distributed as dist
from spectro_nn.io.model_io import (
    load_checkpoint,
    load_training_state,
    read_checkpoint_state_dict,
    save_checkpoint,
    save_state_dict,
    save_training_state,
)


class TestCheckpointRoundtrip:
    def test_save_and_load_checkpoint_roundtrips(self, tmp_path: Path) -> None:
        model = torch.nn.Linear(4, 4)
        save_checkpoint(model, tmp_path, "model")

        loaded = torch.nn.Linear(4, 4)
        load_checkpoint(loaded, tmp_path, "model")
        for key, value in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], value)

    def test_load_checkpoint_missing_raises(self, tmp_path: Path) -> None:
        model = torch.nn.Linear(4, 4)
        with pytest.raises(FileNotFoundError):
            load_checkpoint(model, tmp_path, "missing")

    def test_save_state_dict_writes_pt_file(self, tmp_path: Path) -> None:
        state = torch.nn.Linear(4, 4).state_dict()
        path = save_state_dict(state, tmp_path, "best_model")
        assert path == tmp_path / "best_model.pt"
        assert path.is_file()


class TestTrainingStateBundle:
    def _bundle(self) -> dict:
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None,
            "scaler": torch.amp.GradScaler(device="cpu", enabled=False).state_dict(),
            "epoch": 3,
            "best_prune_metric": 0.42,
            "patience_counter": 2,
            "epoch_losses": [1.0, 0.5, 0.25],
            "rng": {"python": (), "numpy": None, "torch": torch.get_rng_state()},
        }

    def test_save_and_load_roundtrips(self, tmp_path: Path) -> None:
        bundle = self._bundle()
        path = save_training_state(tmp_path, bundle)
        assert path == tmp_path / "latest.pt"

        loaded = load_training_state(tmp_path)
        assert loaded["epoch"] == bundle["epoch"]
        assert loaded["best_prune_metric"] == bundle["best_prune_metric"]
        assert loaded["patience_counter"] == bundle["patience_counter"]
        assert loaded["epoch_losses"] == bundle["epoch_losses"]
        for key, value in bundle["model"].items():
            assert torch.equal(loaded["model"][key], value)

    def test_save_is_atomic_no_leftover_tmp_file(self, tmp_path: Path) -> None:
        save_training_state(tmp_path, self._bundle())
        assert not (tmp_path / "latest.pt.tmp").exists()
        assert (tmp_path / "latest.pt").exists()

    def test_load_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_training_state(tmp_path)

    def test_custom_filename(self, tmp_path: Path) -> None:
        save_training_state(tmp_path, self._bundle(), filename="epoch_3")
        assert (tmp_path / "epoch_3.pt").exists()
        loaded = load_training_state(tmp_path, filename="epoch_3")
        assert loaded["epoch"] == 3


class TestReadCheckpointStateDict:
    """Split out of load_checkpoint for the sharded (FSDP) load path.

    A sharded module cannot take a plain ``load_state_dict``: every rank has
    to hand it the full state dict inside a FULL_STATE_DICT context via
    ``distributed.load_full_state_dict_into_model``, which needs the tensors
    rather than a loaded model.
    """

    def test_round_trips_the_saved_tensors(self, tmp_path: Path) -> None:
        model = nn.Linear(4, 3)
        save_state_dict(model.state_dict(), tmp_path, "best_model")

        state = read_checkpoint_state_dict(tmp_path, "best_model")

        assert set(state) == set(model.state_dict())
        for key, tensor in model.state_dict().items():
            assert torch.equal(state[key], tensor)

    def test_missing_checkpoint_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            read_checkpoint_state_dict(tmp_path, "nope")

    def test_load_checkpoint_still_loads_through_it(self, tmp_path: Path) -> None:
        source = nn.Linear(4, 3)
        save_state_dict(source.state_dict(), tmp_path, "best_model")
        target = nn.Linear(4, 3)

        load_checkpoint(target, tmp_path, "best_model")

        assert torch.equal(target.weight, source.weight)


class TestIsSharded:
    """Who runs rank-0 work: every rank under FSDP, rank 0 otherwise."""

    def test_a_plain_module_is_not_sharded(self) -> None:
        assert not dist.is_sharded(nn.Linear(2, 2))

    def test_a_compile_wrapper_does_not_hide_the_answer(self) -> None:
        class _Compiled(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self._orig_mod = inner

        assert not dist.is_sharded(_Compiled(nn.Linear(2, 2)))
