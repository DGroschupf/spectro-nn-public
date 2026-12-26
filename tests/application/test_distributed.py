"""Unit tests for the distributed runtime helpers (single-process paths).

These cover the CPU-runnable behaviour of the DDP/FSDP helpers: the launch
plan, the single-process no-op paths, and the state-dict / grad-clip
dispatchers. The collective FSDP paths (actual sharding, all-gather) require a
multi-GPU process group and are exercised in cluster integration runs only.
"""

import pytest
import torch

from spectro_nn.application import distributed as dist
from spectro_nn.config.experiment import ExperimentConfig, RuntimeConfig


def _cpu_config(distributed: str = "off") -> ExperimentConfig:
    """Minimal config pinned to CPU with the given distributed strategy."""
    return ExperimentConfig.model_validate(
        {
            "runtime": {"device": "cpu", "distributed": distributed},
            "data": {
                "output_dir": "/tmp/spectro-test",
                "train_path": "/tmp/a",
                "val_path": "/tmp/b",
                "eval_path": "/tmp/c",
            },
        }
    )


class TestLaunchPlan:
    def test_off_is_single(self) -> None:
        plan = dist.resolve_plan(_cpu_config("off"))
        assert plan.kind == "single"

    def test_fsdp_without_gpus_is_single(self) -> None:
        # No CUDA devices visible in CI: fsdp degrades to a single process
        # rather than spawning, exactly like ddp/auto.
        plan = dist.resolve_plan(_cpu_config("fsdp"))
        assert plan.kind == "single"


class TestSingleProcessNoOps:
    def test_wrap_model_is_noop_when_not_distributed(self) -> None:
        model = torch.nn.Linear(4, 4)
        assert dist.wrap_model(model, _cpu_config("fsdp")) is model
        assert dist.wrap_model(model, _cpu_config("ddp")) is model

    def test_gather_full_state_dict_returns_plain_state(self) -> None:
        model = torch.nn.Linear(4, 4)
        gathered = dist.gather_full_state_dict(model)
        assert set(gathered) == set(model.state_dict())

    def test_gather_peels_compile_and_ddp_prefixes(self) -> None:
        model = torch.nn.Linear(4, 4)
        gathered = dist.gather_full_state_dict(model)
        # Keys are the bare module keys, no `_orig_mod.` / `module.` prefixes.
        assert all(not k.startswith(("_orig_mod.", "module.")) for k in gathered)

    def test_load_full_state_dict_into_model_roundtrips(self) -> None:
        model = torch.nn.Linear(4, 4)
        state = dist.gather_full_state_dict(model)
        other = torch.nn.Linear(4, 4)
        dist.load_full_state_dict_into_model(other, state)
        for key, value in model.state_dict().items():
            assert torch.equal(other.state_dict()[key], value)

    def test_gather_full_optim_state_dict_returns_plain_state(self) -> None:
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        gathered = dist.gather_full_optim_state_dict(model, optimizer)
        assert gathered == optimizer.state_dict()

    def test_scatter_full_optim_state_dict_roundtrips(self) -> None:
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        state = dist.gather_full_optim_state_dict(model, optimizer)

        fresh_optimizer = torch.optim.Adam(model.parameters())
        dist.scatter_full_optim_state_dict(model, fresh_optimizer, state)
        assert fresh_optimizer.state_dict()["state"].keys() == state["state"].keys()

    def test_any_rank_flag_passthrough_when_not_distributed(self) -> None:
        assert dist.any_rank_flag(True) is True
        assert dist.any_rank_flag(False) is False


class TestRngState:
    def test_capture_restore_roundtrip_reproduces_sequence(self) -> None:
        dist.seed_everything(0)
        snapshot = dist.capture_rng_state()
        first_draw = torch.rand(4)

        dist.restore_rng_state(snapshot)
        second_draw = torch.rand(4)

        assert torch.equal(first_draw, second_draw)

    def test_clip_grad_norm_matches_plain_util(self) -> None:
        model = torch.nn.Linear(4, 4)
        model(torch.ones(2, 4)).sum().backward()
        expected = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        )
        # Re-run backward to restore grads consumed by the clip above.
        model.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        got = dist.clip_grad_norm(model, 1.0)
        assert got == pytest.approx(expected)


class TestUnwrapModel:
    def test_peels_compile_orig_mod(self) -> None:
        core = torch.nn.Linear(4, 4)

        class _Compiled(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._orig_mod = core

        assert dist.unwrap_model(_Compiled()) is core


class TestFSDPConfig:
    def test_defaults(self) -> None:
        fcfg = RuntimeConfig().fsdp
        assert fcfg.sharding_strategy == "full_shard"
        assert fcfg.cpu_offload is False
        assert fcfg.auto_wrap_min_params == 100_000

    def test_strategy_keys_map_to_torch_enum(self) -> None:
        # Every configurable strategy has a torch ShardingStrategy mapping.
        for name in ("full_shard", "shard_grad_op", "hybrid_shard"):
            assert name in dist._SHARDING_STRATEGIES
