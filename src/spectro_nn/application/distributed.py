"""Distributed data-parallel (DDP) runtime for training.

This module is the single source of truth for multi-process training. It
supports three launch modes, selected automatically from ``runtime.distributed``
and the process environment:

* **single** — one process, one device. Identical to the historical behaviour;
  every helper here degrades to a no-op so the non-distributed path is
  unchanged.
* **env** — the process was started by an external launcher that already set the
  rendezvous environment. Both ``torchrun`` (``RANK``/``LOCAL_RANK``/
  ``WORLD_SIZE``/``MASTER_ADDR``/``MASTER_PORT``) and SLURM ``srun``
  (``SLURM_PROCID``/``SLURM_LOCALID``/``SLURM_NTASKS``/``SLURM_NODELIST``) are
  understood; this is the multi-node path.
* **spawn** — no launcher, but several local GPUs are visible. One worker per
  GPU is started with :func:`torch.multiprocessing.spawn`, so a plain
  ``spectro train`` transparently uses every local GPU without ``torchrun``.

Backends: NCCL for CUDA, Gloo for CPU (multi-process CPU training). The backend
is chosen from the resolved device unless ``runtime.ddp_backend`` overrides it.

The active context is process-global (:func:`get_context`) so the deep training
call stack can query rank/device without threading a handle through every
signature. Outside a distributed run the global default reports
``enabled=False``, ``world_size=1``, ``is_main_process()=True``.
"""

from __future__ import annotations

import functools
import logging
import os
import random
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    CPUOffload,
    FullOptimStateDictConfig,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP  # noqa: N817
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: N817

from spectro_nn.config.experiment import ExperimentConfig

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Default rendezvous port for the spawn / single-node path when the environment
# does not pin one. Overridable via ``MASTER_PORT``.
_DEFAULT_MASTER_PORT = 29500


@dataclass(frozen=True)
class DistContext:
    """Immutable snapshot of this process' place in the distributed job."""

    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str

    @property
    def is_main(self) -> bool:
        """True on the single rank that owns disk writes and tracking."""
        return self.rank == 0


def _single_process_context(config: ExperimentConfig | None) -> DistContext:
    """The default context used whenever DDP is not active."""
    device = torch.device(config.runtime.device if config is not None else "cpu")
    return DistContext(
        enabled=False,
        rank=0,
        local_rank=0,
        world_size=1,
        device=device,
        backend="none",
    )


_CTX: DistContext | None = None


def get_context() -> DistContext:
    """Return the active :class:`DistContext`, or a single-process default."""
    if _CTX is None:
        return _single_process_context(None)
    return _CTX


def is_main_process() -> bool:
    """True on rank 0 (always true when not distributed)."""
    return get_context().is_main


def barrier() -> None:
    """Synchronise all ranks; no-op when not distributed."""
    ctx = get_context()
    if not ctx.enabled:
        return
    if ctx.backend == "nccl":
        # device_ids silences the NCCL "no device id" warning and pins the
        # barrier collective to this rank's GPU.
        dist.barrier(device_ids=[ctx.local_rank])
    else:
        dist.barrier()


def all_reduce_mean(value: float) -> float:
    """Average a scalar across all ranks; returns ``value`` when not distributed.

    Used to keep loss-driven control flow (LR schedulers, early-stopping
    fallbacks) identical on every rank even though each rank sees a different
    data shard.
    """
    ctx = get_context()
    if not ctx.enabled:
        return value
    # NCCL collectives must run on CUDA tensors; Gloo runs on CPU.
    reduce_device = ctx.device if ctx.backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor([value], dtype=torch.float64, device=reduce_device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / ctx.world_size)


def any_rank_flag(flag: bool) -> bool:
    """OR a boolean across all ranks; returns ``flag`` when not distributed.

    A SLURM pre-kill signal typically reaches only the rank(s) whose process
    it was sent to, so a shutdown request must be OR'd across ranks before any
    rank acts on it — otherwise ranks could disagree and one hangs waiting on
    a collective the others already skipped.
    """
    ctx = get_context()
    if not ctx.enabled:
        return flag
    reduce_device = ctx.device if ctx.backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor(
        [1.0 if flag else 0.0], dtype=torch.float64, device=reduce_device
    )
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item() > 0.5


def broadcast_from_main(value: float) -> float:
    """Broadcast a scalar from rank 0; returns ``value`` when not distributed.

    Validation runs on rank 0 only (one full-volume inference per case is
    too dear to repeat on every replica), but the early-stopping and
    best-checkpoint decisions it drives must be identical on every rank.
    """
    ctx = get_context()
    if not ctx.enabled:
        return value
    reduce_device = ctx.device if ctx.backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor([value], dtype=torch.float64, device=reduce_device)
    dist.broadcast(tensor, src=0)
    return float(tensor.item())


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Peel DDP and ``torch.compile`` wrappers to reach the core module.

    Evaluation, checkpointing, and image logging must operate on the plain
    module: DDP (``.module``) adds gradient-sync bookkeeping unwanted at
    inference, and ``torch.compile`` (``._orig_mod``) prefixes ``state_dict``
    keys. The two can nest in either order, so peel repeatedly.

    FSDP is deliberately *not* peeled: an FSDP module's parameters are sharded,
    and only its own ``forward`` all-gathers them just-in-time. Peeling to
    ``.module`` would leave a module whose weights are incomplete on every rank,
    so evaluation must run through the FSDP wrapper. Full-weight state dicts are
    gathered separately via :func:`gather_full_state_dict`.
    """
    seen: set[int] = set()
    current = model
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, FSDP):
            break
        if isinstance(current, DDP):
            current = current.module
            continue
        orig = getattr(current, "_orig_mod", None)
        if isinstance(orig, torch.nn.Module):
            current = orig
            continue
        break
    return current


def is_sharded(model: torch.nn.Module) -> bool:
    """True when ``model``'s forward and state-dict ops are FSDP collectives.

    Under FSDP the parameters live sharded across ranks and only the wrapper's
    own ``forward`` all-gathers them, so *every* rank has to enter it together.
    Anything the trainer runs on rank 0 alone — validation, image logging,
    finalisation, post-training evaluation — must therefore be entered by all
    ranks under FSDP and by rank 0 only otherwise, where ``unwrap_model`` has
    already peeled DDP and the module is purely local.

    Callers use this to choose *who runs the work*; who writes the artifacts
    stays ``is_main_process``.
    """
    return isinstance(_peel_compile(model), FSDP)


def _peel_compile(model: torch.nn.Module) -> torch.nn.Module:
    """Peel only the ``torch.compile`` wrapper, leaving DDP/FSDP in place."""
    orig = getattr(model, "_orig_mod", None)
    return orig if isinstance(orig, torch.nn.Module) else model


def wrap_ddp(
    model: torch.nn.Module,
    find_unused_parameters: bool = False,
) -> torch.nn.Module:
    """Wrap ``model`` in :class:`DistributedDataParallel` when distributed.

    Returns the model unchanged in the single-process path. DDP broadcasts
    rank-0 parameters and buffers at construction, so replicas start identical
    regardless of per-rank seeding.
    """
    ctx = get_context()
    if not ctx.enabled:
        return model
    device_ids = [ctx.local_rank] if ctx.backend == "nccl" else None
    output_device = ctx.local_rank if ctx.backend == "nccl" else None
    return DDP(
        model,
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
    )


_SHARDING_STRATEGIES = {
    "full_shard": ShardingStrategy.FULL_SHARD,
    "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
    "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
}


def wrap_fsdp(model: torch.nn.Module, config: ExperimentConfig) -> torch.nn.Module:
    """Wrap ``model`` in :class:`FullyShardedDataParallel` per ``runtime.fsdp``.

    Returns the model unchanged in the single-process path. FSDP shards the
    module's parameters/gradients/optimizer state across ranks, so the optimizer
    must be built from the wrapped model's parameters (as in DDP). Rank-0 weights
    are broadcast on construction, so replicas start identical.
    """
    ctx = get_context()
    if not ctx.enabled:
        return model
    fcfg = config.runtime.fsdp

    mixed_precision = None
    if fcfg.mixed_precision:
        dtype = (
            torch.bfloat16 if config.training.amp_dtype == "bfloat16" else torch.float16
        )
        mixed_precision = MixedPrecision(
            param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype
        )

    auto_wrap_policy = None
    if fcfg.auto_wrap_min_params > 0:
        auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy,
            min_num_params=fcfg.auto_wrap_min_params,
        )

    logger.info(
        "Wrapping model in FSDP: strategy=%s cpu_offload=%s mixed_precision=%s "
        "auto_wrap_min_params=%d",
        fcfg.sharding_strategy,
        fcfg.cpu_offload,
        fcfg.mixed_precision,
        fcfg.auto_wrap_min_params,
    )
    return FSDP(
        model,
        sharding_strategy=_SHARDING_STRATEGIES[fcfg.sharding_strategy],
        cpu_offload=CPUOffload(offload_params=fcfg.cpu_offload),
        mixed_precision=mixed_precision,
        auto_wrap_policy=auto_wrap_policy,
        limit_all_gathers=fcfg.limit_all_gathers,
        device_id=ctx.device,
        # Keep the original (unflattened) parameter structure so the optimizer,
        # gradient clipping, and torch.compile see per-tensor params.
        use_orig_params=True,
    )


def wrap_model(model: torch.nn.Module, config: ExperimentConfig) -> torch.nn.Module:
    """Wrap ``model`` for the configured distributed strategy (DDP or FSDP).

    No-op in the single-process path. FSDP is selected only for
    ``runtime.distributed == "fsdp"`` and requires CUDA/NCCL; on any other
    backend it falls back to DDP with a warning (Gloo/CPU cannot shard).
    """
    ctx = get_context()
    if not ctx.enabled:
        return model
    if config.runtime.distributed == "fsdp":
        if ctx.backend != "nccl":
            logger.warning(
                "runtime.distributed=fsdp requires CUDA/NCCL (backend=%s); "
                "falling back to DDP",
                ctx.backend,
            )
        else:
            _warn_fsdp_is_unverified(ctx)
            return wrap_fsdp(model, config)
    return wrap_ddp(
        model,
        find_unused_parameters=config.runtime.ddp_find_unused_parameters,
    )


def _warn_fsdp_is_unverified(ctx: DistContext) -> None:
    """Announce, loudly and once per run, that this is the FSDP path.

    Rank-0-only validation, finalisation and post-training evaluation used to
    strand rank 0 inside an FSDP collective while the other ranks moved on,
    hanging every multi-GPU FSDP job at the first epoch boundary until the
    NCCL timeout. Those three sites now let every rank enter the collective
    (see ``is_sharded``), but that restructure has only been verified by
    reading — no GPU was available when it was written.

    So say so at startup rather than at hour seven of a seven-day allocation:
    an FSDP run should be a deliberate test, and the first one wants a human
    watching the first epoch boundary. DDP is unaffected and remains the
    default.
    """
    if ctx.rank != 0:
        return
    logger.warning(
        "runtime.distributed=fsdp on %d ranks. The FSDP collective/rank-0 "
        "ordering fix has NOT been verified on real hardware — watch the "
        "first epoch boundary: a hang there is this path, and DDP "
        "(runtime.distributed=auto) is the tested alternative.",
        ctx.world_size,
    )


def clip_grad_norm(model: torch.nn.Module, max_norm: float) -> float:
    """Clip gradients and return the (global) total norm.

    FSDP shards gradients across ranks, so ``torch.nn.utils.clip_grad_norm_``
    would see only this rank's shard and compute a wrong per-shard norm. FSDP's
    own ``clip_grad_norm_`` all-reduces the norm across ranks for a correct
    global clip. DDP replicates full gradients on every rank, so the plain util
    is already correct there.
    """
    core = _peel_compile(model)
    if isinstance(core, FSDP):
        return float(core.clip_grad_norm_(max_norm))
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm))


def gather_full_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return the full (unsharded) model state dict, materialised on rank 0.

    For FSDP this is a **collective**: every rank must call it together so the
    sharded parameters can be all-gathered. The full dict is offloaded to CPU
    and returned only on rank 0 (other ranks get an empty dict); callers must
    invoke this on all ranks and guard the disk write on rank 0. For DDP /
    single-process the plain state dict is returned on every rank.
    """
    core = _peel_compile(model)
    if isinstance(core, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(core, StateDictType.FULL_STATE_DICT, save_policy):
            return core.state_dict()
    return unwrap_model(model).state_dict()


def load_full_state_dict_into_model(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor]
) -> None:
    """Load a full (unsharded) model state dict, resuming training.

    Companion load-side of :func:`gather_full_state_dict`. For FSDP this must
    run under the same ``FULL_STATE_DICT`` context so the module re-shards the
    incoming full weights onto this rank; every rank must call it with the
    same (already fully materialised) ``state_dict`` — read from a shared
    checkpoint file, not broadcast, so ``rank0_only`` does not apply here.
    """
    core = _peel_compile(model)
    if isinstance(core, FSDP):
        load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(core, StateDictType.FULL_STATE_DICT, load_policy):
            core.load_state_dict(state_dict)
    else:
        unwrap_model(model).load_state_dict(state_dict)


def gather_full_optim_state_dict(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Return the full (unsharded) optimizer state dict, materialised on rank 0.

    FSDP shards optimizer state alongside parameters, so a plain
    ``optimizer.state_dict()`` under FSDP would only capture this rank's
    shard. Like :func:`gather_full_state_dict`, this is a **collective** —
    every rank must call it together; only rank 0 gets the full dict back.
    """
    core = _peel_compile(model)
    if isinstance(core, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(
            core, StateDictType.FULL_STATE_DICT, save_policy, optim_policy
        ):
            return FSDP.optim_state_dict(core, optimizer)
    return optimizer.state_dict()


def scatter_full_optim_state_dict(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    full_state_dict: dict[str, Any],
) -> None:
    """Load a full optimizer state dict, re-sharding it onto this rank.

    Load-side companion to :func:`gather_full_optim_state_dict`. ``full_state_dict``
    must already be fully materialised on every rank (read from a shared
    checkpoint file), so this does not broadcast — it only reshapes the full
    dict into this rank's FSDP shard before handing it to the optimizer.
    """
    core = _peel_compile(model)
    if isinstance(core, FSDP):
        load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        optim_load_policy = FullOptimStateDictConfig(
            offload_to_cpu=True, rank0_only=False
        )
        with FSDP.state_dict_type(
            core, StateDictType.FULL_STATE_DICT, load_policy, optim_load_policy
        ):
            sharded = FSDP.optim_state_dict_to_load(core, optimizer, full_state_dict)
        optimizer.load_state_dict(sharded)
    else:
        optimizer.load_state_dict(full_state_dict)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and Torch RNGs for this process."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    """Snapshot Python/NumPy/Torch RNG state for this process, for resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state captured by :func:`capture_rng_state`.

    Resuming this way (rather than reseeding) keeps the data-shuffling
    sequence continuing from where it left off instead of restarting.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


# ---------------------------------------------------------------------------
# Environment resolution
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _launcher_world_size() -> int:
    """World size implied by an external launcher's env, else 1.

    Prefers torchrun's ``WORLD_SIZE``; falls back to SLURM's ``SLURM_NTASKS``.
    """
    if "WORLD_SIZE" in os.environ:
        return _env_int("WORLD_SIZE", 1)
    return _env_int("SLURM_NTASKS", 1)


def _resolve_slurm_master_addr() -> str:
    """First hostname of the SLURM allocation, for the DDP rendezvous."""
    nodelist = os.environ.get("SLURM_NODELIST") or os.environ.get(
        "SLURM_JOB_NODELIST", ""
    )
    if not nodelist:
        return "127.0.0.1"
    try:
        hosts = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodelist],
            text=True,
        ).split()
        if hosts:
            return hosts[0]
    except (OSError, subprocess.SubprocessError):
        logger.warning(
            "Could not resolve MASTER_ADDR from SLURM_NODELIST=%s; "
            "falling back to 127.0.0.1",
            nodelist,
        )
    return "127.0.0.1"


def _populate_env_from_slurm() -> None:
    """Translate SLURM ``srun`` variables into the torch rendezvous env.

    ``srun`` sets ``SLURM_PROCID``/``SLURM_LOCALID``/``SLURM_NTASKS`` but not the
    ``RANK``/``LOCAL_RANK``/``WORLD_SIZE``/``MASTER_ADDR``/``MASTER_PORT`` that
    :func:`torch.distributed.init_process_group` reads from the environment.
    Fill them in only when the torchrun variables are absent, so a torchrun
    launch always wins.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return
    if "SLURM_PROCID" not in os.environ:
        return
    os.environ.setdefault("RANK", os.environ["SLURM_PROCID"])
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0"))
    os.environ.setdefault("MASTER_ADDR", _resolve_slurm_master_addr())
    # Derive a stable per-job port so concurrent jobs on a shared node do not
    # collide on the default rendezvous port.
    job_id = _env_int("SLURM_JOB_ID", 0)
    default_port = _DEFAULT_MASTER_PORT + (job_id % 20000)
    os.environ.setdefault("MASTER_PORT", str(default_port))


def _resolve_backend(config: ExperimentConfig, device_type: str) -> str:
    """Pick the process-group backend from config and device type."""
    configured = config.runtime.ddp_backend
    if configured != "auto":
        return configured
    return "nccl" if device_type == "cuda" else "gloo"


def _resolve_local_device(local_rank: int, device_type: str) -> torch.device:
    """Resolve this rank's device.

    Handles both SLURM strategies: with ``--gpus-per-task=1`` each task sees a
    single GPU (index 0), while a task that sees every GPU on the node indexes
    by ``local_rank``.
    """
    if device_type != "cuda":
        return torch.device(device_type)
    if torch.cuda.device_count() > 1:
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cuda:0")


def init_process_group_from_env(config: ExperimentConfig) -> DistContext:
    """Initialise the process group from the environment and set the context.

    Assumes the rendezvous env is present (torchrun) or derivable (SLURM). Sets
    the active CUDA device, seeds this process, binds the rank into the log
    context, and returns the resolved :class:`DistContext`.
    """
    global _CTX  # noqa: PLW0603 - process-wide distributed context, set once per worker process

    _populate_env_from_slurm()

    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)
    world_size = _env_int("WORLD_SIZE", 1)

    device_type = config.runtime.device
    if device_type == "cuda" and not torch.cuda.is_available():
        logger.warning(
            "runtime.device=cuda but CUDA is unavailable; using CPU/Gloo for DDP"
        )
        device_type = "cpu"
    backend = _resolve_backend(config, device_type)
    device = _resolve_local_device(local_rank, device_type)

    if device.type == "cuda":
        torch.cuda.set_device(device)

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )

    ctx = DistContext(
        enabled=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
    )
    _CTX = ctx

    seed_everything(config.runtime.seed)

    from spectro_nn.logging_setup import bind_log_context

    bind_log_context(rank=rank)
    logger.info(
        "DDP initialised: rank=%d/%d local_rank=%d backend=%s device=%s",
        rank,
        world_size,
        local_rank,
        backend,
        device,
    )
    return ctx


def cleanup() -> None:
    """Destroy the process group and reset the context; no-op if inactive."""
    global _CTX  # noqa: PLW0603 - process-wide distributed context, cleared once per worker process
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    _CTX = None


# ---------------------------------------------------------------------------
# Launch planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LaunchPlan:
    kind: str  # "single" | "env" | "spawn"
    nprocs: int = 1


def _local_device_count(config: ExperimentConfig) -> int:
    """Number of local devices DDP could use for the configured device type."""
    if config.runtime.device == "cuda" and torch.cuda.is_available():
        return torch.cuda.device_count()
    return 1


def resolve_plan(config: ExperimentConfig) -> _LaunchPlan:
    """Decide how to run training from config and the process environment."""
    mode = config.runtime.distributed
    if mode == "off":
        return _LaunchPlan(kind="single")

    # Already inside a launcher (torchrun or srun with >1 task): init from env.
    if _launcher_world_size() > 1:
        return _LaunchPlan(kind="env")

    # No launcher: spawn one worker per local GPU when several are visible.
    if mode in ("auto", "ddp", "fsdp"):
        n = _local_device_count(config)
        if n > 1:
            return _LaunchPlan(kind="spawn", nprocs=n)
    return _LaunchPlan(kind="single")
