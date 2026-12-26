# Shared VRAM Plan

> **Status:** Plan · not started beyond Option A. Kept as the design record.

> Detail (2026-09-17): beyond Option A — training still uses the
> FSDP1 path (`runtime.distributed=fsdp`, `application/distributed.wrap_fsdp`);
> no FSDP2/DTensor or unified-memory code exists.

## Background

Question: is there a way to get *real* shared VRAM across GPUs on our cluster nodes (not just FSDP's shard + all-gather pattern)?

Topology confirmed via `nvidia-smi topo -m` on both GPU node types (2026-08-21):

| Node | Partition | GPUs | GPU-GPU link |
|---|---|---|---|
| the A100 node | `jobs-gpu`, `jobs-gpu-long` | 8x A100 | `NV12` (bonded NVLink, ~600 GB/s) |
| `the B200 node` | `jobs-gpu`, `jobs-gpu-long` | 8x B200 | `NV18` (bonded NVLink, ~900 GB/s) |

Both node types have genuine NVLink between GPUs (not PCIe/`SYS` fallback), so GPU-to-GPU peer memory access is hardware-supported. Only 2-GPU pairs were probed (matches current `_2gpu` scripts); full 8-GPU mesh topology (NVSwitch full-mesh vs. daisy-chain) is unconfirmed — matters only if scripts ever request more than 4 GPUs on one node.

No literal single-address-space VRAM pool exists on this hardware class (that requires Grace Hopper / GB200 NVL72-style coherent CPU-GPU fabric, which we don't have). The three realistic options below are ranked by effort vs. how "shared" they actually get.

## Option A — Confirm current FSDP setup already uses NVLink (near-zero effort)

`wrap_fsdp` in [src/spectro_nn/application/distributed.py:258](../../src/spectro_nn/application/distributed.py#L258) already shards params/grads/optimizer state across GPUs and all-gathers over NCCL, which auto-selects NVLink when `cudaDeviceCanAccessPeer` is true. This is already effective memory pooling — a model that doesn't fit on 1 GPU fits on N GPUs' combined VRAM today, no code change needed.

**Action items:**
1. Verify P2P is actually being used at runtime, not falling back to host-staged copies:
   ```bash
   NCCL_DEBUG=INFO python -m spectro_nn.main train runtime.distributed=fsdp ... 2>&1 | grep -i "via P2P\|NVLS\|NVLink"
   ```
2. If NCCL logs show `SHM` or host-staged transport instead of `P2P`/`NVLS`, check `NCCL_P2P_DISABLE` is unset and container has `--nv` + device visibility for both GPUs (already the case in `run_job_*_fsdp.sh`).
3. Benchmark all-gather time in current FSDP runs (`fcfg.limit_all_gathers`, prefetch settings) to confirm NVLink bandwidth is actually the bottleneck-limiter, not something else (dataloader, NFS).

If this is the actual goal (fit bigger models, not literally merge address spaces), **stop here** — nothing further to build.

## Option B — Migrate to PyTorch DTensor / FSDP2 (moderate effort)

Current code uses the legacy `torch.distributed.fsdp.FullyShardedDataParallel` (FSDP1) API. PyTorch's newer `DTensor` + `fully_shard` (FSDP2, `torch.distributed._composable.fsdp`) represents a sharded tensor as one logical tensor backed by per-GPU physical shards via a `DeviceMesh` — the closest thing to a "shared tensor across VRAM" abstraction PyTorch ships, still communicating over the same NVLink fabric.

Benefits over current FSDP1: per-parameter sharding (finer-grained than FSDP1's flat-parameter wrapping), simpler mixed-precision policy, composes better with `torch.compile`.

**Action items:**
1. Prototype `fully_shard` on one model (`core/networks/swin_unetr` is the largest, most likely to benefit) behind a new `runtime.distributed=fsdp2` option, side by side with existing `fsdp`.
2. Update `wrap_model`/`wrap_fsdp` in `distributed.py` to branch on the new mode; keep `gather_full_state_dict`/`load_full_state_dict_into_model`/`gather_full_optim_state_dict` working (FSDP2 has its own `state_dict` APIs — need a matching set, not the FSDP1 `StateDictType` context managers).
3. Add `configs/hydra/runtime/fsdp2` (or extend existing `runtime.fsdp` group) with `DeviceMesh` shape config (`(dp, tp)` — likely just `(N,)` data-parallel-only mesh unless tensor-parallel is also wanted later).
4. Run correctness parity test: same seed, same data, compare loss curve FSDP1 vs FSDP2 on 2-GPU the A100 node node.
5. Only promote to default once parity + a measurable win (throughput or peak-memory) is shown — this is a nice-to-have modernization, not a blocker for anything today.

## Option C — True CUDA Unified Memory (`cudaMallocManaged`) (high effort, likely not worth it)

Literal single virtual address space spanning GPUs: allocate with `cudaMallocManaged`, driver auto-migrates 4 KB/2 MB pages between GPUs over NVLink on first touch (backed by NVLink's hardware page-fault support on A100/B200). PyTorch has no native managed-memory allocator, so this needs a custom `torch.cuda.memory.CUDAPluggableAllocator` backed by a small `.cu`/`.cpp` extension calling `cudaMallocManaged` + `cudaMemAdvise`/`cudaMemPrefetchAsync`.

**Why this is probably not the right tool for training:**
- Page-fault-driven migration is *slower* per-access than FSDP's bulk pre-fetched all-gather — training's access pattern (whole-layer forward/backward) is exactly the case explicit prefetch beats demand-paging.
- No PyTorch-level support for autograd/optimizer state on managed memory without deep plumbing (custom allocator only handles raw storage, not `state_dict` gather/scatter semantics FSDP already provides).
- Real use case for this is irregular/sparse access patterns (e.g., large embedding tables, graph workloads) — not the dense conv/transformer workloads in `core/networks/`.

**Action items (only if there's a specific unmet need Option A/B don't cover):**
1. Write a minimal CUDA extension exposing `cudaMallocManaged`/`cudaFree` via `CUDAPluggableAllocator.load` and register it: `torch.cuda.memory.change_current_allocator(...)`.
2. Benchmark a synthetic workload (e.g., a single oversized linear layer split across 2 GPUs) against Option A's FSDP baseline for both throughput and peak host/device memory.
3. Only pursue further if the benchmark shows a real win for our actual workload — expect it not to.

## Recommendation

Start with **Option A** (verify NVLink is actually in the NCCL transport path for existing FSDP runs — cheap, confirms nothing's silently falling back to slow transport). Treat **Option B** as a separate modernization task, worth doing eventually for the per-parameter sharding + `torch.compile` story, not urgent. Skip **Option C** unless a concrete workload emerges that FSDP's bulk-transfer model genuinely can't serve well (e.g., huge embedding tables, MoE routing) — none of `core/networks/{u_net,swin_ir,swin_unetr,restormer,mamba}` fit that profile today.
