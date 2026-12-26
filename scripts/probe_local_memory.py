#!/usr/bin/env python
r"""Map the UNet memory frontier: which filters/blocks/patch/batch fit in VRAM.

Builds bare UNet3D instances and pushes one dummy forward + backward + Adam
step through a combination, the same shape of probe
``Optimizer._preflight_memory_check`` runs per trial during a real search, but
standalone so it can be run outside a search worker. Picks CUDA, then MPS, then
CPU, whichever is available. Each combo runs in its own subprocess: a
driver-level crash (segfault, illegal memory access — anything that is not a
catchable ``RuntimeError``) kills that subprocess only, instead of taking every
remaining combo down with it.

TWO MODES
---------
``--mode model`` (default) does not enumerate the frontier, it *derives* it.
Peak allocation is an exact closed form in the four axes — see
``spectro_nn.core.memory_model`` — so the sweep runs in three phases:

1. **calibrate** — a handful of deliberately small probes per depth: three
   filter counts to identify that depth's three coefficients, plus one larger
   batch and one larger patch to test the volume scaling rather than assume it.
2. **verify** — one probe per depth, far outside that depth's calibration box,
   measured against predicted. Per depth because the fit is per depth: a single
   global check can only vouch for the depth it lands on.
3. **frontier** — the fit gives relative memory for free, but not the device's
   usable ceiling, the one genuinely unknown scalar. Climb geometrically until
   the first OOM, then bisect the bracket, always probing the combo whose
   *predicted* peak sits on the target.

Depths the closed form fails to reproduce are excluded from the report and
named; the depths that verified stay reportable. That containment is why each
depth is fitted independently — see ``spectro_nn.core.memory_model``.

The blind grid this replaces spent 84 subprocess spawns to bracket that ceiling
between 164.96 GB and 177.99 GB — a 13 GB band — while re-measuring 80 points
that the first ~12 already determined to within 0.0001 GB. Model mode reaches a
tighter bracket in roughly a quarter of the probes and, unlike the grid, answers
for combos it never ran.

``--mode grid`` is the original blind sweep, kept for reproducing older CSVs and
as the fallback when verification fails.

``--from-csv`` skips probing entirely: fit an existing CSV and print the
frontier report. Needs no GPU, and is how a finished sweep gets re-read.

Usage:
    uv run python scripts/probe_local_memory.py --filters 64 96 128 160 192 \
        --blocks 2 3 4 5 --patch 192 224 256 --batch 1 2 4 8
    uv run python scripts/probe_local_memory.py --from-csv logs/probe_b200.csv
    uv run python scripts/probe_local_memory.py --mode grid --stop-after-oom
"""

from __future__ import annotations

import argparse
import csv
import functools
import gc
import itertools
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from spectro_nn.config.experiment import ModelConfig, ModelName, UnetConfig
from spectro_nn.core.memory_model import MemoryFit, Observation, fit_memory_model
from spectro_nn.core.networks.factory import build_model

_RESULT_MARKER = "PROBE_RESULT "


def _device() -> torch.device:
    if _cuda_init_report()[0]:
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# CUDA init failures that are NOT the job's fault, mapped to what to do next.
# The distinction matters on a shared cluster: a job that dies here has done
# nothing wrong and must not be "fixed" by editing the container or the script.
_CUDA_ERROR_HINTS = {
    "802": (
        "cudaErrorSystemNotReady. On NVSwitch/NVLink parts (B200/H100 SXM) this "
        "is nvidia-fabricmanager down or version-mismatched against the driver "
        "on THIS node -- or, on Blackwell, nvidia-imex. The GPU is allocated and "
        "the driver loads; CUDA still cannot start. Node-level fault: report it, "
        "and resubmit with --exclude=<node> meanwhile."
    ),
    "803": (
        "cudaErrorSystemDriverMismatch: driver and CUDA runtime versions "
        "disagree on this node."
    ),
    "804": (
        "cudaErrorCompatNotSupportedOnDevice: the forward-compat driver layer "
        "does not cover this GPU."
    ),
    "999": ("cudaErrorUnknown, usually a wedged driver. The node needs a reset."),
}


def _fabric_state() -> tuple[str | None, list[str]]:
    """NVLink fabric status and its State value, straight from ``nvidia-smi -q``.

    This is the load-bearing check, not a nicety. ``nvidia-smi`` lists the GPU
    and ``systemctl is-active nvidia-fabricmanager`` says ``active`` even while
    the fabric is stuck mid-initialisation, and torch reports only "no CUDA
    device". The Fabric block is the one place the truth appears. Anything
    other than ``Completed`` means new CUDA contexts will fail with error 802,
    however healthy every other indicator looks.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "-q"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, [f"nvidia-smi -q unavailable: {exc}"]
    lines = result.stdout.splitlines()
    block: list[str] = []
    for index, line in enumerate(lines):
        if line.strip().startswith("Fabric"):
            block = [nearby.strip() for nearby in lines[index : index + 5]]
            break
    state = next(
        (
            entry.split(":", 1)[1].strip()
            for entry in block
            if entry.startswith("State") and ":" in entry
        ),
        None,
    )
    return state, block or ["nvidia-smi -q reported no Fabric section"]


@functools.cache
def _cuda_init_report() -> tuple[bool, tuple[str, ...]]:
    """Ask torch for CUDA and keep the reason it says no.

    ``torch.cuda.is_available()`` swallows the real driver error into a warning
    and returns a bare False, which is how a node-level fabric failure reaches a
    log looking exactly like "this machine has no GPU".

    Cached, and every CUDA check goes through here, because torch caches its own
    init result: the SECOND call to ``is_available()`` returns the stored False
    without re-running ``cudaGetDeviceCount``, so it emits no warning and the
    error code is gone. Job 4209753 lost its "Error 802" that way — the probe
    called ``is_available`` once to pick a device and again to explain itself.
    """
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        available = torch.cuda.is_available()
    return available, tuple(f"CUDA init said: {entry.message}" for entry in caught)


def _cuda_diagnostics() -> list[str]:
    """Why CUDA is missing — the question a bare "device: cpu" leaves unanswered.

    Three causes look identical from the outside and need opposite responses:
    the container never got the driver (fix ``--nv``), torch has no CUDA build
    (fix the image), or the node's CUDA subsystem is broken (fix the node).
    Loading libcuda directly and surfacing torch's swallowed init error
    separates all three.
    """
    import ctypes
    import os

    available, init_messages = _cuda_init_report()
    lines = [
        f"torch {torch.__version__}, built against CUDA {torch.version.cuda}",
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
        f"SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID', '<unset>')} "
        f"SLURM_NODELIST={os.environ.get('SLURM_NODELIST', '<unset>')}",
        f"torch.cuda.is_available()={available}, "
        f"device_count={torch.cuda.device_count()}",
        *init_messages,
    ]
    fabric_state, fabric_lines = _fabric_state()
    lines.extend(fabric_lines)
    fault = _node_fault(" ".join(init_messages), fabric_state)
    if fault:
        # A recognised CUDA error code, or a fabric that has not converged, is
        # conclusive on its own — so both are checked before the driver probe.
        # libcuda being loadable does not make a stuck fabric any less stuck,
        # and reporting "--nv is missing" here sends the reader to fix the one
        # thing that is demonstrably fine.
        lines.extend(["", "THIS IS A NODE FAULT, NOT A JOB FAULT:", *fault, ""])
        lines.append("Report the node named above with the Fabric block. Meanwhile:")
        lines.append("    sbatch --exclude=<node> ...")
        return lines
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        lines.append(f"libcuda.so.1 NOT loadable: {exc}")
        lines.append(
            "  -> the driver is not visible in here. On SLURM+Singularity check "
            "that --nv is passed and that nvidia-smi works on the node."
        )
        return lines
    lines.append("libcuda.so.1 loads, so the driver IS visible")
    if torch.version.cuda is None:
        lines.append("  -> but this torch has no CUDA build. Wrong container image.")
    return lines


def _node_fault(init_blob: str, fabric_state: str | None) -> list[str]:
    """Reasons this node — not this job — is why CUDA will not start."""
    reasons = [
        hint for code, hint in _CUDA_ERROR_HINTS.items() if f"rror {code}" in init_blob
    ]
    if fabric_state is not None and fabric_state != "Completed":
        reasons.append(
            f"NVLink fabric State is {fabric_state!r}, not 'Completed'. Every NEW "
            "CUDA context on this node fails with error 802 until it converges. "
            "Jobs that started while it was healthy keep running, which is why a "
            "training job can be alive on this very node right now — that is not "
            "evidence the node is usable. nvidia-fabricmanager reporting 'active' "
            "is not the same as converged, and on Blackwell a missing CliqueId "
            "means nvidia-imex never established the NVLink clique."
        )
    return reasons


def _require_accelerator(device: torch.device, allow_cpu: bool) -> bool:
    """Refuse to run a VRAM probe on the CPU unless explicitly asked.

    A CPU run produces no memory readings at all, so every combo fails and the
    sweep reports an empty frontier — after spending the whole job's wall clock
    to get there. On an allocated GPU node that is never what was wanted.
    """
    if device.type != "cpu" or allow_cpu:
        return True
    print("\nERROR: no CUDA/MPS device — a CPU probe cannot measure a VRAM ceiling.")
    for line in _cuda_diagnostics():
        print(f"  {line}")
    print("  Pass --allow-cpu to run anyway (it will record no peak memory).")
    return False


def _peak_memory_gb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**30
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    return None


def _reset_memory_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _is_oom(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    return any(
        s in msg
        for s in ("out of memory", "cannot allocate memory", "not enough memory")
    )


def _resolve_amp_dtype(requested: str) -> torch.dtype:
    """Mirror ``Trainer._resolve_amp_dtype`` — bf16 when the HW supports it."""
    if requested == "bfloat16":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        print("  bfloat16 requested but unsupported here — probing in float16")
    return torch.float16


def _setup_amp(
    device: torch.device, amp_requested: bool, amp_dtype_choice: str
) -> tuple[bool, torch.dtype]:
    use_amp = amp_requested and device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(amp_dtype_choice) if use_amp else torch.float32
    return use_amp, amp_dtype


def _skip_reason(patch: int, blocks: int) -> str | None:
    """Structural reasons a combo can never run, checked before touching the GPU."""
    if patch % (2**blocks) != 0:
        return f"skip: patch {patch} not divisible by 2**{blocks}"
    # Divisibility alone is not enough: at patch == 2**blocks the bottleneck is
    # a single voxel, and InstanceNorm refuses to normalise 1 spatial element
    # while training ("Expected more than 1 spatial element"). Require at least
    # 2 so the deepest level is still a real feature map.
    if patch // (2**blocks) < 2:
        return f"skip: patch {patch} leaves < 2 voxels at depth {blocks}"
    return None


def probe(
    device: torch.device,
    filters: int,
    blocks: int,
    patch: int,
    batch: int,
    use_batchnorm: bool,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[bool, float | None, str | None]:
    """Return (fits, peak_memory_gb, note)."""
    skip = _skip_reason(patch, blocks)
    if skip is not None:
        return False, None, skip

    _reset_memory_stats(device)
    model = optimizer = dummy = prediction = loss = None
    try:
        model_cfg = ModelConfig(
            name=ModelName.UNET,
            unet=UnetConfig(
                num_filters=filters, num_blocks=blocks, use_batchnorm=use_batchnorm
            ),
        )
        # Build directly on the device, exactly as
        # ``Optimizer._preflight_memory_check`` does. ``build_model(...).to()``
        # materialises every parameter on the CPU first, and a wide/deep combo
        # is tens of GB of host tensors before the move — on a memory-capped
        # SLURM job that gets the whole sweep OOM-killed by the cgroup (an
        # uncatchable SIGKILL, not a RuntimeError this function can record).
        with torch.device(device):
            model = build_model(model_cfg, patch_size=patch)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        dummy = torch.randn(
            batch, model_cfg.in_channels, patch, patch, patch, device=device
        )
        # Autocast parity with the real trials: training=standard sets
        # use_amp=true, so an fp32-only probe measures a frontier no search
        # actually runs at and reports a far smaller feasible region than
        # exists (bf16 activations are half the size of fp32 ones).
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            prediction = model(dummy)
            loss = prediction.float().pow(2).mean()
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        return True, _peak_memory_gb(device), None
    except RuntimeError as exc:
        if _is_oom(exc):
            return False, None, "OOM"
        # Any other torch-level failure is about *this* combo, not the sweep:
        # record it and let the remaining combos run.
        return False, None, f"error: {type(exc).__name__}: {exc}"[:200]
    except Exception as exc:  # noqa: BLE001 - one bad combo must not end the sweep
        return False, None, f"error: {type(exc).__name__}: {exc}"[:200]
    finally:
        del model, optimizer, dummy, prediction, loss
        gc.collect()
        _reset_memory_stats(device)


def _run_worker(payload: dict[str, Any]) -> int:
    """Run exactly one combo in this (child) process and print its result.

    Isolated in its own process so a driver-level crash on this combo cannot
    take out the combos still queued in the parent's sweep.
    """
    device = _device()
    use_amp, amp_dtype = _setup_amp(
        device, bool(payload["amp"]), str(payload["amp_dtype"])
    )
    fits, peak_gb, note = probe(
        device,
        int(payload["filters"]),
        int(payload["blocks"]),
        int(payload["patch"]),
        int(payload["batch"]),
        bool(payload["use_batchnorm"]),
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    print(_RESULT_MARKER + json.dumps({"fits": fits, "peak_gb": peak_gb, "note": note}))
    return 0


def _probe_in_subprocess(
    combo: tuple[int, int, int, int],
    *,
    use_batchnorm: bool,
    amp: bool,
    amp_dtype_choice: str,
) -> tuple[bool, float | None, str | None]:
    """Run one combo in a fresh subprocess; survive it dying with no clean exit."""
    blocks, patch, filters, batch = combo
    payload: dict[str, Any] = {
        "blocks": blocks,
        "patch": patch,
        "filters": filters,
        "batch": batch,
        "use_batchnorm": use_batchnorm,
        "amp": amp,
        "amp_dtype": amp_dtype_choice,
    }
    script = str(Path(__file__).resolve())
    result = subprocess.run(
        [sys.executable, script, "--_worker-json", json.dumps(payload)],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(_RESULT_MARKER):
            parsed = json.loads(line[len(_RESULT_MARKER) :])
            return parsed["fits"], parsed["peak_gb"], parsed["note"]

    if result.returncode < 0:
        note = f"crashed: signal {-result.returncode}"
    else:
        note = f"crashed: exit {result.returncode}"
    stderr_tail = result.stderr.strip().splitlines()[-1:] or [""]
    return False, None, f"{note} ({stderr_tail[0][:150]})"


_CSV_FIELDS = [
    "blocks",
    "patch",
    "filters",
    "batch",
    "fits",
    "peak_gb",
    "note",
    "pred_gb",
    "phase",
]


class _Recorder:
    """Streams result rows to a CSV, flushing each one as it lands.

    A sweep can end early (SLURM time limit, scancel, an unexpected failure),
    and every combo probed up to that point must survive — writing the whole
    table at the end loses all of it.
    """

    def __init__(self, path: Path | None) -> None:
        self._file = path.open("w", newline="") if path is not None else None
        self._path = path
        self._written = 0
        self._writer = None
        if self._file is not None:
            self._writer = csv.DictWriter(
                self._file, fieldnames=_CSV_FIELDS, restval=""
            )
            self._writer.writeheader()
            self._file.flush()

    def record(self, row: dict[str, object]) -> None:
        if self._writer is None or self._file is None:
            return
        self._writer.writerow(row)
        self._file.flush()
        self._written += 1

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            print(f"wrote {self._written} rows to {self._path}")


def _is_dominance_trigger(note: str | None) -> bool:
    """Whether this failure should also block bigger combos at the same point.

    Beyond a clean OOM, a crashed subprocess (segfault, illegal access) is
    treated the same way: nothing about --stop-after-oom's monotonicity
    argument (footprint grows with filters/batch) depends on *how* the combo
    failed, and re-triggering the same crash on the next larger point wastes
    a subprocess spawn to learn nothing new.
    """
    return note is not None and (note == "OOM" or note.startswith("crashed"))


def _run_sweep(
    combos: list[tuple[int, int, int, int]],
    recorder: _Recorder,
    *,
    stop_after_oom: bool,
    use_batchnorm: bool,
    amp: bool,
    amp_dtype_choice: str,
) -> None:
    """Probe every combo in order, recording each result as it completes."""
    # Per (blocks, patch): the (filters, batch) points already seen to fail.
    # Skipping needs *dominance*, not "anything after the first failure in this
    # group": footprint is monotone in filters and in batch separately, but
    # not in their product. Parameter + Adam-state memory grows as
    # filters**2 * 4**blocks and is independent of batch, so a wide/thin point
    # (256 filters, batch 1) can OOM while a narrow/fat one of equal or larger
    # product (64 filters, batch 4+) fits comfortably. The old rule marked
    # those feasible points infeasible — precisely the corners this sweep runs
    # to map.
    failure_points: dict[tuple[int, int], list[tuple[int, int]]] = {}
    print(f"{'blocks':>6} {'patch':>6} {'filters':>7} {'batch':>5}  result")
    for blocks, patch, filters, batch in combos:
        row = {"blocks": blocks, "patch": patch, "filters": filters, "batch": batch}
        label = f"{blocks:>6} {patch:>6} {filters:>7} {batch:>5}"

        skip = _skip_reason(patch, blocks)
        if skip is not None:
            print(f"{label}  {skip}")
            recorder.record({**row, "fits": "", "peak_gb": "", "note": skip})
            continue

        dominated = next(
            (
                (f, b)
                for f, b in failure_points.get((blocks, patch), ())
                if f <= filters and b <= batch
            ),
            None,
        )
        if stop_after_oom and dominated is not None:
            note = (
                f"skipped: dominated by failure at "
                f"filters={dominated[0]} batch={dominated[1]}"
            )
            print(f"{label}  {note}")
            recorder.record({**row, "fits": "", "peak_gb": "", "note": note})
            continue

        fits, peak_gb, note = _probe_in_subprocess(
            (blocks, patch, filters, batch),
            use_batchnorm=use_batchnorm,
            amp=amp,
            amp_dtype_choice=amp_dtype_choice,
        )
        if fits:
            mem = f"{peak_gb:.2f} GB" if peak_gb is not None else "n/a"
            print(f"{label}  OK  peak={mem}")
            recorder.record(
                {
                    **row,
                    "fits": True,
                    "peak_gb": "" if peak_gb is None else peak_gb,
                    "note": "",
                }
            )
            continue

        print(f"{label}  {note}")
        recorder.record({**row, "fits": False, "peak_gb": "", "note": note})
        if _is_dominance_trigger(note):
            failure_points.setdefault((blocks, patch), []).append((filters, batch))


# ==============================================================================
# Model mode: calibrate -> verify -> bisect -> report
# ==============================================================================

Combo = tuple[int, int, int, int]
"""(blocks, patch, filters, batch) — the same order the CSV columns use."""

_AXES = ("blocks", "patch", "filters", "batch")
_AXIS_INDEX = {axis: i for i, axis in enumerate(_AXES)}


@dataclass(frozen=True)
class _Grid:
    """The value set the report covers — not the set that gets probed."""

    blocks: list[int]
    patch: list[int]
    filters: list[int]
    batch: list[int]

    def values(self, axis: str) -> list[int]:
        return list(getattr(self, axis))


def _valid(combo: Combo) -> bool:
    return _skip_reason(combo[1], combo[0]) is None


def _peak(fit: MemoryFit, combo: Combo) -> float:
    blocks, patch, filters, batch = combo
    return fit.peak_gb(filters=filters, blocks=blocks, patch=patch, batch=batch)


def _with(combo: Combo, axis: str, value: int) -> Combo:
    parts = list(combo)
    parts[_AXIS_INDEX[axis]] = value
    return (parts[0], parts[1], parts[2], parts[3])


@dataclass
class _Sweep:
    """Runs probes, records them, and remembers what has already been tried."""

    recorder: _Recorder
    use_batchnorm: bool
    amp: bool
    amp_dtype_choice: str
    fits: list[Observation] = field(default_factory=list)
    failures: list[Combo] = field(default_factory=list)
    probed: set[Combo] = field(default_factory=set)

    def run(self, combo: Combo, phase: str, predicted: float | None = None) -> bool:
        blocks, patch, filters, batch = combo
        self.probed.add(combo)
        label = f"{phase:>9} {blocks:>2}L {patch:>4}p {filters:>4}f {batch:>2}n"
        if not _valid(combo):
            print(f"{label}  {_skip_reason(patch, blocks)}")
            return False
        fits, peak_gb, note = _probe_in_subprocess(
            combo,
            use_batchnorm=self.use_batchnorm,
            amp=self.amp,
            amp_dtype_choice=self.amp_dtype_choice,
        )
        row: dict[str, object] = {
            "blocks": blocks,
            "patch": patch,
            "filters": filters,
            "batch": batch,
            "phase": phase,
            "pred_gb": "" if predicted is None else round(predicted, 3),
        }
        if fits and peak_gb is not None:
            delta = "" if predicted is None else f"  (pred {predicted:.2f})"
            print(f"{label}  OK  peak={peak_gb:.2f} GB{delta}")
            self.fits.append((blocks, patch, filters, batch, peak_gb))
            self.recorder.record({**row, "fits": True, "peak_gb": peak_gb, "note": ""})
            return True
        print(f"{label}  {note}")
        self.failures.append(combo)
        self.recorder.record(
            {**row, "fits": False, "peak_gb": "", "note": note or "no reading"}
        )
        return False


def _calibration_combos(grid: _Grid) -> list[Combo]:
    """Smallest probe set that identifies each depth on its own.

    THREE filter counts, not two. Each depth's three coefficients are fitted
    independently, and separating the ``f**2`` (parameters) column from the
    ``f`` (activations) column off a two-point lever is ill-conditioned — the
    design's condition number roughly halves when a third filter count is
    added, and unlike a two-point lever it can also *show* a departure from the
    quadratic instead of absorbing it into the coefficients.

    The two extra points per depth are tests, not identification: one at a
    larger batch and one at a larger patch, which is the only thing that
    confirms the ``batch * patch**3`` volume scaling rather than assuming it.
    Everything here is deliberately at the cheap end of the range — calibration
    runs before anything about the ceiling is known, so it must not OOM.
    """
    filters = sorted(grid.filters)[:3]
    lo_filters, lo_batch = filters[0], min(grid.batch)
    hi_batch = min((b for b in grid.batch if b > lo_batch), default=lo_batch + 1)
    combos: list[Combo] = []
    for blocks in grid.blocks:
        patches = [p for p in sorted(grid.patch) if _valid((blocks, p, 1, 1))]
        if not patches:
            continue
        patch, deep_patch = patches[0], patches[-1]
        combos.extend((blocks, patch, f, lo_batch) for f in filters)
        combos.append((blocks, patch, lo_filters, hi_batch))
        if deep_patch != patch:
            combos.append((blocks, deep_patch, lo_filters, lo_batch))
    return list(dict.fromkeys(combos))


def _verification_combos(
    fit: MemoryFit, grid: _Grid, probed: set[Combo], cap_gb: float
) -> list[Combo]:
    """One probe per depth, as far outside its calibration box as the cap allows.

    Ordered cheapest first.

    Per-depth rather than global because the fit is now per-depth: a single
    global verification point can only ever vouch for the depth it happens to
    land on, which is exactly how a 15% error at blocks=5 survived a run whose
    other three verification probes were spent OOMing. Ordering ascending lets
    the caller stop at the first OOM and hand that bracket to the frontier
    phase instead of burning the rest of the budget above the ceiling.
    """
    picks: list[Combo] = []
    for blocks in sorted(fit.levels):
        pool = [
            combo
            for combo in itertools.product(
                [blocks], grid.patch, grid.filters, grid.batch
            )
            if _valid(combo) and combo not in probed and _peak(fit, combo) <= cap_gb
        ]
        if pool:
            picks.append(max(pool, key=lambda c: _peak(fit, c)))
    return sorted(picks, key=lambda c: _peak(fit, c))


_ESCALATION_FACTOR = 1.6


def _frontier_target(low: float, high: float) -> float:
    """Escalate geometrically while the ceiling is unknown, bisect once bracketed."""
    if high == float("inf"):
        return low * _ESCALATION_FACTOR
    return 0.5 * (low + high)


def _bisect_wall(
    sweep: _Sweep,
    fit: MemoryFit,
    candidates: list[Combo],
    bracket: tuple[float, float],
    *,
    iterations: int,
    tolerance_gb: float,
) -> tuple[float, float]:
    """Narrow (largest allocation seen to fit, smallest seen to fail).

    The fit gives every combo's peak allocation, so the only thing left to
    measure is where the device stops accepting one. While no OOM has been seen
    the target climbs geometrically; once one has, each probe halves the
    remaining band. Either way the probe is chosen so its *predicted* peak lands
    on the target, rather than walking a grid toward the frontier.
    """
    low, high = bracket
    for _ in range(iterations):
        if high - low <= tolerance_gb:
            break
        target = _frontier_target(low, high)
        pool = [
            combo
            for combo in candidates
            if combo not in sweep.probed and low < _peak(fit, combo) < high
        ]
        if not pool:
            break
        pick = min(pool, key=lambda c: abs(_peak(fit, c) - target))
        predicted = _peak(fit, pick)
        if sweep.run(pick, "frontier", predicted):
            low = max(low, sweep.fits[-1][4])
        else:
            high = min(high, predicted)
    return low, high


def _bisect_candidates(grid: _Grid, fine_step: int) -> list[Combo]:
    """A denser filter axis than the report grid, so the bisection can aim.

    Bisection needs to hit an arbitrary target allocation; with the report's
    coarse filter steps the achievable peaks are quantised far too widely to
    land near a mid-bracket target.
    """
    filters = list(range(fine_step, max(grid.filters) + 1, fine_step))
    return [
        combo
        for combo in itertools.product(grid.blocks, grid.patch, filters, grid.batch)
        if _valid(combo)
    ]


def _max_on_axis(
    fit: MemoryFit, budget: float, combo: Combo, axis: str, values: list[int]
) -> int | None:
    """Largest value on ``axis`` that still fits, holding the other three."""
    feasible = [
        value
        for value in values
        if _valid(_with(combo, axis, value))
        and _peak(fit, _with(combo, axis, value)) <= budget
    ]
    return max(feasible, default=None)


def _frontier_table(
    fit: MemoryFit, budget: float, grid: _Grid, axis: str
) -> tuple[str, str, list[tuple[int, list[str]]], list[tuple[int, int]]]:
    """Rows of ``max <axis>`` over the other three axes.

    Returns (row_axis_name, column_header_axes, rows, column_values).
    """
    others = [a for a in _AXES if a != axis]
    row_axis, col_axes = others[0], others[1:]
    col_values = [
        (first, second)
        for first in grid.values(col_axes[0])
        for second in grid.values(col_axes[1])
    ]
    seed = min(grid.values(axis))
    rows: list[tuple[int, list[str]]] = []
    for row_value in grid.values(row_axis):
        cells: list[str] = []
        for first, second in col_values:
            combo = _with(_with((0, 0, 0, 0), axis, seed), row_axis, row_value)
            combo = _with(_with(combo, col_axes[0], first), col_axes[1], second)
            best = _max_on_axis(fit, budget, combo, axis, grid.values(axis))
            cells.append("-" if best is None else str(best))
        rows.append((row_value, cells))
    return row_axis, "/".join(col_axes), rows, col_values


def _print_frontier_table(
    fit: MemoryFit, budget: float, grid: _Grid, axis: str
) -> None:
    row_axis, col_label, rows, col_values = _frontier_table(fit, budget, grid, axis)
    print(f"\nmax {axis} at {budget:.1f} GB   (columns: {col_label})")
    header = "".join(f"{f'{a}/{b}':>10}" for a, b in col_values)
    print(f"{row_axis:>8}" + header)
    for row_value, cells in rows:
        print(f"{row_value:>8}" + "".join(f"{c:>10}" for c in cells))


def _print_search_space(
    fit: MemoryFit, budget: float, grid: _Grid, patch: int, batch: int, step: int
) -> None:
    """The rectangle a search space can actually claim, not the per-depth max.

    Optuna samples the Cartesian product of its ranges, so a ``model_num_filters``
    bound taken from the shallowest depth hands the sampler corners that OOM at
    the deepest one. The joint bound is the minimum across the depths in range.
    """
    values = list(range(step, max(grid.filters) + 1, step))
    per_depth = {
        blocks: best
        for blocks in grid.blocks
        if (
            best := _max_on_axis(
                fit, budget, (blocks, patch, step, batch), "filters", values
            )
        )
        is not None
    }
    if not per_depth:
        print(f"\nnothing fits at patch={patch} batch={batch} within {budget:.1f} GB")
        return
    print(f"\nsearch_space bounds at patch={patch} batch={batch}, {budget:.1f} GB:")
    for blocks, best in sorted(per_depth.items()):
        peak = _peak(fit, (blocks, patch, best, batch))
        print(f"  blocks={blocks}: max filters {best:>4}  ({peak:.1f} GB)")
    joint = min(per_depth.values())
    print(
        f"\n  # joint rectangle over blocks "
        f"{min(per_depth)}..{max(per_depth)} — Optuna samples the product,\n"
        f"  # so the filters bound must hold at the DEEPEST block count too.\n"
        f"  model_num_blocks: {{min: {min(per_depth)}, max: {max(per_depth)}, "
        f"step: 1}}\n"
        f"  model_num_filters: {{min: {step}, max: {joint}, step: {step}}}"
    )


def _print_model_summary(fit: MemoryFit, wall: tuple[float, float]) -> None:
    print(f"\nfitted on {fit.n_points} probes, each depth independently")
    for blocks in sorted(fit.levels):
        level = fit.levels[blocks]
        print(
            f"  blocks={blocks}: params+Adam {level.param_coef:.4e} GB/f^2, "
            f"activations {level.act_coef:.4e} GB/(f*voxel*sample) + "
            f"{level.act_base:.4e} base"
        )
        print(
            f"            residual {level.max_abs_error_gb:.4f} GB "
            f"({level.max_rel_error * 100:.3f}%) over {level.n_points} probes"
        )
    if fit.dropped_levels:
        print(
            f"  depths {list(fit.dropped_levels)} had too few probes to identify "
            "and are\n  EXTRAPOLATED (params x4, activation tail /4 per level)"
        )
    low, high = wall
    print(f"\nusable VRAM bracket: fits <= {low:.2f} GB, fails >= {high:.2f} GB")
    print(
        "  NOTE this is the probe's allocation, not a training job's. A real\n"
        "  trial also holds the composite loss's intermediates (gauss-blurred\n"
        "  gradient, boundary RMSE, dice) and, at prune time, full-volume\n"
        "  inference. Apply --safety before writing a bound into a config."
    )


@dataclass(frozen=True)
class _CsvSweep:
    """A finished sweep read back off disk."""

    observations: list[Observation]
    ooms: list[Combo]
    unexplained: list[Combo]


def _load_sweep(path: Path) -> _CsvSweep:
    """Read a probe CSV back, separating OOMs from failures of other kinds.

    Only a clean OOM bounds the VRAM ceiling. A segfaulted subprocess is a
    failure of *something*, but folding it into the bracket would place the
    ceiling below points that were measured to fit: the B200 sweep crashed at
    a combo whose predicted peak was 140.6 GB while a 140.9 GB combo succeeded,
    so treating that crash as an OOM would have understated the ceiling by
    25 GB. They are reported separately, as points worth re-probing.
    """
    observations: list[Observation] = []
    ooms: list[Combo] = []
    unexplained: list[Combo] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            combo = (
                int(row["blocks"]),
                int(row["patch"]),
                int(row["filters"]),
                int(row["batch"]),
            )
            note = (row.get("note") or "").strip()
            if row.get("fits") == "True" and row.get("peak_gb"):
                observations.append((*combo, float(row["peak_gb"])))
            elif row.get("fits") == "False":
                (ooms if note == "OOM" else unexplained).append(combo)
    return _CsvSweep(observations, ooms, unexplained)


def _failure_bracket(fit: MemoryFit, failures: list[Combo]) -> float:
    """Smallest predicted allocation among combos that failed.

    A structurally invalid combo never reached the allocator, so it says
    nothing about the ceiling and is excluded.
    """
    peaks = [_peak(fit, combo) for combo in failures if _valid(combo)]
    return min(peaks, default=float("inf"))


def _report(
    fit: MemoryFit, grid: _Grid, wall: tuple[float, float], args: argparse.Namespace
) -> None:
    _print_model_summary(fit, wall)
    budget = wall[0] * args.safety
    print(f"\nreporting at {args.safety:.0%} of the measured ceiling = {budget:.1f} GB")
    for axis in ("filters", "batch", "patch"):
        _print_frontier_table(fit, budget, grid, axis)
    _print_search_space(
        fit, budget, grid, args.report_at[0], args.report_at[1], args.filter_step
    )


def _verify_phase(
    sweep: _Sweep, fit: MemoryFit, grid: _Grid, tolerance: float
) -> tuple[MemoryFit, dict[int, float]]:
    """Probe one point per depth outside its calibration box; measure the error.

    Stops at the first OOM: everything after it in the ascending order is above
    the ceiling too, and those probes are worth more to the frontier phase.
    """
    cap = max(peak for *_, peak in sweep.fits) * 2.5
    errors: dict[int, float] = {}
    for combo in _verification_combos(fit, grid, sweep.probed, cap):
        predicted = _peak(fit, combo)
        if not sweep.run(combo, "verify", predicted):
            break
        measured = sweep.fits[-1][4]
        errors[combo[0]] = abs(measured - predicted) / measured
    for blocks, error in sorted(errors.items()):
        flag = "  <-- ABOVE TOLERANCE" if error > tolerance else ""
        print(f"  blocks={blocks}: {error * 100:6.3f}%{flag}")
    if not errors:
        print("  no verification point fitted in memory — fit is UNCHECKED")
    return fit_memory_model(sweep.fits), errors


def _trusted_grid(
    fit: MemoryFit, grid: _Grid, errors: dict[int, float], tolerance: float
) -> _Grid:
    """Drop depths the model demonstrably fails, keep the rest.

    Under a shared-coefficient fit one bad depth invalidated the whole report,
    so the only honest response was to throw the run away. Per-depth fits make
    exclusion cheap and local: the depths that verified stay reportable.
    """
    suspect = set(fit.suspect_levels(tolerance))
    suspect |= {blocks for blocks, error in errors.items() if error > tolerance}
    suspect |= {b for b in grid.blocks if b not in fit.levels and b in errors}
    keep = [b for b in grid.blocks if b not in suspect]
    if suspect:
        print(
            f"\nEXCLUDING depths {sorted(suspect)} from the report: the closed "
            "form does\nnot reproduce them within tolerance. Probe those with "
            "--mode grid."
        )
    if not keep:
        print("no depth survived verification — nothing can be reported")
    return _Grid(blocks=keep, patch=grid.patch, filters=grid.filters, batch=grid.batch)


def _run_model_mode(
    sweep: _Sweep, grid: _Grid, args: argparse.Namespace
) -> MemoryFit | None:
    """Calibrate per depth, verify each one, then find the VRAM ceiling."""
    print("\n--- phase 1: calibrate ---")
    for combo in _calibration_combos(grid):
        sweep.run(combo, "calibrate")
    try:
        fit = fit_memory_model(sweep.fits)
    except ValueError as exc:
        print(f"\ncalibration failed: {exc}\nre-run with --mode grid")
        return None
    print("\ncalibration residual per depth:")
    for blocks, level in sorted(fit.levels.items()):
        print(
            f"  blocks={blocks}: {level.max_abs_error_gb:.4f} GB "
            f"({level.max_rel_error * 100:.3f}%) over {level.n_points} probes"
        )

    print("\n--- phase 2: verify (predicted vs measured, per depth) ---")
    fit, errors = _verify_phase(sweep, fit, grid, args.model_tolerance)

    print("\n--- phase 3: find the VRAM ceiling ---")
    low = max(peak for *_, peak in sweep.fits)
    high = _failure_bracket(fit, sweep.failures)
    wall = _bisect_wall(
        sweep,
        fit,
        _bisect_candidates(grid, args.fine_filter_step),
        (low, high),
        iterations=args.bisect_steps,
        tolerance_gb=args.bisect_tolerance,
    )
    fit = fit_memory_model(sweep.fits)
    reportable = _trusted_grid(fit, grid, errors, args.model_tolerance)
    if reportable.blocks:
        _report(fit, reportable, wall, args)
    return fit


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--filters", type=int, nargs="+", default=[64, 96, 128, 160, 192]
    )
    parser.add_argument("--blocks", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--patch", type=int, nargs="+", default=[128, 160, 192])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--use-batchnorm", action="store_true")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Run even without CUDA/MPS. Off by default: a CPU probe records no "
        "peak memory, so it burns the job's wall clock to report nothing.",
    )
    parser.add_argument(
        "--mode",
        choices=("model", "grid"),
        default="model",
        help="model: calibrate a closed form, verify it, bisect the ceiling. "
        "grid: the original blind sweep over the full product.",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Skip probing: fit an existing probe CSV and print the frontier "
        "report. Needs no GPU.",
    )
    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        help="Probe in fp32. Default is autocast on, matching training=standard "
        "(use_amp: true) — the setting every search trial actually runs with.",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
        help="Autocast dtype, matching training.amp_dtype (default bfloat16).",
    )
    parser.add_argument(
        "--stop-after-oom",
        action="store_true",
        help="grid mode only. Once (filters=f, batch=b) fails at some "
        "(blocks, patch), skip the points there with filters >= f AND "
        "batch >= b — footprint is monotone in each axis separately.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Write every tested/skipped combo to this CSV path.",
    )
    _add_model_mode_args(parser)
    parser.add_argument("--_worker-json", default=None, help=argparse.SUPPRESS)
    return parser


def _add_model_mode_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("model mode")
    group.add_argument(
        "--model-tolerance",
        type=float,
        default=0.02,
        help="Relative error above which a DEPTH is excluded from the report "
        "as not described by the closed form (default 0.02).",
    )
    group.add_argument(
        "--bisect-steps",
        type=int,
        default=8,
        help="Maximum probes spent climbing to and then narrowing the VRAM "
        "ceiling (default 8).",
    )
    group.add_argument(
        "--bisect-tolerance",
        type=float,
        default=2.0,
        help="Stop bisecting once the ceiling is bracketed to this many GB "
        "(default 2.0).",
    )
    group.add_argument(
        "--fine-filter-step",
        type=int,
        default=8,
        help="Filter granularity the bisection may aim with — finer than the "
        "reported --filters, so a mid-bracket target is reachable (default 8).",
    )
    group.add_argument(
        "--filter-step",
        type=int,
        default=32,
        help="Filter granularity used in the emitted search_space bounds (default 32).",
    )
    group.add_argument(
        "--report-at",
        type=int,
        nargs=2,
        metavar=("PATCH", "BATCH"),
        default=[192, 4],
        help="Operating point the search_space snippet is computed for "
        "(default 192 4, matching the exp1 searches).",
    )
    group.add_argument(
        "--safety",
        type=float,
        default=0.9,
        help="Fraction of the measured ceiling the report budgets against. The "
        "probe omits the composite loss's intermediates and prune-time "
        "full-volume inference, which a real trial holds (default 0.9).",
    )


def _report_from_csv(args: argparse.Namespace, grid: _Grid) -> int:
    sweep = _load_sweep(args.from_csv)
    try:
        fit = fit_memory_model(sweep.observations)
    except ValueError as exc:
        print(f"cannot fit {args.from_csv}: {exc}")
        return 1
    low = max(peak for *_, peak in sweep.observations)
    high = _failure_bracket(fit, sweep.ooms)
    # Same exclusion the live model mode applies before reporting. Without it a
    # re-read of the very CSV a live run produced recommends a WIDER space than
    # that run did: a depth the closed form fails still gets a frontier row and
    # still enters the joint rectangle. There is no verify phase on a re-read,
    # so the residual is the only evidence available — which is exactly what
    # suspect_levels is for.
    _report(fit, _trusted_grid(fit, grid, {}, args.model_tolerance), (low, high), args)
    if sweep.unexplained:
        print(f"\n{len(sweep.unexplained)} non-OOM failure(s), NOT used as a ceiling:")
        for combo in sweep.unexplained:
            print(
                f"  blocks={combo[0]} patch={combo[1]} filters={combo[2]} "
                f"batch={combo[3]}  predicted {_peak(fit, combo):.1f} GB"
            )
        print("  Re-probe these: a crash below the bracket is a bug, not a limit.")
    return 0


def main() -> int:
    """Probe peak training memory over the configured grid."""
    args = _build_parser().parse_args()
    if args._worker_json is not None:
        return _run_worker(json.loads(args._worker_json))

    grid = _Grid(
        blocks=sorted(set(args.blocks)),
        patch=sorted(set(args.patch)),
        filters=sorted(set(args.filters)),
        batch=sorted(set(args.batch)),
    )
    if args.from_csv is not None:
        return _report_from_csv(args, grid)

    device = _device()
    print(f"device: {device}")
    if not _require_accelerator(device, args.allow_cpu):
        return 2
    _, amp_dtype = _setup_amp(device, args.amp, args.amp_dtype)
    print(f"autocast: {'off (fp32)' if not args.amp else amp_dtype}")
    print("each combo runs in its own subprocess, isolating driver-level crashes")

    recorder = _Recorder(args.csv)
    try:
        if args.mode == "grid":
            combos = sorted(
                itertools.product(grid.blocks, grid.patch, grid.filters, grid.batch),
                key=lambda c: c[2] * (2 ** c[0]) * c[1] ** 3 * c[3],
            )
            _run_sweep(
                combos,
                recorder,
                stop_after_oom=args.stop_after_oom,
                use_batchnorm=args.use_batchnorm,
                amp=args.amp,
                amp_dtype_choice=args.amp_dtype,
            )
        else:
            sweep = _Sweep(
                recorder=recorder,
                use_batchnorm=args.use_batchnorm,
                amp=args.amp,
                amp_dtype_choice=args.amp_dtype,
            )
            _run_model_mode(sweep, grid, args)
    finally:
        recorder.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
