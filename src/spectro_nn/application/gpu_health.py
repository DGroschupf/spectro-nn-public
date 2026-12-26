"""Classification of CUDA failures into recoverable and fatal ones.

The hyperparameter search deliberately samples architectures that do not fit
in GPU memory, so a CUDA OOM must *not* kill the worker — it is a prune. But
not every CUDA failure is an OOM: a driver fault (``CUDA driver error: unknown
error``, an Xid, an uncorrectable ECC error) poisons the process's CUDA
context permanently. Every allocation afterwards fails, and if those failures
are also treated as "architecture too large" the worker silently prunes every
remaining trial in milliseconds, finishes with exit code 0, and poisons the
shared study with hundreds of fake PRUNED trials.

The distinction is therefore made once, here:

* :data:`_CONTEXT_LOST_TOKENS` — sticky, process-wide, unrecoverable. The only
  fix is a fresh process, which the SLURM ``run_search*.sh`` restart loop
  provides. Raised as :class:`CudaContextLostError`.
* OOM — recoverable, prune the trial and continue.
* anything else — a real bug; propagate unchanged.

Because a sticky failure can also *surface* as an ordinary-looking OOM,
callers should additionally probe the context with :func:`cuda_context_healthy`
after every OOM prune.
"""

import logging
from enum import Enum

import torch

logger = logging.getLogger(__name__)


class CudaContextLostError(RuntimeError):
    """The process's CUDA context is unusable; only a restart recovers it."""


class CudaErrorKind(Enum):
    """How a caught exception should be handled by the trial loop."""

    OOM = "oom"
    """Recoverable: this architecture does not fit — prune the trial."""

    CONTEXT_LOST = "context_lost"
    """Fatal: the CUDA context is dead — the worker must exit and restart."""

    HOST_OOM = "host_oom"
    """The HOST ran out of RAM, not the GPU. Not an architecture verdict.

    PyTorch's host allocator says "can't allocate memory" too, which the OOM
    token list matched — so a cgroup RAM kill (the failure the search job
    scripts name as their recurring problem) was recorded as
    ``infeasible_oom`` against whatever architecture happened to be running
    and fed to TPE as a PRUNED trial. The CacheDataset's host footprint scales
    with patch volume and worker count, not model width, so the architecture
    blamed is uncorrelated with the cause.
    """

    UNRELATED = "unrelated"
    """Not a GPU capacity problem — propagate so a real bug is not hidden."""


# Substrings (lower-cased) that mark a sticky, process-wide CUDA failure.
# Checked before the OOM tokens: an allocator assert raised on a dead context
# mentions "CUDACachingAllocator" and would otherwise pass a naive "cuda"
# substring test and be mistaken for a capacity problem.
_CONTEXT_LOST_TOKENS: tuple[str, ...] = (
    "cuda driver error",
    "cuda error: unknown error",
    "unspecified launch failure",
    "illegal memory access",
    "misaligned address",
    "device-side assert",
    "internal assert failed",
    "cudacachingallocator",
    "no cuda-capable device",
    "cuda-capable device(s) is/are busy",
    "initialization error",
    "uncorrectable ecc",
    "ecc error",
    "os call failed",
    "peer access",
    "context is destroyed",
    "invalid device context",
)

# Substrings that mark a genuine capacity failure. cuDNN/cuBLAS workspace
# allocation failures are OOM in disguise: they only appear when the sampled
# architecture leaves no room for the algorithm's scratch buffer.
_OOM_TOKENS: tuple[str, ...] = (
    "out of memory",
    "cudnn_status_alloc_failed",
    "cublas_status_alloc_failed",
    "failed to allocate memory",
    "can't allocate memory",
)

# Markers of a HOST allocation failure. Checked before _OOM_TOKENS, whose
# "can't allocate memory" these messages also match.
_HOST_OOM_TOKENS: tuple[str, ...] = (
    "alloc_cpu.cpp",
    "defaultcpuallocator",
    "cannot allocate memory",
)


def classify_cuda_error(exc: BaseException) -> CudaErrorKind:
    """Return how the trial loop should react to ``exc``.

    ``torch.cuda.OutOfMemoryError`` subclasses ``RuntimeError``, and so do the
    driver faults, so the type alone is not enough to tell them apart — the
    message decides. Context-loss markers win over OOM markers, because a dead
    context can report an allocation failure whose real cause is the fault,
    not the size of the model.

    Args:
        exc: The exception raised by a model build, forward/backward pass, or
            optimizer step.

    Returns:
        The matching :class:`CudaErrorKind`.
    """
    message = str(exc).lower()
    if any(token in message for token in _CONTEXT_LOST_TOKENS):
        return CudaErrorKind.CONTEXT_LOST
    # Host before device: PyTorch's CPU allocator message also contains
    # "can't allocate memory", so an OOM-token match alone cannot tell the two
    # apart, and calling a host RAM kill a GPU capacity failure poisons the
    # study's record of which architectures fit.
    if not isinstance(exc, torch.cuda.OutOfMemoryError) and any(
        token in message for token in _HOST_OOM_TOKENS
    ):
        return CudaErrorKind.HOST_OOM
    if isinstance(exc, torch.cuda.OutOfMemoryError) or any(
        token in message for token in _OOM_TOKENS
    ):
        return CudaErrorKind.OOM
    return CudaErrorKind.UNRELATED


def cuda_context_healthy(device: torch.device) -> bool:
    """Return whether ``device`` can still run work in this process.

    A one-element allocate + kernel + synchronise round-trip. It costs well
    under a millisecond and needs essentially no memory, so it fails only when
    the context itself is broken — never because the previous trial was too
    large. Used as the second line of defence after an OOM prune, catching
    driver faults that first surfaced disguised as an allocation failure.

    Args:
        device: Device to probe. Non-CUDA devices are always reported healthy.

    Returns:
        ``True`` if the probe completed, ``False`` if the context is dead.
    """
    if device.type != "cuda":
        return True
    try:
        probe = torch.ones(1, device=device)
        probe = probe + 1.0
        torch.cuda.synchronize(device)
    except RuntimeError:
        logger.exception("CUDA health probe failed on %s — context is dead", device)
        return False
    return True
