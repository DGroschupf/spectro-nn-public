"""Process-wide limits for multi-process DataLoader workers.

Multi-worker loading crashed mid-epoch on the cluster with::

    RuntimeError: received 0 items of ancdata
    RuntimeError: Pin memory thread exited unexpectedly

Torch's default ``file_descriptor`` sharing strategy passes one file
descriptor per shared-memory tensor from every worker to the main process
over a Unix socket. Batches here are MONAI dicts (input/target/seg/lesion
map plus meta tensors), so a run with 16 persistent workers and prefetching
holds thousands of descriptors open at once. Once the soft ``RLIMIT_NOFILE``
is hit the ancillary-data transfer returns nothing, the pin-memory thread
dies, and the whole epoch fails.

Two mitigations, applied together before any worker is spawned:

* raise the soft descriptor limit to the hard limit (containers commonly
  ship a 1024 soft limit next to a much larger hard limit);
* switch tensor sharing to ``file_system``, which passes ``/dev/shm``
  filenames instead of descriptors and therefore does not scale with the
  number of in-flight tensors.

Set ``SPECTRO_SHARING_STRATEGY`` to override the strategy (e.g.
``file_descriptor`` to restore Torch's default).

Workers also ignore SIGINT (:func:`dataloader_worker_init`): Ctrl+C reaches
the whole foreground process group, and a worker that dies on it takes the
epoch down before the main process can save ``latest.pt``.
"""

from __future__ import annotations

import logging
import os
import signal

import torch.multiprocessing as mp
from monai.data.utils import worker_init_fn as monai_worker_init_fn

try:
    import resource
except ImportError:  # Windows: no rlimits, and no descriptor passing to exhaust
    resource = None

logger = logging.getLogger(__name__)

_DEFAULT_STRATEGY = "file_system"
_configured = False


def _raise_open_file_limit() -> None:
    """Lift the soft open-file limit to the hard limit."""
    if resource is None:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):  # pragma: no cover - platform dependent
        return
    if soft == hard:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (OSError, ValueError):
        logger.debug("Could not raise RLIMIT_NOFILE from %s to %s", soft, hard)
        return
    logger.info("Raised open-file limit: soft %s -> %s", soft, hard)


def _select_strategy() -> str | None:
    """Return the sharing strategy to install, or None to keep the default."""
    requested = os.environ.get("SPECTRO_SHARING_STRATEGY", _DEFAULT_STRATEGY)
    available = mp.get_all_sharing_strategies()
    if requested not in available:
        logger.warning(
            "Tensor sharing strategy %r unavailable (have: %s) — keeping %r",
            requested,
            ", ".join(sorted(available)),
            mp.get_sharing_strategy(),
        )
        return None
    if requested == mp.get_sharing_strategy():
        return None
    return requested


def configure_dataloader_workers(num_workers: int) -> None:
    """Prepare this process for ``num_workers`` DataLoader workers.

    Idempotent and a no-op for in-process loading (``num_workers == 0``),
    which shares no tensors across processes. Must be called before the
    first :class:`~torch.utils.data.DataLoader` with workers is built:
    workers inherit the sharing strategy at spawn time.
    """
    global _configured  # noqa: PLW0603 - process-wide, set once
    if num_workers <= 0 or _configured:
        return

    _raise_open_file_limit()
    strategy = _select_strategy()
    if strategy is not None:
        mp.set_sharing_strategy(strategy)
        logger.info(
            "Tensor sharing strategy set to %r for %d DataLoader worker(s)",
            strategy,
            num_workers,
        )
    _configured = True


def dataloader_worker_init(worker_id: int) -> None:
    """MONAI's per-worker seeding, with SIGINT ignored in the worker.

    Ctrl+C is a graceful shutdown for the main process (see
    :mod:`spectro_nn.slurm_signals`), which keeps pulling batches until the
    epoch ends. A spawned worker would instead raise ``KeyboardInterrupt`` and
    exit, failing the next fetch; a forked one would log the shutdown once per
    worker. The main process tears the workers down itself.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    monai_worker_init_fn(worker_id)
