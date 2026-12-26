"""On-disk cache of the ``input_*`` baseline metrics ``eval-preds`` reports.

The baseline scores a sample's model *input* against its target. It depends on
the test set alone — every model evaluated on the same files gets the same
numbers — yet each run recomputed it, half the metric work of every sample.

An entry is keyed on the bytes of every array the baseline reads, the
parameters that shape it, and a fingerprint of the metric code plus the
numeric libraries under it. A change to any of those is a cache miss, never a
stale number; the cost of a miss is one recomputation.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

_LIBRARIES = ("torch", "numpy", "scipy", "scikit-image")
"""Distributions whose numerics the baseline metrics run through."""


@functools.cache
def metric_code_fingerprint() -> str:
    """Digest of ``spectro_nn.core`` (all metric math lives there) and libraries.

    Read once per process: every entry of one run shares it.
    """
    import spectro_nn.core

    root = Path(spectro_nn.core.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    for dist in _LIBRARIES:
        try:
            version = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            version = "absent"
        digest.update(f"{dist}={version}".encode())
    return digest.hexdigest()


class InputBaselineCache:
    """JSON files under ``root``, one per baseline, named by content key.

    Plain picklable state, so ``eval-preds`` workers each get a copy; entries
    are written atomically, so concurrent workers never read a torn file.
    """

    def __init__(self, root: Path) -> None:
        """Cache entries live directly under ``root`` (created on first write)."""
        self.root = Path(root)

    @staticmethod
    def key(arrays: list[np.ndarray | None], *params: object) -> str:
        """Content key over ``arrays`` (dtype, shape and bytes) and ``params``."""
        digest = hashlib.sha256(metric_code_fingerprint().encode())
        digest.update(repr(params).encode())
        for arr in arrays:
            if arr is None:
                digest.update(b"<none>")
                continue
            contiguous = np.ascontiguousarray(arr)
            digest.update(f"{contiguous.dtype.str}{contiguous.shape}".encode())
            digest.update(memoryview(contiguous).cast("B"))
        return digest.hexdigest()

    def get(self, key: str) -> dict[str, float] | None:
        """The stored metrics for ``key``, or ``None`` on a miss or a bad file."""
        try:
            data = json.loads((self.root / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            return {
                str(k): float("nan") if v is None else float(v) for k, v in data.items()
            }
        except (TypeError, ValueError):
            return None

    def put(self, key: str, metrics: dict[str, float]) -> None:
        """Store ``metrics`` under ``key``; a failed write only costs the cache.

        NaN is stored as ``null`` — strict JSON has no NaN.
        """
        payload = {k: (None if math.isnan(v) else v) for k, v in metrics.items()}
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        except OSError:
            return
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            tmp.replace(self.root / f"{key}.json")
        except OSError:
            tmp.unlink(missing_ok=True)
