"""Port for inspecting a dataset split against a volume schema."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from spectro_nn.config.experiment import DatasetSchema
from spectro_nn.core.dataset_checks import ContentPolicy, SplitInspection


@runtime_checkable
class DatasetCheckPort(Protocol):
    """Contract for the start-of-run dataset check.

    Implementations own layout discovery and I/O (which archive holds which
    member, header-only shapes, loading sampled arrays) and feed the pure
    rules in ``spectro_nn.core.dataset_checks``. They must see exactly the
    patient set the data adapter will load, so a patient the adapter would
    drop is reported here instead of vanishing.
    """

    def inspect_split(
        self,
        split: str,
        root: Path,
        schema: DatasetSchema,
        *,
        mode: str,
        max_patients: int,
        policy: ContentPolicy,
    ) -> SplitInspection:
        """Inspect one split directory.

        ``mode`` is ``keys`` (layout + required keys on every patient),
        ``schema`` (``keys`` + shapes on every patient + content rules on an
        evenly spaced sample of ``max_patients``) or ``full`` (content rules
        on every patient).
        """
        ...
