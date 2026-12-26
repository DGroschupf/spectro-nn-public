"""Start-of-run dataset check (use case).

Runs before any run artifact exists or a tracking run is created, resolves
``data.volumes`` against the split directories through a ``DatasetCheckPort``,
and raises ``DatasetCheckError`` on any ERROR (or WARNING under
``data.check.fail_on_warning``). Memoized per (split paths, schema, mode,
max_patients, policy): an Optuna search reuses one ``Trainer`` across hundreds
of trials on the same dataset.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from spectro_nn.config.experiment import DataCheckMode, DatasetSchema, ExperimentConfig
from spectro_nn.core.dataset_checks import (
    ContentPolicy,
    DatasetIssue,
    Severity,
    SplitInspection,
)
from spectro_nn.ports.dataset_check_port import DatasetCheckPort

logger = logging.getLogger(__name__)

_SPLIT_ATTRS: dict[str, str] = {
    "train": "train_path",
    "val": "val_path",
    "eval": "eval_path",
}


@dataclass(frozen=True)
class DatasetCheckReport:
    """Outcome of one dataset check."""

    mode: str
    schema_fingerprint: str
    role_keys: dict[str, str]
    splits_checked: tuple[str, ...]
    patients_seen: dict[str, int]
    patients_content_checked: dict[str, int]
    issues: tuple[DatasetIssue, ...]

    @property
    def errors(self) -> tuple[DatasetIssue, ...]:
        """Issues that block training."""
        return tuple(i for i in self.issues if i.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[DatasetIssue, ...]:
        """Issues that block training only under ``data.check.fail_on_warning``."""
        return tuple(i for i in self.issues if i.severity is Severity.WARNING)

    @property
    def ok(self) -> bool:
        """Whether the check found no error."""
        return not self.errors

    def render(self, max_per_code: int = 5) -> str:
        """Human-readable report: resolved schema first, then issues by split/code."""
        lines = [f"Dataset check (mode={self.mode}, schema={self.schema_fingerprint})"]
        lines.append("  role -> disk key")
        for role, key in self.role_keys.items():
            lines.append(f"    {role:<12} {key}")
        for split in self.splits_checked:
            seen = self.patients_seen.get(split, 0)
            checked = self.patients_content_checked.get(split, 0)
            split_issues = [i for i in self.issues if i.split == split]
            n_err = sum(i.severity is Severity.ERROR for i in split_issues)
            n_warn = len(split_issues) - n_err
            lines.append(
                f"  {split}: {seen} patients, {checked} content-checked, "
                f"{n_err} errors, {n_warn} warnings"
            )
            lines.extend(_render_grouped(split_issues, max_per_code))
        if self.errors:
            lines.append(
                "  Fix the dataset or data.volumes; "
                "bypass with data.check.mode=keys / off."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """JSON-ready form, as written to ``checkpoints/data_check.json``."""
        return {
            "mode": self.mode,
            "schema_fingerprint": self.schema_fingerprint,
            "role_keys": dict(self.role_keys),
            "splits_checked": list(self.splits_checked),
            "patients_seen": dict(self.patients_seen),
            "patients_content_checked": dict(self.patients_content_checked),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "issues": [
                {**asdict(i), "severity": i.severity.value} for i in self.issues
            ],
        }


def _render_grouped(issues: list[DatasetIssue], max_per_code: int) -> list[str]:
    lines: list[str] = []
    by_code: dict[str, list[DatasetIssue]] = {}
    for issue in issues:
        by_code.setdefault(issue.code, []).append(issue)
    for code, group in by_code.items():
        lines.append(f"    {code} ({len(group)})")
        for issue in group[:max_per_code]:
            lines.append(f"      {issue.render()}")
        if len(group) > max_per_code:
            lines.append(f"      … and {len(group) - max_per_code} more")
    return lines


class DatasetCheckError(RuntimeError):
    """Raised when the dataset check finds a blocking issue."""

    def __init__(self, report: DatasetCheckReport) -> None:
        self.report = report
        counts = Counter(i.code for i in report.errors)
        summary = ", ".join(f"{code}×{n}" for code, n in counts.most_common())
        super().__init__(
            f"Dataset check failed ({len(report.errors)} errors: {summary})\n"
            + report.render()
        )


# ---------------------------------------------------------------------------
# Core entry points
# ---------------------------------------------------------------------------


def inspect_splits(
    splits: Mapping[str, Path],
    schema: DatasetSchema,
    port: DatasetCheckPort,
    *,
    mode: str = DataCheckMode.SCHEMA,
    max_patients: int = 8,
    policy: ContentPolicy | None = None,
) -> DatasetCheckReport:
    """Inspect every split in ``splits`` and return a report (never raises)."""
    policy = policy or ContentPolicy(allow_all_zero_keys=schema.categorical_disk_keys())
    results: list[SplitInspection] = [
        port.inspect_split(
            split,
            Path(root),
            schema,
            mode=str(mode),
            max_patients=max_patients,
            policy=policy,
        )
        for split, root in splits.items()
    ]
    return DatasetCheckReport(
        mode=str(mode),
        schema_fingerprint=schema.fingerprint(),
        role_keys=schema.describe(),
        splits_checked=tuple(splits),
        patients_seen={r.split: r.patients_seen for r in results},
        patients_content_checked={r.split: r.patients_content_checked for r in results},
        issues=tuple(i for r in results for i in r.issues),
    )


def raise_for_report(
    report: DatasetCheckReport, *, fail_on_warning: bool = False
) -> None:
    """Raise ``DatasetCheckError`` when the report is blocking."""
    if report.errors or (fail_on_warning and report.warnings):
        raise DatasetCheckError(report)


def policy_from_config(config: ExperimentConfig) -> ContentPolicy:
    """Build the content policy from ``data.check`` + ``cropping``."""
    check = config.data.check
    schema = config.data.schema
    if check.allow_all_zero_roles is None:
        allow = schema.categorical_disk_keys()
    else:
        roles = schema.role_map()
        allow = frozenset(roles[r] for r in check.allow_all_zero_roles if r in roles)
    window_key, window = _clamp_window(config)
    return ContentPolicy(
        kidney_labels=tuple(int(x) for x in config.cropping.kidney_labels),
        require_kidney_labels=check.require_kidney_labels,
        require_non_empty_body_mask=check.require_non_empty_body_mask,
        allow_all_zero_keys=allow,
        target_value_range=check.target_value_range,
        clamp_window_key=window_key,
        clamp_window=window,
    )


def _clamp_window(
    config: ExperimentConfig,
) -> tuple[str | None, tuple[float, float] | None]:
    """The CT clamp key + window, but only when it really reaches the pipeline.

    Mirrors ``_append_input_normalization``: the window applies to an *input*
    key that is not categorical; configured for any other key it is a no-op and
    there is nothing to check.
    """
    ct = config.input_normalization.ct
    schema = config.data.schema
    if not ct.enabled or ct.key not in schema.input:
        return None, None
    if ct.key in schema.categorical_disk_keys():
        return None, None
    return ct.key, (ct.min_val, ct.max_val)


def split_paths_from_config(
    config: ExperimentConfig, splits: list[str] | None = None
) -> dict[str, Path]:
    """``{split: directory}`` for the configured (or requested) splits.

    The TEST split is added automatically when the run will actually score it
    (``evaluation.final_test_after_training``). The shipped data configs list
    only ``[train, val]``, so while ``base.yaml`` was evaluating the test split
    after every run, the split producing the held-out numbers was the one the
    precheck never inspected. Adding it unconditionally instead would demand a
    test directory from projects that never touch one.
    """
    chosen = list(splits) if splits is not None else list(config.data.check.splits)
    if splits is None and config.evaluation.final_test_after_training:
        chosen = [*chosen, *(s for s in ("eval",) if s not in chosen)]
    paths: dict[str, Path] = {}
    for split in chosen:
        value = getattr(config.data, _SPLIT_ATTRS[split])
        if value is not None:
            paths[split] = Path(value)
    return paths


_CACHE: dict[tuple[object, ...], DatasetCheckReport] = {}


def reset_precheck_cache() -> None:
    """Forget memoized reports, so the next run re-reads the dataset."""
    _CACHE.clear()


def run_dataset_precheck(
    config: ExperimentConfig,
    port: DatasetCheckPort | None,
    *,
    splits: list[str] | None = None,
    force: bool = False,
) -> DatasetCheckReport | None:
    """Run the configured dataset check; ``None`` when off or unwired.

    Raises ``DatasetCheckError`` on any ERROR (and on WARNINGs under
    ``data.check.fail_on_warning``). Results are memoized so a search reusing
    one ``Trainer`` pays for the check once per dataset/schema.
    """
    check = config.data.check
    if str(check.mode) == DataCheckMode.OFF:
        return None
    if port is None:
        logger.warning(
            "Dataset check skipped: no DatasetCheckPort wired (data.check.mode=%s).",
            check.mode,
        )
        return None
    schema = config.data.schema
    paths = split_paths_from_config(config, splits)
    policy = policy_from_config(config)
    key: tuple[object, ...] = (
        tuple(sorted((s, str(p)) for s, p in paths.items())),
        schema.fingerprint(),
        str(check.mode),
        check.max_patients,
        policy,
        check.fail_on_warning,
    )
    report = None if force else _CACHE.get(key)
    if report is None:
        report = inspect_splits(
            paths,
            schema,
            port,
            mode=check.mode,
            max_patients=check.max_patients,
            policy=policy,
        )
        _CACHE[key] = report
    raise_for_report(report, fail_on_warning=check.fail_on_warning)
    return report
