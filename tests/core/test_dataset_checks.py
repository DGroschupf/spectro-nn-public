"""Tests for the pure dataset rules in ``core/dataset_checks.py``.

Promoted 1:1 from ``tests/scripts/test_check_dataset.py`` (the root
``check_dataset.py`` script): every rule assertion is re-driven through the
role-based API with a schema whose roles map to the exact legacy key names.
The two tests the promotion inverts/fixes on purpose (``main()`` exiting zero
with errors; the stale hardcoded ``REQUIRED_KEYS``) are gone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectro_nn.core.dataset_checks import (
    ContentPolicy,
    DatasetIssue,
    Severity,
    check_array,
    check_body_mask_non_empty,
    check_normalization_window,
    check_patient_content,
    check_required_keys,
    check_segmentation_labels,
    check_shapes_agree,
    check_value_range_coverage,
    sample_evenly,
)
from tests.conftest import LEGACY_DISK_KEYS, write_npz_patient

_ROLE_KEYS = {
    "target": "true_act_conc",
    "seg": "segmentation",
    "body_mask": "segmentation_body",
}
_REQUIRED = (
    "recon_noisy_act_conc",
    "rho_map",
    "true_act_conc",
    "segmentation",
    "segmentation_body",
)
_POLICY = ContentPolicy(
    allow_all_zero_keys=frozenset({"segmentation", "segmentation_body"})
)
_SMI_RANGE = (287.0, 549.0)
_HU_WINDOW = (-1000.0, 2000.0)
_DENSITY_WINDOW = (0.0, 2.7)


def _arrays(tmp_path: Path, **kw: object) -> dict[str, np.ndarray]:
    """A legacy-keyed patient loaded back as ``{disk key: array}``."""
    path = write_npz_patient(tmp_path / "p.npz", disk_keys=LEGACY_DISK_KEYS, **kw)  # type: ignore[arg-type]
    with np.load(path) as loaded:
        return {k: loaded[k] for k in loaded.files}


def _content(
    tmp_path: Path, policy: ContentPolicy = _POLICY, **kw: object
) -> list[DatasetIssue]:
    return check_patient_content(
        _arrays(tmp_path, **kw), _ROLE_KEYS, policy, split="train", patient="p"
    )


def _codes(issues: list[DatasetIssue]) -> list[str]:
    return [i.code for i in issues]


def test_clean_patient_has_no_issues(tmp_path: Path) -> None:
    arrays = _arrays(tmp_path)
    assert check_required_keys(arrays, _REQUIRED, split="train", patient="p") == []
    shapes = {k: v.shape for k, v in arrays.items()}
    assert check_shapes_agree(shapes, split="train", patient="p") == []
    assert _content(tmp_path) == []


def test_missing_required_key(tmp_path: Path) -> None:
    arrays = _arrays(tmp_path, omit=("target",))
    issues = check_required_keys(arrays, _REQUIRED, split="train", patient="p")
    assert [(i.severity, i.code) for i in issues] == [(Severity.ERROR, "missing_key")]
    assert "true_act_conc" in issues[0].message


def test_shape_mismatch(tmp_path: Path) -> None:
    arrays = _arrays(tmp_path, corrupt={"target": "shape"})
    issues = check_shapes_agree(
        {k: v.shape for k, v in arrays.items()}, split="train", patient="p"
    )
    assert _codes(issues) == ["shape_mismatch"]
    assert "true_act_conc" in issues[0].message


def test_shapes_of_other_rank_are_ignored_by_the_shape_rule(tmp_path: Path) -> None:
    arrays = _arrays(tmp_path, corrupt={"target": "ndim"})
    issues = check_shapes_agree(
        {k: v.shape for k, v in arrays.items()}, split="train", patient="p"
    )
    assert issues == []


def test_wrong_ndim_short_circuits_other_array_checks(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"target": "ndim"})
    assert _codes(issues) == ["wrong_ndim"]
    assert "'true_act_conc' has ndim=2, expected 3" in issues[0].message


def test_nan(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"input_0": "nan"})
    assert _codes(issues) == ["nan"]
    assert "recon_noisy_act_conc" in issues[0].message


def test_inf(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"input_0": "inf"})
    assert _codes(issues) == ["inf"]


def test_all_zero_float_volume(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"target": "zeros"})
    assert _codes(issues) == ["all_zero"]
    assert "true_act_conc" in issues[0].message


def test_all_zero_segmentation_is_exempt_from_the_zero_rule(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"seg": "zeros"})
    assert "all_zero" not in _codes(issues)
    assert _codes(issues) == ["missing_kidney_labels"]
    assert "[2, 3]" in issues[0].message


def test_all_zero_exemption_comes_from_the_policy_not_a_hardcoded_pair(
    tmp_path: Path,
) -> None:
    strict = ContentPolicy(allow_all_zero_keys=frozenset())
    issues = _content(tmp_path, policy=strict, corrupt={"seg": "zeros"})
    assert "all_zero" in _codes(issues)


def test_missing_kidney_labels(tmp_path: Path) -> None:
    issues = _content(tmp_path, kidney_labels=(2, 7))
    assert _codes(issues) == ["missing_kidney_labels"]
    assert "[3]" in issues[0].message


def test_kidney_labels_come_from_the_policy(tmp_path: Path) -> None:
    issues = _content(
        tmp_path,
        policy=ContentPolicy(
            kidney_labels=(2, 7), allow_all_zero_keys=_POLICY.allow_all_zero_keys
        ),
    )
    assert _codes(issues) == ["missing_kidney_labels"]
    assert "[7]" in issues[0].message


def test_kidney_label_rule_can_be_disabled(tmp_path: Path) -> None:
    policy = ContentPolicy(
        require_kidney_labels=False, allow_all_zero_keys=_POLICY.allow_all_zero_keys
    )
    assert _content(tmp_path, policy=policy, corrupt={"seg": "zeros"}) == []


def test_empty_body_mask(tmp_path: Path) -> None:
    issues = _content(tmp_path, corrupt={"body_mask": "zeros"})
    assert _codes(issues) == ["empty_body_mask"]
    assert "segmentation_body" in issues[0].message


def test_body_mask_rule_can_be_disabled(tmp_path: Path) -> None:
    policy = ContentPolicy(
        require_non_empty_body_mask=False,
        allow_all_zero_keys=_POLICY.allow_all_zero_keys,
    )
    assert _content(tmp_path, policy=policy, corrupt={"body_mask": "zeros"}) == []


def test_value_range_gap_is_a_warning_and_off_by_default(tmp_path: Path) -> None:
    assert _content(tmp_path) == []  # default policy: no range check
    policy = ContentPolicy(
        target_value_range=_SMI_RANGE, allow_all_zero_keys=_POLICY.allow_all_zero_keys
    )
    issues = _content(tmp_path, policy=policy)  # target is uniform [0, 40)
    assert [(i.severity, i.code) for i in issues] == [
        (Severity.WARNING, "value_range_gap")
    ]
    assert "[287.0, 549.0]" in issues[0].message


def test_value_range_covered(tmp_path: Path) -> None:
    smi = np.zeros((8, 8, 8), dtype=np.float32)
    smi[1:3, 1:3, 1:3] = 400.0
    assert check_value_range_coverage(smi, _SMI_RANGE, split="train", patient="p") == []


def _window(array: np.ndarray, window: tuple[float, float]) -> list[DatasetIssue]:
    return check_normalization_window(
        array, window, split="train", patient="p", key="rho_map"
    )


def test_normalization_window_fits_the_data(tmp_path: Path) -> None:
    hu = _arrays(tmp_path)["rho_map"]  # uniform [-1000, 2000)
    assert _window(hu, _HU_WINDOW) == []


def test_density_map_under_an_hu_window_collapses(tmp_path: Path) -> None:
    """The reported bug: rho_map is g/mL, the window is HU."""
    rho = np.linspace(0.0, 2.7, 512, dtype=np.float32).reshape(8, 8, 8)
    issues = _window(rho, _HU_WINDOW)
    assert [(i.severity, i.code) for i in issues] == [
        (Severity.ERROR, "norm_window_collapsed")
    ]
    assert "0.09%" in issues[0].message  # 2.7 / 3000 of [0, 1]


def test_air_noise_floor_under_its_own_window_is_not_clipping() -> None:
    """The rho_map case: 80% of voxels below [0, 2.7], each by 1% of the window.

    Air background dithers to -0.0279 g/mL; clamping it onto 0 rectifies noise
    rather than losing signal, so the count-of-clamped-voxels is not the metric.
    """
    rho = np.full((10, 10, 10), -0.0279, dtype=np.float32)
    rho[:4, :, :] = np.linspace(0.0, 2.7, 400, dtype=np.float32).reshape(4, 10, 10)
    assert float(np.count_nonzero(rho < 0.0)) / rho.size > 0.5
    assert _window(rho, _DENSITY_WINDOW) == []


def test_hu_map_under_a_density_window_clips(tmp_path: Path) -> None:
    hu = _arrays(tmp_path)["rho_map"]
    assert _codes(_window(hu, _DENSITY_WINDOW)) == ["norm_window_clipping"]


def test_data_entirely_outside_the_window_reports_both() -> None:
    far = np.full((4, 4, 4), 5000.0, dtype=np.float32)
    assert _codes(_window(far, _DENSITY_WINDOW)) == [
        "norm_window_collapsed",
        "norm_window_clipping",
    ]


def test_normalization_window_is_off_without_a_policy_window(tmp_path: Path) -> None:
    assert _content(tmp_path) == []  # default policy: no clamp window
    policy = ContentPolicy(
        allow_all_zero_keys=_POLICY.allow_all_zero_keys,
        clamp_window_key="rho_map",
        clamp_window=_DENSITY_WINDOW,
    )
    assert _codes(_content(tmp_path, policy=policy)) == ["norm_window_clipping"]


def test_normalization_window_skips_an_absent_or_malformed_key(
    tmp_path: Path,
) -> None:
    policy = ContentPolicy(
        allow_all_zero_keys=_POLICY.allow_all_zero_keys,
        clamp_window_key="not_on_disk",
        clamp_window=_HU_WINDOW,
    )
    assert _content(tmp_path, policy=policy) == []
    policy = ContentPolicy(
        allow_all_zero_keys=_POLICY.allow_all_zero_keys,
        clamp_window_key="rho_map",
        clamp_window=_DENSITY_WINDOW,
    )
    # ndim failure short-circuits: the window rule never sees the array.
    codes = _codes(_content(tmp_path, policy=policy, corrupt={"input_1": "ndim"}))
    assert codes == ["wrong_ndim"]


def test_degenerate_window_and_empty_array_are_no_ops() -> None:
    rho = np.linspace(0.0, 2.7, 64, dtype=np.float32)
    assert _window(rho, (1.0, 1.0)) == []
    assert _window(np.zeros((0,), dtype=np.float32), _DENSITY_WINDOW) == []


def test_severity_lives_on_the_issue_not_in_the_message() -> None:
    err = check_body_mask_non_empty(np.zeros((2, 2, 2)), split="s", patient="p")[0]
    warn = check_value_range_coverage(
        np.zeros((2, 2, 2)), (1.0, 2.0), split="s", patient="p"
    )[0]
    assert err.severity is Severity.ERROR
    assert warn.severity is Severity.WARNING
    assert err.render().startswith("[ERROR] s/p:")
    assert warn.render().startswith("[WARNING] s/p:")


def test_check_array_direct_rules() -> None:
    policy = ContentPolicy()
    good = np.ones((2, 2, 2), dtype=np.float32)
    assert check_array("x", good, policy, split="s", patient="p") == []
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    bad[0, 0, 1] = np.inf
    assert _codes(check_array("x", bad, policy, split="s", patient="p")) == [
        "nan",
        "inf",
    ]


def test_check_segmentation_labels_reports_present_labels() -> None:
    seg = np.zeros((4, 4, 4))
    seg[0] = 2
    issues = check_segmentation_labels(
        seg, (2, 3), split="s", patient="p", key="segmentation"
    )
    assert "[3]" in issues[0].message and "'segmentation'" in issues[0].message


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, []),
        (1, ["a"]),
        (2, ["a", "e"]),
        (3, ["a", "c", "e"]),
        (5, ["a", "b", "c", "d", "e"]),
        (9, ["a", "b", "c", "d", "e"]),
    ],
)
def test_sample_evenly_spans_the_cohort(count: int, expected: list[str]) -> None:
    assert sample_evenly(["e", "c", "a", "d", "b"], count) == expected


class TestNpzSchemaVersion:
    """The NPZ contract version written by spectro is validated."""

    def test_supported_version_is_silent(self) -> None:
        from spectro_nn.core.dataset_checks import (
            SUPPORTED_NPZ_SCHEMA_VERSIONS,
            check_npz_schema_version,
        )

        version = next(iter(SUPPORTED_NPZ_SCHEMA_VERSIONS))
        assert check_npz_schema_version(version, split="train", patient="p") == []

    def test_unversioned_archive_passes(self) -> None:
        from spectro_nn.core.dataset_checks import check_npz_schema_version

        assert check_npz_schema_version(None, split="train", patient="p") == []

    def test_unknown_version_is_an_error(self) -> None:
        from spectro_nn.core.dataset_checks import check_npz_schema_version

        issues = check_npz_schema_version(99, split="val", patient="p")
        assert [(i.severity, i.code) for i in issues] == [
            (Severity.ERROR, "npz_schema_unsupported")
        ]
        assert "99" in issues[0].message
