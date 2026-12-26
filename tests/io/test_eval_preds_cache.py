"""``io.eval_preds_cache``: content keys and the JSON store behind them."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from spectro_nn.io.eval_preds_cache import InputBaselineCache, metric_code_fingerprint


def _arrays() -> list[np.ndarray | None]:
    rng = np.random.default_rng(0)
    return [rng.random((4, 5, 6), dtype=np.float32), np.ones((4, 5, 6)), None]


class TestKey:
    def test_same_content_same_key(self) -> None:
        assert InputBaselineCache.key(_arrays(), 2) == InputBaselineCache.key(
            _arrays(), 2
        )

    def test_one_changed_voxel_is_a_different_key(self) -> None:
        changed = _arrays()
        changed[0][1, 2, 3] += 1e-6  # type: ignore[index]

        assert InputBaselineCache.key(changed, 2) != InputBaselineCache.key(
            _arrays(), 2
        )

    def test_dtype_shape_params_and_absence_all_count(self) -> None:
        base = InputBaselineCache.key(_arrays(), 2)
        as_f64 = _arrays()
        as_f64[0] = as_f64[0].astype(np.float64)  # type: ignore[union-attr]
        reshaped = _arrays()
        reshaped[1] = np.ones((6, 5, 4))
        present = _arrays()
        present[2] = np.zeros((4, 5, 6))

        keys = {
            base,
            InputBaselineCache.key(as_f64, 2),
            InputBaselineCache.key(reshaped, 2),
            InputBaselineCache.key(present, 2),
            InputBaselineCache.key(_arrays(), 3),
        }

        assert len(keys) == 5

    def test_non_contiguous_views_hash_by_content(self) -> None:
        volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
        view = volume[:, ::2]

        assert InputBaselineCache.key([view], 1) == InputBaselineCache.key(
            [np.ascontiguousarray(view)], 1
        )


def test_fingerprint_is_stable_within_a_process() -> None:
    first = metric_code_fingerprint()

    assert first == metric_code_fingerprint()
    assert len(first) == 64


class TestStore:
    def test_round_trip_keeps_nan_and_inf(self, tmp_path: Path) -> None:
        cache = InputBaselineCache(tmp_path / "cache")
        cache.put("k", {"ssim": 0.25, "cnr": float("nan"), "ratio": float("inf")})

        got = cache.get("k")

        assert got is not None
        assert got["ssim"] == 0.25
        assert math.isnan(got["cnr"])
        assert got["ratio"] == float("inf")

    def test_miss_is_none(self, tmp_path: Path) -> None:
        assert InputBaselineCache(tmp_path).get("absent") is None

    def test_unreadable_entries_are_misses(self, tmp_path: Path) -> None:
        (tmp_path / "torn.json").write_text("{", encoding="utf-8")
        (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
        (tmp_path / "text.json").write_text('{"ssim": "high"}', encoding="utf-8")
        cache = InputBaselineCache(tmp_path)

        assert [cache.get(k) for k in ("torn", "list", "text")] == [None] * 3

    def test_unwritable_root_only_costs_the_cache(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("", encoding="utf-8")
        cache = InputBaselineCache(blocker / "cache")

        cache.put("k", {"ssim": 1.0})

        assert cache.get("k") is None

    def test_no_temp_files_are_left_behind(self, tmp_path: Path) -> None:
        cache = InputBaselineCache(tmp_path)
        cache.put("k", {"ssim": 1.0})

        assert [p.name for p in tmp_path.iterdir()] == ["k.json"]
