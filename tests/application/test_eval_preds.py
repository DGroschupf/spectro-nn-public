"""``application.eval_preds``: a folder of prediction NPZs -> metrics payload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spectro_nn.application import eval_preds
from spectro_nn.application.eval_preds_format import convert_to_evaluator_format
from spectro_nn.core.metrics.objective import (
    aggregate_objective_terms,
    compute_objective_terms,
    lesion_each_case_sums,
    lesion_each_organ_block,
)

_SHAPE = (8, 8, 8)


def _scene() -> dict[str, np.ndarray]:
    """A body with a kidney block and a lesion, target == prediction."""
    target = np.full(_SHAPE, 1.0, dtype=np.float32)
    target[0:3, 0:3, 0:3] = 4.0  # kidney
    target[5:7, 5:7, 5:7] = 6.0  # lesion
    seg = np.zeros(_SHAPE, dtype=np.int16)
    seg[0:3, 0:3, 0:3] = 2  # TotalSegmentator kidney label
    body = np.ones(_SHAPE, dtype=np.uint8)
    lesion_map = np.zeros(_SHAPE, dtype=np.int16)
    lesion_map[0:3, 0:3, 0:3] = 1
    lesion_map[5:7, 5:7, 5:7] = 3
    return {
        "inference": target.copy(),
        "target": target,
        "segmentation": seg,
        "segmentation_body": body,
        "lesion_maps": lesion_map,
        "recon_noisy_act_conc": target * 0.5,
    }


def _write(path: Path, **overrides: object) -> Path:
    arrays = _scene()
    for key, value in overrides.items():
        if value is None:
            arrays.pop(key, None)
        else:
            arrays[key] = np.asarray(value)
    np.savez(path, **arrays)
    return path


class TestDiscoverPredictionFiles:
    def test_missing_folder_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            eval_preds.discover_prediction_files(tmp_path / "nope")

    def test_folder_without_npz_raises(self, tmp_path: Path) -> None:
        (tmp_path / "readme.txt").write_text("x")
        with pytest.raises(FileNotFoundError, match="No NPZ"):
            eval_preds.discover_prediction_files(tmp_path)

    def test_finds_nested_archives_sorted(self, tmp_path: Path) -> None:
        (tmp_path / "b").mkdir()
        for name in ("b/z_pred.npz", "a_pred.npz", "m_pred.npz"):
            _write(tmp_path / name)

        found = eval_preds.discover_prediction_files(tmp_path)

        # Sorted by full path: the nested "b/z_pred.npz" comes before "m_pred.npz".
        assert [p.name for p in found] == ["a_pred.npz", "z_pred.npz", "m_pred.npz"]


class TestSampleMetrics:
    def test_perfect_prediction_scores_the_headline_metrics(
        self, tmp_path: Path
    ) -> None:
        metrics = eval_preds._compute_preds_sample_metrics(
            _write(tmp_path / "p.npz"), cnr_dilation_radius=1
        )

        assert metrics["file"] == str(tmp_path / "p.npz")
        assert metrics["nmae_body"] == pytest.approx(0.0)
        assert metrics["rc_map_kidney"] == pytest.approx(1.0)
        assert metrics["rc_map_lesion"] == pytest.approx(1.0)
        # The input (half the target) is scored as well, under its own prefix.
        assert metrics["input_rc_map_kidney"] == pytest.approx(0.5)
        assert metrics["input_nmae_body"] > 0.0

    def test_without_an_input_volume_no_input_metrics_are_emitted(
        self, tmp_path: Path
    ) -> None:
        metrics = eval_preds._compute_preds_sample_metrics(
            _write(tmp_path / "p.npz", recon_noisy_act_conc=None),
            cnr_dilation_radius=1,
        )
        assert not [k for k in metrics if k.startswith("input_")]

    @pytest.mark.parametrize("missing", ["inference", "target", "segmentation"])
    def test_missing_required_key_raises_naming_it(
        self, tmp_path: Path, missing: str
    ) -> None:
        path = _write(tmp_path / "p.npz", **{missing: None})
        with pytest.raises(ValueError, match="Missing required NPZ keys"):
            eval_preds._compute_preds_sample_metrics(path, cnr_dilation_radius=1)

    def test_smi_map_only_archive_is_found_by_the_fallback(
        self, tmp_path: Path
    ) -> None:
        # The intermittent cohort ships its ground truth only as smi_map;
        # the fallback used to know just target/true_act_conc and failed every
        # archive of it.
        target = _scene()["target"]
        path = _write(tmp_path / "p.npz", target=None, smi_map=target)
        metrics = eval_preds._compute_preds_sample_metrics(path, cnr_dilation_radius=1)
        assert metrics["nmae_body"] == pytest.approx(0.0, abs=1e-6)

    def test_pinned_target_key_wins_over_the_aliases(self, tmp_path: Path) -> None:
        # Both present: the alias order would score against true_act_conc,
        # the pin must score against the smi_map the run trained on.
        target = _scene()["target"]
        path = _write(
            tmp_path / "p.npz", target=None, true_act_conc=target * 2, smi_map=target
        )
        pinned = eval_preds._compute_preds_sample_metrics(
            path, cnr_dilation_radius=1, target_key="smi_map"
        )
        guessed = eval_preds._compute_preds_sample_metrics(path, cnr_dilation_radius=1)
        assert pinned["nmae_body"] == pytest.approx(0.0, abs=1e-6)
        assert guessed["nmae_body"] > 0.1

    def test_missing_pinned_target_key_is_named(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "p.npz")
        with pytest.raises(ValueError, match=r"\['smi_map'\]"):
            eval_preds._compute_preds_sample_metrics(
                path, cnr_dilation_radius=1, target_key="smi_map"
            )

    def test_pinned_input_key_selects_the_baseline_volume(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "p.npz", recon_act_conc=_scene()["target"])
        metrics = eval_preds._compute_preds_sample_metrics(
            path, cnr_dilation_radius=1, input_key="recon_act_conc"
        )
        assert metrics["input_nmae_body"] == pytest.approx(0.0, abs=1e-6)

    def _captured_pred(
        self, monkeypatch: pytest.MonkeyPatch, path: Path
    ) -> torch.Tensor:
        seen: list[torch.Tensor] = []

        def capture(pred: torch.Tensor, *_args: object) -> dict[str, float]:
            seen.append(pred)
            return {}

        monkeypatch.setattr(eval_preds, "volume_metrics", capture)
        eval_preds._compute_preds_sample_metrics(path, cnr_dilation_radius=1)
        return seen[0]

    def test_target_scale_is_applied_to_a_normalised_archive(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "p.npz", inference_target_scale=2.0)
        pred = self._captured_pred(monkeypatch, path)
        assert float(pred.max()) == pytest.approx(12.0)

    def test_target_scale_is_skipped_once_the_archive_is_denormalised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(
            tmp_path / "p.npz", inference_target_scale=2.0, inference_denormalized=True
        )
        pred = self._captured_pred(monkeypatch, path)
        assert float(pred.max()) == pytest.approx(6.0)


class TestAggregate:
    def test_mean_std_and_n_skip_nan_and_non_scalars(self) -> None:
        samples: list[dict[str, object]] = [
            {"file": "a", "nmae": 0.2, "rc": 1.0, "flag": "x"},
            {"file": "b", "nmae": 0.4, "rc": float("nan")},
            {"file": "c", "nmae": 0.6},
        ]

        out = eval_preds._aggregate_preds_metrics(samples)

        assert set(out) == {"nmae", "rc"}
        assert out["nmae"] == {
            "mean": pytest.approx(0.4),
            "std": pytest.approx(np.std([0.2, 0.4, 0.6])),
            "n": 3,
        }
        assert out["rc"]["n"] == 1
        assert out["rc"]["mean"] == pytest.approx(1.0)

    def test_all_nan_metric_reports_nan_with_n_zero(self) -> None:
        out = eval_preds._aggregate_preds_metrics([{"file": "a", "rc": float("nan")}])
        assert out["rc"]["n"] == 0
        assert np.isnan(out["rc"]["mean"])


class TestEvaluatePredictionFolder:
    def test_one_broken_archive_is_reported_and_the_rest_evaluate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = [tmp_path / f"{n}.npz" for n in ("a", "bad", "c")]

        def fake(path: Path, _radius: int, **_keys: object) -> dict[str, object]:
            if path.name == "bad.npz":
                msg = "corrupt archive"
                raise ValueError(msg)
            return {"file": str(path), "nmae_body": 0.1}

        monkeypatch.setattr(eval_preds, "_compute_preds_sample_metrics", fake)
        lines: list[tuple[str, bool]] = []

        payload = eval_preds.evaluate_prediction_folder(
            files, cnr_dilation_radius=1, on_progress=lambda m, e: lines.append((m, e))
        )

        assert payload["n_samples"] == 2
        assert payload["n_errors"] == 1
        assert payload["errors"] == ["bad.npz: corrupt archive"]
        assert payload["aggregated"]["nmae_body"]["n"] == 2
        assert [e for _, e in lines] == [False, True, False]
        assert lines[1][0].startswith("[2/3] ERROR bad.npz")
        assert lines[0][0].startswith("[1/3] a.npz  nmae_body=0.1000")

    def test_nothing_evaluated_is_a_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(_path: Path, _radius: int, **_keys: object) -> dict[str, object]:
            msg = "no"
            raise OSError(msg)

        monkeypatch.setattr(eval_preds, "_compute_preds_sample_metrics", broken)
        with pytest.raises(RuntimeError, match="No samples evaluated"):
            eval_preds.evaluate_prediction_folder(
                [tmp_path / "a.npz"], cnr_dilation_radius=1
            )

    def test_end_to_end_on_real_archives(self, tmp_path: Path) -> None:
        files = [_write(tmp_path / f"{n}_pred.npz") for n in ("p1", "p2")]

        payload = eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

        assert payload["n_samples"] == 2 and payload["n_errors"] == 0
        assert payload["aggregated"]["rc_map_kidney"]["mean"] == pytest.approx(1.0)


class TestWriteEvaluatorOutputs:
    def _payload(self, tmp_path: Path) -> dict[str, object]:
        files = [_write(tmp_path / "p1_pred.npz")]
        return eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

    def test_metrics_json_name_is_kept_and_records_land_beside_it(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "eval" / "metrics.json"

        payload_path, metrics_path, records_path = eval_preds.write_evaluator_outputs(
            self._payload(tmp_path), out
        )

        assert payload_path == out
        assert metrics_path == out
        assert records_path == out.parent / "per_sample_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        assert metrics["paths"]["per_sample_metrics_path"] == str(records_path)
        assert metrics["paths"]["inference_output_dir"] == str(out.parent)
        assert len(json.loads(records_path.read_text())) == 1

    def test_any_other_name_is_honoured_for_the_flat_payload(
        self, tmp_path: Path
    ) -> None:
        """``--output PATH`` used to be silently discarded unless it was
        literally named metrics.json, so the documented re-score workflow
        produced no file and the per-archive error list never reached disk."""
        out = tmp_path / "eval" / "summary.json"

        payload_path, metrics_path, records_path = eval_preds.write_evaluator_outputs(
            self._payload(tmp_path), out
        )

        assert payload_path == out
        assert out.is_file()
        written = json.loads(out.read_text())
        assert {"n_samples", "n_errors", "aggregated", "per_sample"} <= set(written)
        # The evaluator-format pair keeps its fixed names but moves into its own
        # directory, so it cannot overwrite an Evaluator's metrics.json sitting
        # beside the requested output.
        assert metrics_path.parent != out.parent
        assert records_path.is_file()

    def test_an_existing_evaluator_metrics_json_is_not_clobbered(
        self, tmp_path: Path
    ) -> None:
        target_dir = tmp_path / "eval"
        target_dir.mkdir()
        original = target_dir / "metrics.json"
        original.write_text('{"EVALUATOR_ORIGINAL": true}')

        eval_preds.write_evaluator_outputs(
            self._payload(tmp_path), target_dir / "rescore_metrics.json"
        )

        assert json.loads(original.read_text()) == {"EVALUATOR_ORIGINAL": True}


def _imperfect() -> np.ndarray:
    """A prediction with an under-recovered lesion and a hot spot in plain tissue."""
    pred = _scene()["target"].copy()
    pred[5:7, 5:7, 5:7] = 3.0  # lesion at RC 0.5
    pred[3, 3, 3] = 5.0  # overshoot where the lesion map is 0
    return pred


def _evaluator_case(volume: np.ndarray, params: dict[str, float]):  # noqa: ANN202
    """The evaluator's per-case objective terms for one volume of the scene."""
    scene = _scene()

    def t5(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)[np.newaxis, np.newaxis])

    (case,) = compute_objective_terms(
        t5(volume.astype(np.float32)),
        t5(scene["target"]),
        t5(scene["segmentation_body"]).float(),
        t5(scene["lesion_maps"]),
        min_lesion_voxels=int(params["lesion_min_voxels"]),
    )
    return case


def _sums(case: object, params: dict[str, float]) -> dict[str, float]:
    return lesion_each_case_sums(
        case,  # type: ignore[arg-type]
        size_weight_exponent=params["lesion_size_weight_exponent"],
        min_volume_ml=params["lesion_min_volume_ml"],
        degenerate_case_penalty=params["degenerate_case_penalty"],
    )


class TestObjectiveTerms:
    """The search objective's blocks, scored with the evaluator's own functions.

    ``eval-preds`` used to emit none of them: ``overshoot_other`` was computed
    but had no evaluator-format mapping, and ``lesion_each`` and the cohort
    ``objective_terms`` existed only on the evaluator path, so a re-scored
    test set had no spill-out term and no objective.
    """

    def test_per_case_blocks_equal_the_evaluator_functions(
        self, tmp_path: Path
    ) -> None:
        params = eval_preds.default_objective_params()
        path = _write(tmp_path / "p.npz", inference=_imperfect())

        metrics = eval_preds._compute_preds_sample_metrics(path, cnr_dilation_radius=1)

        pred_case = _evaluator_case(_imperfect(), params)
        input_case = _evaluator_case(_scene()["recon_noisy_act_conc"], params)
        for name, value in _sums(pred_case, params).items():
            assert metrics[f"lesion_each_{name}"] == pytest.approx(value)
        for name, value in _sums(input_case, params).items():
            assert metrics[f"input_lesion_each_{name}"] == pytest.approx(value)
        # The lesion is scored (8 voxels = the default floor) at RC 0.5.
        assert metrics["lesion_each_n"] == 1.0
        assert metrics["lesion_each_rc_absdev_wsum"] > 0.0
        # The suite's overshoot is the objective's false_positive term.
        assert metrics["overshoot_other"] == pytest.approx(
            pred_case.values["false_positive"]
        )
        assert metrics["overshoot_other"] > 0.0

    def test_payload_carries_the_cohort_terms_and_stays_json(
        self, tmp_path: Path
    ) -> None:
        params = eval_preds.default_objective_params()
        files = [
            _write(tmp_path / "a_pred.npz", inference=_imperfect()),
            _write(tmp_path / "b_pred.npz"),
        ]

        payload = eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

        aggregate = {
            "size_weight_exponent": params["lesion_size_weight_exponent"],
            "min_volume_ml": params["lesion_min_volume_ml"],
            "degenerate_case_penalty": params["degenerate_case_penalty"],
        }
        expected = aggregate_objective_terms(
            [
                _evaluator_case(_imperfect(), params),
                _evaluator_case(_scene()["target"], params),
            ],
            **aggregate,
        )
        assert payload["objective_terms"] == pytest.approx(expected, nan_ok=True)
        assert "input_objective_terms" in payload
        assert payload["objective_params"] == params
        assert all(
            eval_preds._OBJECTIVE_CASES not in s  # type: ignore[operator]
            for s in payload["per_sample"]  # type: ignore[union-attr]
        )
        json.dumps(payload)

    def test_preset_parameters_reach_the_terms(self, tmp_path: Path) -> None:
        # A floor above the lesion's 8 voxels drops it from lesion_each.
        params = {**eval_preds.default_objective_params(), "lesion_min_voxels": 9.0}
        payload = eval_preds.evaluate_prediction_folder(
            [_write(tmp_path / "a_pred.npz", inference=_imperfect())],
            cnr_dilation_radius=1,
            objective_params=params,
        )
        (sample,) = payload["per_sample"]  # type: ignore[misc]
        assert sample["lesion_each_n"] == 0.0
        assert sample["lesion_each_n_excluded"] == 1.0
        assert payload["objective_terms"]["lesion_each_n_excluded"] == 1.0  # type: ignore[index]

    def test_evaluator_format_has_the_objective_blocks(self, tmp_path: Path) -> None:
        files = [
            _write(tmp_path / "a_pred.npz", inference=_imperfect()),
            _write(tmp_path / "b_pred.npz"),
        ]
        payload = eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

        metrics, records = convert_to_evaluator_format(payload)

        first = payload["per_sample"][0]  # type: ignore[index]
        assert records[0]["output"]["other"]["overshoot"] == pytest.approx(
            first["overshoot_other"]
        )
        assert records[0]["output"]["lesion_each"]["rc_absdev_wsum"] == pytest.approx(
            first["lesion_each_rc_absdev_wsum"]
        )
        assert records[0]["input"]["lesion_each"]["weight_sum"] == pytest.approx(
            first["input_lesion_each_weight_sum"]
        )
        assert metrics["objective_terms"] == payload["objective_terms"]
        assert metrics["input_objective_terms"] == payload["input_objective_terms"]
        # The cohort block, not a mean of per-case numerators, as the
        # evaluator's metrics.json carries it.
        block = metrics["organ_metrics"]["lesion_each"]
        out_block = lesion_each_organ_block(payload["objective_terms"])  # type: ignore[arg-type]
        in_block = lesion_each_organ_block(payload["input_objective_terms"])  # type: ignore[arg-type]
        assert block["rc_absdev"]["output"] == pytest.approx(
            payload["objective_terms"]["lesion_each_rc"]  # type: ignore[index]
        )
        assert block["rc_absdev"]["delta"] == pytest.approx(
            out_block["rc_absdev"] - in_block["rc_absdev"]
        )
        assert "output" not in block["rc_absdev_wsum"]
        assert "output_std" in block["rc_absdev_wsum"]

    def test_a_payload_without_objective_terms_converts_as_before(self) -> None:
        payload = {"per_sample": [{"file": "/x/p_pred.npz", "nmae_body": 0.1}]}
        metrics, _ = convert_to_evaluator_format(payload)
        assert "objective_terms" not in metrics
        assert "lesion_each" not in metrics["organ_metrics"]


class TestCaseIds:
    """Per-sample records name the case, so they join the evaluator's records."""

    def test_a_flat_folder_names_each_case_by_its_stem(self, tmp_path: Path) -> None:
        folder = tmp_path / "test"
        folder.mkdir()
        files = [_write(folder / f"patient-00{i}_x-t24_pred.npz") for i in (1, 2)]
        payload = eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

        _, records = convert_to_evaluator_format(payload)

        # Not the folder's name ("test") for every case, and without "_pred".
        assert [r["patient_id"] for r in records] == [
            "patient-001_x-t24",
            "patient-002_x-t24",
        ]

    def test_per_patient_subfolders_name_the_patient(self, tmp_path: Path) -> None:
        files = []
        for patient in ("patient-001", "patient-002"):
            (tmp_path / "preds" / patient).mkdir(parents=True)
            files.append(_write(tmp_path / "preds" / patient / "volume_pred.npz"))
        payload = eval_preds.evaluate_prediction_folder(files, cnr_dilation_radius=1)

        _, records = convert_to_evaluator_format(payload)

        assert [r["patient_id"] for r in records] == ["patient-001", "patient-002"]


def _without_file(payload: dict[str, object]) -> list[dict[str, object]]:
    """Per-sample metrics as JSON would carry them (NaN made comparable)."""
    return json.loads(
        json.dumps(payload["per_sample"], default=str).replace("NaN", "null")
    )


class TestInputBaselineCache:
    """The model-independent ``input_*`` block is scored once per test file."""

    @pytest.fixture
    def scored(self, monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
        seen: list[torch.Tensor] = []
        real = eval_preds.volume_metrics

        def counting(vol: torch.Tensor, *args: object) -> dict[str, float]:
            seen.append(vol)
            return real(vol, *args)  # type: ignore[arg-type]

        monkeypatch.setattr(eval_preds, "volume_metrics", counting)
        return seen

    def test_second_run_reuses_the_baseline_and_reports_the_same_numbers(
        self, tmp_path: Path, scored: list[torch.Tensor]
    ) -> None:
        # Distinct inputs: identical archives would share one entry already.
        files = [
            _write(tmp_path / "p1_pred.npz"),
            _write(tmp_path / "p2_pred.npz", recon_noisy_act_conc=_scene()["target"]),
        ]
        cache = eval_preds.InputBaselineCache(tmp_path / "cache")

        cold = eval_preds.evaluate_prediction_folder(files, 1, input_cache=cache)
        cold_calls = len(scored)
        warm = eval_preds.evaluate_prediction_folder(files, 1, input_cache=cache)

        assert cold_calls == 4  # prediction + input per file
        assert len(scored) - cold_calls == 2  # prediction only
        assert _without_file(warm) == _without_file(cold)

    def test_a_changed_input_misses_the_cache(
        self, tmp_path: Path, scored: list[torch.Tensor]
    ) -> None:
        cache = eval_preds.InputBaselineCache(tmp_path / "cache")
        eval_preds.evaluate_prediction_folder(
            [_write(tmp_path / "p_pred.npz")], 1, input_cache=cache
        )
        noisier = _write(
            tmp_path / "q_pred.npz", recon_noisy_act_conc=_scene()["target"] * 0.6
        )
        calls_before = len(scored)

        payload = eval_preds.evaluate_prediction_folder([noisier], 1, input_cache=cache)

        assert len(scored) - calls_before == 2
        (sample,) = payload["per_sample"]  # type: ignore[misc]
        assert sample["input_rc_body"] == pytest.approx(0.6)

    def test_without_a_cache_the_baseline_is_always_recomputed(
        self, tmp_path: Path, scored: list[torch.Tensor]
    ) -> None:
        files = [_write(tmp_path / "p_pred.npz")]

        eval_preds.evaluate_prediction_folder(files, 1)
        eval_preds.evaluate_prediction_folder(files, 1)

        assert len(scored) == 4


class TestWorkers:
    def test_explicit_count_is_capped_by_the_file_count(self) -> None:
        assert eval_preds.resolve_workers(8, 3) == 3
        assert eval_preds.resolve_workers(2, 10) == 2

    def test_auto_takes_half_the_cores_within_free_memory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Memory:
            available = 7 * 2**30

        monkeypatch.setattr(eval_preds.os, "cpu_count", lambda: 16)
        monkeypatch.setattr(eval_preds.psutil, "virtual_memory", _Memory)

        # 8 cores' worth, but 7 GiB holds only two 3 GiB workers.
        assert eval_preds.resolve_workers(0, 50) == 2
        _Memory.available = 1 * 2**30
        assert eval_preds.resolve_workers(0, 50) == 1

    def test_pool_processes_split_the_cores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each worker gets its share of the cores, not a pool as wide as the host."""
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        monkeypatch.setattr(eval_preds.os, "cpu_count", lambda: 64)

        assert eval_preds.worker_threads(32) == 2
        assert eval_preds.worker_threads(100) == 1

    def test_explicit_omp_threads_win(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "2")

        assert eval_preds.worker_threads(4) is None

    @pytest.mark.slow
    def test_process_pool_gives_the_single_process_payload(
        self, tmp_path: Path
    ) -> None:
        """Order, values and the error list are the same for any worker count."""
        files = [_write(tmp_path / f"p{i}_pred.npz") for i in range(3)]
        files.insert(1, tmp_path / "broken_pred.npz")
        files[1].write_bytes(b"not a zip")

        single = eval_preds.evaluate_prediction_folder(files, 1, workers=1)
        pooled = eval_preds.evaluate_prediction_folder(files, 1, workers=2)

        assert _without_file(pooled) == _without_file(single)
        assert pooled["errors"] == single["errors"]
        assert pooled["n_errors"] == 1
        # The per-case objective terms cross the process boundary intact.
        assert pooled["objective_terms"] == single["objective_terms"]
        assert pooled["input_objective_terms"] == single["input_objective_terms"]
