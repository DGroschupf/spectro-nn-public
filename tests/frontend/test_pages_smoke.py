"""Every navigation page runs top to bottom against an empty catalog.

Page scripts are not importable modules — nothing else in the suite executes
them, so a typo in a page only ever surfaced by clicking through the running
app. ``AppTest`` runs the real script and re-raises whatever it throws, which
is exactly the guard the page split needed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import compute_service, eval_jobs, remote_service

APP = Path(__file__).resolve().parents[2] / "src" / "spectro_ui" / "app.py"
PAGES_DIR = APP.parent / "pages"

# Pages that reach past the local catalog on load (ssh to a peer, big scans).
_NEEDS_REMOTE = {"jobs.py", "sync.py", "downloads.py"}


def _navigation_pages() -> list[str]:
    """Page filenames wired into ``st.navigation`` in app.py."""
    return re.findall(r'st\.Page\(\s*"pages/([^"]+)"', APP.read_text(encoding="utf-8"))


@pytest.fixture
def workstation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "mac"
    (base / "outputs").mkdir(parents=True)
    config = tmp_path / "workstations.yaml"
    config.write_text(
        yaml.safe_dump({"workstations": {"mac": str(base)}}), encoding="utf-8"
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(config))
    monkeypatch.setenv("SPECTRO_NN_OUTPUTS", str(base / "outputs"))
    monkeypatch.setenv("SPECTRO_NN_PREFS", str(tmp_path / "prefs.json"))
    # No page may reach the cluster from a test: every ssh probe is unreachable.
    monkeypatch.setattr(
        remote_service,
        "ssh",
        lambda *_args, **_kwargs: ("", "ssh disabled under test", 255),
    )
    _seed_catalog(base)
    _seed_dosimetry(base / "outputs")
    _seed_local_run(base)
    _seed_evaluation(base)
    _seed_eval_job(base)
    cat.registry.clear()
    st.cache_data.clear()
    return base


def _seed_catalog(base: Path) -> None:
    """A model and a dataset, so the run pages get past their empty-state guard.

    Without a model every Run page stops at "no models in the catalog yet" and
    the smoke test would only ever exercise the page header.
    """
    checkpoint = base / "outputs" / "exp" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"\x00")
    npz = base / "artifacts" / "patient001_t24" / "data.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(b"\x00")

    catalog = Catalog(connect(default_db_path(base)), machine="mac")
    catalog.register_model(
        id="unet_smoke",
        checkpoint_path_relative="outputs/exp/checkpoints/best.pt",
        checkpoint_workstation="mac",
        config="{}",
        training_machine="mac",
        training_start_datetime="2026-01-01T00:00:00",
    )
    catalog.register_npz(
        alias="patient001_t24",
        path_relative="artifacts/patient001_t24/data.npz",
        workstation="mac",
        patient_key="patient001",
        pseudonym="patient001_t24",
        timepoint_label="t24",
        hours_post_injection=24.0,
        real_data=True,
    )


def _seed_dosimetry(outputs: Path) -> None:
    """A result under the outputs root, so the Dosimetry page renders its tabs.

    Discovery scans ``<root>/<patient>/runs/<run id>/`` — with nothing there the
    page would stop at its empty state and the charts would never be exercised.
    """
    result = outputs / "pat01" / "runs" / "run_1" / "dosimetry.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    roi = {
        "n_voxels": 12,
        "volume_ml": 0.8,
        "timepoints": [
            {"timepoint_hours": h, "input": v, "prediction": v * 1.2, "true": v * 1.3}
            for h, v in ((24.0, 100.0), (48.0, 60.0), (168.0, 10.0))
        ],
    }
    for source, scale in (("input", 1.0), ("prediction", 1.2), ("true", 1.3)):
        roi[f"a0_bq_{source}"] = 100.0 * scale
        roi[f"eff_half_life_hours_{source}"] = 40.0
        roi[f"r_squared_{source}"] = 0.98
        roi[f"cumulated_activity_{source}"] = 5000.0 * scale
        roi[f"cumulated_activity_hybrid_{source}"] = 4800.0 * scale
    roi["pct_diff_prediction_vs_input"] = 20.0
    roi["pct_diff_input_vs_true"] = -23.0
    roi["pct_diff_prediction_vs_true"] = -7.7
    payload = {
        "rois": {"lesion_1": roi, "kidneys": dict(roi)},
        "timepoints_hours": [24.0, 48.0, 168.0],
        "has_prediction": True,
        "has_true": True,
        "dose_enabled": False,
        "true_source": "auto",
        "lesion_margin_iters": 3,
        "run": {
            "run_id": "run_1",
            "patient": "pat01",
            "models": ["unet_smoke"],
            "created": "2026-08-01T09:00:00",
            "timepoints": [],
        },
    }
    result.write_text(json.dumps(payload), encoding="utf-8")


def _seed_local_run(base: Path) -> None:
    """A finished local training run with a log, so Train renders its detail panel.

    Without a row the page stops after the launch form, leaving the run table,
    the loss parsing and the log panel untested.
    """
    output_dir = base / "outputs" / "exp"
    log_path = output_dir / "train_stdout.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "\n".join(f"Epoch {i}/10 - train_loss: {1.0 / (i + 1):.6f}" for i in range(5)),
        encoding="utf-8",
    )
    catalog = Catalog(connect(default_db_path(base)), machine="mac")
    catalog.register_job(
        workstation="mac",
        kind="train (local)",
        experiment_preset="exp1",
        overrides=["+experiment=exp1"],
        output_dir=str(output_dir),
        log_path=str(log_path),
        notes="pid=999999",
    )


def _seed_eval_job(base: Path) -> None:
    """A finished Evaluate-page job with its log and metrics.

    Without one the page stops at "None yet", leaving the job table, the
    outcome panel and the log untested. Its output dir is kept out of the run
    dir, where Compare would pick its metrics up.
    """
    spec = eval_jobs.EvalSpec.for_model(
        "unet_smoke", str(base / "test"), base / "eval_out", "cpu", False
    )
    spec.output_dir.mkdir(parents=True)
    spec.metrics_path.write_text(json.dumps({"ssim": 0.91}), encoding="utf-8")
    log_path = spec.output_dir / "eval_20260101-000000.log"
    log_path.write_text("== metrics: seeded\n== completed (exit 0)\n", encoding="utf-8")
    catalog = Catalog(connect(default_db_path(base)), machine="mac")
    row = catalog.register_job(
        workstation="mac",
        kind=eval_jobs.EVAL_KIND,
        experiment_preset="unet_smoke",
        overrides=spec.to_argv(),
        output_dir=str(spec.output_dir),
        log_path=str(log_path),
    )
    catalog.update_job_state(row["id"], "COMPLETED", notes="pid=999999")


def _seed_evaluation(base: Path) -> None:
    """A finished evaluation beside the seeded model, so Compare renders charts.

    Without per-patient records every distribution view on the page stops at
    its empty state, and the cohort charts — the bulk of the page — are never
    executed by the suite.  Five patients with an input and a prediction each,
    two of them carrying individual lesion blocks, is enough to reach every
    builder including the recovery-vs-volume curve.
    """
    run_dir = base / "outputs" / "exp"
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx in range(5):
        # The prediction sits nearer each metric's ideal than the input does,
        # except for patient 3, which overshoots — the regression the paired
        # views exist to surface.
        overshoot = idx == 3
        predicted = {
            "ssim_body": 0.90 + 0.01 * idx,
            "vaa": 70.0 + idx,
            "body": {"nmae": 0.10 + 0.01 * idx, "rc": 1.0},
            "background": {"leakage": 0.02},
            "bone": {"rc_seg": 0.9},
            "kidney": {
                "rc_lesionmap": 1.35 if overshoot else 0.95 + 0.01 * idx,
                "dice": 0.85,
                "cnr_match": 1.05,
                "contrast": 3.5,
            },
            "lesion": {
                "rc_lesionmap": 0.80,
                "dice": 0.70,
                "false_hotspot": 0.03,
            },
        }
        uncorrected = {
            "ssim_body": 0.70,
            "vaa": 40.0,
            "body": {"nmae": 0.30, "rc": 0.7},
            "background": {"leakage": 0.09},
            "bone": {"rc_seg": 0.6},
            "kidney": {
                "rc_lesionmap": 1.05 if overshoot else 0.65,
                "dice": 0.50,
                "cnr_match": 1.30,
                "contrast": 2.1,
            },
            "lesion": {
                "rc_lesionmap": 0.45,
                "dice": 0.35,
                "false_hotspot": 0.12,
            },
        }
        # Overshoot outside the organs, the thesis score's second limit.
        predicted["other"] = {"overshoot": 0.02}
        uncorrected["other"] = {"overshoot": 0.10}
        for lesion in range(1, 3):
            volume = 0.5 * lesion + 4.0 * idx
            predicted[f"lesion_{lesion}"] = {
                "rc_lesionmap": 0.35 + 0.6 * volume / (volume + 3.0),
                "volume_ml": round(volume + 0.5, 2),
            }
            # The input's blocks too: the thesis score divides each size
            # class's error by the input's (volumes cover all three classes).
            uncorrected[f"lesion_{lesion}"] = {
                "rc_lesionmap": 0.2 + 0.4 * volume / (volume + 3.0),
                "volume_ml": round(volume + 0.5, 2),
            }
        records.append(
            {
                "sample_idx": idx,
                "patient_id": f"pat{idx:03d}",
                "output": predicted,
                "input": uncorrected,
            }
        )

    per_sample_path = run_dir / "per_sample_metrics.json"
    per_sample_path.write_text(json.dumps(records), encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "split": "test",
                "ssim": 0.9,
                "dice": 0.8,
                "vaa": 72.0,
                "output_metrics_mean": {"ssim_body": 0.92, "vaa": 72.0},
                "output_metrics_std": {"ssim_body": 0.01, "vaa": 1.4},
                "input_metrics_mean": {"ssim_body": 0.70, "vaa": 40.0},
                "input_metrics_std": {"ssim_body": 0.0, "vaa": 0.0},
                "delta_metrics_mean": {"ssim_body": 0.22, "vaa": 32.0},
                "delta_metrics_std": {},
                "organ_metrics": {
                    "kidney": {
                        "rc_lesionmap": {
                            "output": 1.03,
                            "output_std": 0.16,
                            "input": 0.73,
                            "input_std": 0.16,
                            "delta": 0.30,
                        }
                    },
                    "body": {
                        "nmae": {
                            "output": 0.12,
                            "output_std": 0.01,
                            "input": 0.30,
                            "input_std": 0.0,
                            "delta": -0.18,
                        }
                    },
                },
                "loss_metrics": None,
                "paths": {
                    "inference_output_dir": None,
                    "per_sample_metrics_path": str(per_sample_path),
                },
            }
        ),
        encoding="utf-8",
    )


def test_every_navigation_page_exists() -> None:
    """A renamed page must be renamed in the navigation too, or the app 404s."""
    missing = [p for p in _navigation_pages() if not (PAGES_DIR / p).is_file()]

    assert not missing, f"st.navigation points at missing pages: {missing}"


@pytest.mark.parametrize(
    "page",
    sorted(p for p in _navigation_pages() if p not in _NEEDS_REMOTE),
)
def test_page_runs_without_exception(page: str, workstation: Path) -> None:
    del workstation  # fixture only sets the environment up
    app = AppTest.from_file(str(PAGES_DIR / page), default_timeout=60)

    app.run()

    assert not app.exception, f"{page}: {[e.value for e in app.exception]}"


def test_dosimetry_page_renders_the_tabs_for_a_discovered_result(
    workstation: Path,
) -> None:
    """The seeded result must be found by discovery alone — nothing bookmarked it."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "dosimetry.py"), default_timeout=60).run()

    assert not app.exception, [e.value for e in app.exception]
    labels = {label for tab in app.tabs for label in [tab.label] if label}
    assert {"Overview", "Curves", "Fit quality", "Regions", "Method"} <= labels
    # Dose was off in the seeded run, so that tab must not be offered.
    assert "Absorbed dose" not in labels


def test_train_page_shows_the_local_run_and_its_log(workstation: Path) -> None:
    """The run table plus its detail panel — the parts a launch form never hits."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "train.py"), default_timeout=60).run()

    assert not app.exception, [e.value for e in app.exception]
    assert any("exp1" in str(m.value) for m in app.markdown)
    # The log panel's box is rendered with the run's own output.
    assert any("train_loss" in c.value for c in app.code)


def test_evaluate_page_lists_the_finished_evaluation(workstation: Path) -> None:
    """Outcome and log of a job launched in an earlier session, from the catalog."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "evaluate.py"), default_timeout=60).run()

    assert not app.exception, [e.value for e in app.exception]
    assert any(
        "Recorded as an evaluation of 'unet_smoke'" in s.value for s in app.success
    )
    assert any("completed (exit 0)" in c.value for c in app.code)


def test_evaluate_page_launches_a_detached_job(
    workstation: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The button only registers and spawns — nothing runs inside the script."""
    del workstation
    spawned: list[list[str]] = []

    def fake_start(_ws: str, worker_args: list[str], _log: Path) -> int:
        spawned.append(worker_args)
        return 999998

    monkeypatch.setattr(compute_service, "start_eval_job", fake_start)
    app = AppTest.from_file(str(PAGES_DIR / "evaluate.py"), default_timeout=60).run()

    app.number_input(key="modeleval_workers").set_value(2)
    app.button(key="modeleval_go").click().run()

    assert not app.exception, [e.value for e in app.exception]
    (args,) = spawned
    assert "--infer" in args
    assert args[args.index("--model") + 1] == "unet_smoke"
    assert args[args.index("--workers") + 1] == "2"
    # Beside the seeded job, not over it.
    assert {j.pid for j in eval_jobs.list_jobs("mac")} == {999999, 999998}


def test_evaluate_page_stops_a_running_job(
    workstation: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live worker gets a Stop button that signals it and marks the row."""
    del workstation
    (job,) = eval_jobs.list_jobs("mac")
    eval_jobs.open_catalog("mac").update_job_state(job.id, "RUNNING")
    monkeypatch.setattr(compute_service, "pid_running", lambda _pid: True)
    monkeypatch.setattr(compute_service, "cmdline_contains", lambda _pid, _n: True)
    signalled: list[int] = []
    monkeypatch.setattr(
        compute_service, "stop_process_group", lambda pid: signalled.append(pid) or True
    )
    app = AppTest.from_file(str(PAGES_DIR / "evaluate.py"), default_timeout=60).run()
    assert not app.exception, [e.value for e in app.exception]

    app.button(key="eval_stop").click().run()

    assert not app.exception, [e.value for e in app.exception]
    assert signalled == [999999]
    assert eval_jobs.open_catalog("mac").get_job(job.id)["last_state"] == "STOPPED"


def test_compare_page_charts_the_cohort(workstation: Path) -> None:
    """The seeded evaluation must reach the headline tiles and the charts.

    Asserting on the tiles rather than the figures is deliberate: they are the
    one part of the page that reads real numbers out of the per-patient
    records, so a broken frame shows up here rather than as a silently empty
    plot.
    """
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "compare.py"), default_timeout=90).run()

    assert not app.exception, [e.value for e in app.exception]
    labels = {tab.label for tab in app.tabs if tab.label}
    assert {
        "Overview",
        "Ranking",
        "Distributions",
        "Improvement",
        "Lesion size",
    } <= labels
    # Tile labels carry a trailing status badge directive, so match the stem.
    tiles = [metric.label for metric in app.metric]
    assert any(label.startswith("Kidneys · RC (lesion map)") for label in tiles)
    assert any(label.startswith("Body · NMAE") for label in tiles)


def test_compare_page_grades_each_headline_tile_against_its_target(
    workstation: Path,
) -> None:
    """A tile with no status badge is a grey tile — the thing the scorecard
    exists to avoid.  The seeded kidney RC median is 0.97, on target; the body
    NMAE median is 0.12, which is not."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "compare.py"), default_timeout=90).run()

    tiles = {metric.label: metric for metric in app.metric}
    kidney = next(k for k in tiles if k.startswith("Kidneys · RC (lesion map)"))
    body = next(k for k in tiles if k.startswith("Body · NMAE"))

    assert ":green-badge[on target]" in kidney
    assert ":orange-badge[off target]" in body
    # The sparkline carries one bar per patient, not a lone median.
    assert len(tiles[kidney].chart_data) == 5


def test_compare_page_reports_a_regression_in_the_headline_delta(
    workstation: Path,
) -> None:
    """One seeded patient overshoots, so the kidney tile must not read as a
    clean win on every patient — the delta is a median gain, not a raw mean."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "compare.py"), default_timeout=90).run()

    kidney = next(
        m for m in app.metric if m.label.startswith("Kidneys · RC (lesion map)")
    )

    assert "Improved in 4/5 patients." in (kidney.help or "")


def test_compare_page_ranks_the_seeded_run_on_the_search_objective(
    workstation: Path,
) -> None:
    """The Ranking tab is the standalone-evaluation path: one run, scored
    against its own uncorrected input rather than against another model."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "compare.py"), default_timeout=90).run()

    assert not app.exception, [e.value for e in app.exception]
    tiles = {metric.label: metric.value for metric in app.metric}
    assert "Leader" in tiles
    assert "Best objective" in tiles
    # A real penalty, not a placeholder — the seeded run carries kidney and
    # lesion RC, body NMAE, leakage and false hotspots.
    assert float(tiles["Best objective"]) > 0.0
    assert "/" in tiles["Terms measured"]


def test_compare_page_scores_the_seeded_run_on_the_thesis_objective(
    workstation: Path,
) -> None:
    """Both thesis versions sit beside the search objective in Ranking. The
    seeded run beats its own input inside both limits; its evaluation has no
    peri-lesion ring, which the ring version has to say rather than score."""
    del workstation
    app = AppTest.from_file(str(PAGES_DIR / "compare.py"), default_timeout=90).run()

    assert not app.exception, [e.value for e in app.exception]
    labels = {tab.label for tab in app.tabs if tab.label}
    assert {"Search objective", "Thesis score", "Thesis score + ring"} <= labels
    tiles = {metric.label: metric.value for metric in app.metric}
    assert 0.0 < float(tiles["Best thesis score"]) < 1.0
    assert tiles["Inside both limits"] == "1/1"
    assert any("lesion_ring" in (info.value or "") for info in app.info)


def test_inspect_page_offers_a_timepoint_picker_for_a_multi_timepoint_patient(
    workstation: Path,
) -> None:
    folder = workstation / "outputs" / "custom"
    folder.mkdir()
    vol = np.ones((4, 4, 4), dtype=np.float32)
    for tp, scale in (("t24", 1.0), ("t168", 2.0)):
        np.savez(
            folder / f"patient-001_x_-{tp}.npz",
            recon_act_conc=vol,
            smi_map=vol * scale,
            inference=vol,
        )
    np.savez(folder / "patient-002_x_-t24.npz", recon_act_conc=vol, smi_map=vol)

    app = AppTest.from_file(str(PAGES_DIR / "inspect.py"), default_timeout=60)
    app.session_state["insp_timepoint_label"] = "t168"
    app.run()
    app.segmented_control[0].set_value("Custom folder").run()
    app.text_input[0].set_value(str(folder)).run()

    assert not app.exception, [e.value for e in app.exception]
    assert app.selectbox(key="insp_patient").options == [
        "✓ patient001  (2 timepoints)",
        "✓ patient002",
    ]
    picker = app.segmented_control(key="insp_timepoint")
    assert picker.options == ["✓ 24 h", "✓ 168 h"]
    # The previously picked timepoint carries over.
    assert picker.value == "patient-001_x_-t168"

    app.selectbox(key="insp_patient").set_value("patient002").run()

    assert not app.exception, [e.value for e in app.exception]
    assert not [w for w in app.segmented_control if w.key == "insp_timepoint"]
