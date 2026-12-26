"""Evaluate — score a model on a test set, or score predictions you already have.

Three entry points into the same metrics (ssim, dice, vaa, recovery
coefficients, …):

* **Model on a test set** — inference over a folder of NPZs that carry ground
  truth, then metrics; the result is recorded as an evaluation linked to the
  model, exactly as after-training evaluation does.
* **Existing predictions** — metric-only ``eval-preds`` over a folder of
  prediction NPZs, with no model load.
* **Re-evaluate** — the evaluations already in the models' run dirs; re-runs
  only the metrics over their saved predictions (``services/reeval_service.py``),
  e.g. after a change to the metric code.

Both run as detached background jobs (``services/eval_jobs.py``): leaving the
page or starting another evaluation does not touch a running one, and the list
below the tabs shows every evaluation launched on this machine with its log.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from spectro_ui.components import log_view, run_controls
from spectro_ui.config import (
    METRICS_JSON_NAME,
    local_outputs_dir,
    model_test_data_dir,
)
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import eval_jobs, reeval_service

workstation = run_controls.page_header(
    "Evaluate",
    ":material/fact_check:",
    "Results are stored as evaluations linked to a catalog model.",
)

models = cat.models_df(workstation)
model_ids = run_controls.models_or_stop(models)

tab_model, tab_preds, tab_reeval = st.tabs(
    [
        ":material/fact_check: Model on a test set",
        ":material/query_stats: Predictions",
        ":material/replay: Re-evaluate",
    ]
)

_FOCUS = "eval_focus_job"
_POLL_SECONDS = 2.0
_NO_MODEL = "— none —"

_STATE_BADGE: dict[str, tuple[str, str]] = {
    "running": (":material/play_circle:", "blue"),
    "done": (":material/check_circle:", "green"),
    "failed": (":material/error:", "red"),
    "stopped": (":material/stop_circle:", "gray"),
}


def _workers_input(column: DeltaGenerator, key: str) -> int:
    """``eval-preds`` process count; 0 hands the choice to the CLI."""
    return int(
        column.number_input(
            "Metric workers",
            min_value=0,
            max_value=os.cpu_count() or 1,
            value=0,
            step=1,
            key=key,
            help="Processes scoring the prediction NPZs in parallel, ~3 GB RAM "
            "each. 0 = auto: half the cores, capped by free memory, with the "
            "cores split between them.",
        )
    )


def _launch(spec: eval_jobs.EvalSpec) -> None:
    """Start *spec* in the background, unless its output dir is already busy."""
    clash = eval_jobs.busy(eval_jobs.list_jobs(workstation), spec)
    if clash is not None:
        st.error(
            f"The evaluation started {clash.started} is still writing to "
            f"`{spec.output_dir}` — wait for it, stop it below, or pick another "
            "output directory.",
            icon=":material/block:",
        )
        return
    try:
        job_id = eval_jobs.launch(workstation, spec)
    except Exception as exc:  # noqa: BLE001 - surfaced inline, never fatal
        st.error(f"Could not start the evaluation: {exc}", icon=":material/error:")
        return
    st.session_state[_FOCUS] = job_id
    st.toast(
        "Evaluation started — it keeps running if you leave this page.",
        icon=":material/rocket_launch:",
    )


# ---------------------------------------------------------------------------
# Model on a test set
# ---------------------------------------------------------------------------

with tab_model:
    st.caption(
        "Runs a model over a folder of test NPZs (ground truth included, same "
        "layout as training) and scores it in one go."
    )
    with st.container(border=True):
        st.markdown("**Model & test data**")
        model_ref = st.selectbox("Model", options=model_ids, key="modeleval_model")
        try:
            model_config = cat.model_detail(workstation, model_ref).get("config")
        except Exception:  # noqa: BLE001 — a default test dir is best-effort
            model_config = None
        # No key, like the output dir below: switching models reseeds the
        # field to that model's own test split.
        test_input = st.text_input(
            "Folder of test NPZs",
            value=str(model_test_data_dir(model_config)),
            icon=":material/folder:",
            help="Defaults to the test split of the dataset this model was "
            "trained on (resolved for this machine), else this machine's "
            "default dataset — point elsewhere to score a different set.",
        )

    run_dir = run_controls.model_run_dir(models, workstation, model_ref)
    run_config = (
        run_dir / "checkpoints" / "config.json" if run_dir is not None else None
    )
    default_output = (
        str(run_dir / "checkpoints" / "evaluation" / "test")
        if run_dir is not None
        else str(local_outputs_dir() / "eval_out" / model_ref)
    )
    with st.container(border=True):
        st.markdown("**Run**")
        mc1, mc2, mc3 = st.columns([3, 1, 1])
        # No key: the widget id follows `value`, so switching models reseeds the
        # field to that model's own evaluation dir, while hand edits survive the
        # reruns in between.
        output_dir = mc1.text_input(
            "Output directory",
            value=default_output,
            help="Defaults to this model's own training output dir, under "
            "`checkpoints/evaluation/test` — the same place after-training "
            "evaluation writes to. Reruns overwrite it, matching that.",
        )
        device = mc2.selectbox(
            "Device", options=run_controls.DEVICES, key="modeleval_device"
        )
        model_workers = _workers_input(mc3, "modeleval_workers")
        rescale = st.checkbox(
            "Rescale to input counts",
            value=False,
            key="modeleval_rescale",
            help="Same knob as the Inference page — leave off to match "
            "training-time scale.",
        )

    if st.button(
        "Run evaluation",
        type="primary",
        icon=":material/fact_check:",
        disabled=not (test_input and output_dir),
        key="modeleval_go",
    ):
        _launch(
            eval_jobs.EvalSpec.for_model(
                model_ref,
                test_input,
                Path(output_dir),
                device,
                rescale,
                model_workers,
                config=run_config
                if run_config is not None and run_config.is_file()
                else None,
            )
        )


# ---------------------------------------------------------------------------
# Existing predictions
# ---------------------------------------------------------------------------

with tab_preds:
    st.caption(
        "Metric-only evaluation over a folder of prediction NPZs (no model load)."
    )
    with st.container(border=True):
        folder = st.text_input(
            "Folder of prediction NPZs",
            value="",
            icon=":material/folder:",
            key="evalpreds_folder",
        )
        ec1, ec2, ec3 = st.columns([3, 2, 1])
        out_metrics = ec1.text_input(
            "Metrics JSON output",
            value=str(Path(folder) / METRICS_JSON_NAME) if folder else "",
        )
        link_model = ec2.selectbox(
            "Link to model (for the catalog record)",
            options=[_NO_MODEL, *model_ids],
            help="Required to store the evaluation in the catalog; without it the "
            "metrics are only written.",
        )
        preds_workers = _workers_input(ec3, "evalpreds_workers")

    if st.button(
        "Run evaluation",
        type="primary",
        icon=":material/query_stats:",
        disabled=not (folder and out_metrics),
        key="evalpreds_go",
    ):
        linked = None if link_model == _NO_MODEL else link_model
        linked_dir = (
            run_controls.model_run_dir(models, workstation, linked) if linked else None
        )
        linked_config = (
            linked_dir / "checkpoints" / "config.json"
            if linked_dir is not None
            else None
        )
        _launch(
            eval_jobs.EvalSpec(
                source=folder,
                metrics_path=Path(out_metrics),
                model_ref=linked,
                workers=preds_workers,
                config=linked_config
                if linked_config is not None and linked_config.is_file()
                else None,
            )
        )


# ---------------------------------------------------------------------------
# Re-evaluate existing evaluations
# ---------------------------------------------------------------------------


def _reeval_table(found: list[reeval_service.ExistingEvaluation]) -> pd.DataFrame:
    rows = []
    for ev in found:
        rows.append(
            {
                "model": ev.model_ref,
                "split": ev.split,
                "predictions": ev.n_predictions,
                "scored": ev.scored_at,
                **{k.replace("_mean", ""): v for k, v in ev.headline.items()},
                "config": "run config" if ev.config_path else "— guessed keys —",
            }
        )
    return pd.DataFrame(rows)


with tab_reeval:
    st.caption(
        "Evaluations already stored in the models' run dirs "
        "(`checkpoints/evaluation/<split>`). Re-runs only the metrics over the "
        "saved prediction NPZs — no inference — with the model's own "
        "`config.json` (target/input keys, objective weights), and records the "
        "result as a new evaluation of that model."
    )
    found = reeval_service.find_evaluations(
        {m: run_controls.model_run_dir(models, workstation, m) for m in model_ids}
    )
    if not found:
        st.info(
            "No evaluation folders found under the local run dirs of the "
            "catalog models.",
            icon=":material/info:",
        )
    else:
        table = _reeval_table(found)
        event = st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key="reeval_table",
            column_config={
                col: st.column_config.NumberColumn(col, format="%.3f")
                for col in table.columns
                if col not in ("model", "split", "predictions", "scored", "config")
            },
        )
        rows = list(event.selection.rows) if event is not None else []
        if not rows:
            st.caption("Select an evaluation to re-score it.")
        else:
            chosen = found[rows[0]]
            with st.container(border=True):
                st.markdown(f"**{chosen.model_ref}** · `{chosen.split}`")
                st.caption(f"`{chosen.eval_dir}`")
                if not chosen.rescorable:
                    st.warning(
                        "No prediction NPZs in this folder — only the metrics "
                        "were downloaded or kept. Re-run *Model on a test set* "
                        "instead, or fetch the predictions.",
                        icon=":material/warning:",
                    )
                else:
                    st.caption(
                        f"{chosen.n_predictions} predictions in `{chosen.preds_dir}`"
                    )
                    if chosen.config_path is None:
                        st.warning(
                            "No `checkpoints/config.json` in this run dir: the "
                            "target and input keys are guessed and the objective "
                            "uses default weights.",
                            icon=":material/warning:",
                        )
                    rc1, rc2 = st.columns([1, 3])
                    reeval_workers = _workers_input(rc1, "reeval_workers")
                    keep = rc2.checkbox(
                        "Keep the current metrics in `previous_<date>/`",
                        value=True,
                        key="reeval_keep",
                    )
                    if st.button(
                        "Re-run metrics",
                        type="primary",
                        icon=":material/replay:",
                        key="reeval_go",
                    ):
                        spec = chosen.spec(reeval_workers)
                        if (
                            eval_jobs.busy(eval_jobs.list_jobs(workstation), spec)
                            is None
                            and keep
                        ):
                            kept = reeval_service.archive_metrics(chosen)
                            if kept is not None:
                                st.caption(f"Previous metrics kept in `{kept}`.")
                        _launch(spec)


# ---------------------------------------------------------------------------
# Evaluations on this machine
# ---------------------------------------------------------------------------


def _log_key(job_id: str) -> str:
    return f"eval_log_{job_id}"


def _jobs_table(jobs: list[eval_jobs.EvalJob]) -> pd.DataFrame:
    """One row per evaluation, running first, then newest."""
    table = pd.DataFrame(
        [
            {
                "id": j.id,
                "model": j.spec.model_ref or "—",
                "scores": "test set" if j.spec.infer else "predictions",
                "state": j.state,
                "started": j.started,
                "output_dir": str(j.spec.output_dir),
            }
            for j in jobs
        ]
    )
    running = table["state"] == "running"
    return pd.concat([table[running], table[~running]], ignore_index=True)


def _focused(jobs: list[eval_jobs.EvalJob]) -> eval_jobs.EvalJob:
    """The job last selected or launched, else a running one, else the newest."""
    by_id = {j.id: j for j in jobs}
    focus = by_id.get(st.session_state.get(_FOCUS, ""))
    return focus or next((j for j in jobs if j.running), jobs[0])


def _result(job: eval_jobs.EvalJob) -> None:
    """Where a finished evaluation's numbers went, plus the numbers."""
    if job.state == "failed":
        st.error("Failed — the log below says why.", icon=":material/error:")
        return
    if job.state != "done":
        return
    if job.spec.model_ref:
        st.success(
            f"Recorded as an evaluation of '{job.spec.model_ref}' "
            "(Catalog page → Evaluations).",
            icon=":material/check_circle:",
        )
    else:
        st.caption("No model linked — metrics written but not stored.")
    metrics = eval_jobs.read_metrics(job.spec)
    if metrics is None:
        st.caption(f"`{job.spec.metrics_path}` is gone or unreadable.")
        return
    with st.expander("Metrics", icon=":material/data_object:"):
        st.json(metrics, expanded=1)


def _header(job: eval_jobs.EvalJob) -> None:
    """Model, state badge and — while it runs — PID and Stop, in one row."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{job.spec.model_ref or 'Predictions'}**")
        icon, color = _STATE_BADGE.get(job.state, (":material/help:", "gray"))
        st.badge(job.state, icon=icon, color=color)
        if not job.running:
            return
        if job.pid:
            st.caption(f"PID {job.pid}")
        if st.button("Stop", icon=":material/stop:", key="eval_stop"):
            eval_jobs.stop(workstation, job)
            st.rerun()


def _detail(job: eval_jobs.EvalJob) -> None:
    """State, Stop, outcome and log of one evaluation."""
    with st.container(border=True):
        _header(job)
        what = "Test NPZs" if job.spec.infer else "Predictions"
        workers = job.spec.workers or "auto"
        st.caption(
            f"{what} `{job.spec.source}` → `{job.spec.output_dir}` · "
            f"metric workers: {workers}"
        )
        _result(job)
        st.markdown("**Log**")
        text = log_view.read_tail(job.log_path, 2000) if job.log_path else ""
        log_view.panel(
            text,
            key=_log_key(job.id),
            live=job.running,
            show_tail=False,
            empty="(log not written yet)",
        )
        if job.log_path is not None:
            st.caption(f"`{job.log_path}`")


def _jobs_body(polling: bool) -> None:
    """Table + detail panel, re-read from the catalog on every repaint."""
    jobs = eval_jobs.list_jobs(workstation)
    if polling and not any(j.running for j in jobs):
        # The last run just ended: one full rerun drops the timer.
        st.rerun()
    table = _jobs_table(jobs)
    focus = _focused(jobs)
    # Keyed on the row order: a new or finished job reshuffles the rows, and a
    # stale row index would silently select a different evaluation.
    event = st.dataframe(
        table.drop(columns=["id"]),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"eval_jobs_table_{hash(tuple(table['id']))}",
        column_config={
            "output_dir": st.column_config.TextColumn("output dir", width="medium"),
        },
    )
    selected = list(event.selection.rows) if event is not None else []
    if selected:
        focus = next(j for j in jobs if j.id == table.iloc[selected[0]]["id"])
    st.session_state[_FOCUS] = focus.id
    _detail(focus)


def _jobs_section() -> None:
    """Every evaluation launched here; repaints itself while any is running.

    One fragment for the table and the log together, as on Patient dosimetry:
    the state column must flip to done in the same repaint that shows the
    log's last line.
    """
    st.markdown("### Evaluations on this machine")
    jobs = eval_jobs.list_jobs(workstation)
    if not jobs:
        st.caption(
            "None yet. Started evaluations are listed here, and keep running "
            "when you leave the page."
        )
        return
    if any(j.running for j in jobs) and log_view.follows(_log_key(_focused(jobs).id)):
        st.fragment(run_every=_POLL_SECONDS)(lambda: _jobs_body(polling=True))()
    else:
        _jobs_body(polling=False)


_jobs_section()
