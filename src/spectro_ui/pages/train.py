"""Train — launch a local training or Optuna search and follow it.

Two things, in this order: **start a run** (pick a preset, review the resolved
config, launch ``spectro train`` / ``spectro optimize`` detached), then
**watch the runs** already on this machine. The run list is a table with one
detail panel below it rather than a stack of inline dashboards — a page that
grew a full loss chart plus a log box per run became unreadable after the
third run, and read every log file on every rerun to do it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from spectro_nn.config.install_paths import experiment_dirs
from spectro_ui.components import hpo_dashboard, log_view, run_controls
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import (
    compute_service,
    study_journal_service,
    training_log_service,
)

workstation = run_controls.page_header(
    "Train",
    ":material/model_training:",
    "Runs launch detached — they keep going after this UI is closed.",
)

# ExperimentConfig field order (src/spectro_nn/config/experiment.py) — how the
# resolved config is grouped for display.
_CONFIG_CATEGORIES = (
    "runtime",
    "data",
    "model",
    "input_normalization",
    "training",
    "cropping",
    "losses",
    "evaluation",
    "tracking",
    "optimization",
)
_LOCAL_KINDS = ("train (local)", "search (local)")


def _experiment_presets() -> list[str]:
    """Names of the experiment presets: the shipped ones plus the user's own."""
    return sorted({p.stem for d in experiment_dirs() for p in d.glob("*.yaml")})


def _pid_of(notes: str) -> int | None:
    """PID recorded in a job's notes when it was launched here."""
    if "pid=" not in notes:
        return None
    tail = notes.rsplit("pid=", maxsplit=1)[-1].split(";", maxsplit=1)[0].strip()
    return int(tail) if tail.isdigit() else None


# ---------------------------------------------------------------------------
# 1 · Launch
# ---------------------------------------------------------------------------


def _compose_form(presets: list[str]) -> tuple[list[str], str, bool]:
    """Preset + overrides picker. Returns (overrides, preset name, is search)."""
    run_kind = st.segmented_control(
        "Run kind",
        options=["Training", "Search (Optuna)"],
        default="Training",
        key="train_run_kind",
        help="Search runs the preset through `spectro optimize` instead of "
        "`spectro train` — the preset needs `optimization.enabled` (e.g. a "
        "search_*/hyper_* preset).",
    )
    is_search = run_kind == "Search (Optuna)"
    options = presets
    if is_search:
        options = [p for p in presets if "search" in p or "hyper" in p] or presets

    pc1, pc2 = st.columns([1, 2])
    preset = pc1.selectbox("Experiment preset", options=options, key="train_preset")
    extra = pc2.text_input(
        "Extra Hydra overrides",
        value="",
        help="e.g. training.num_epochs=50 runtime.device=cuda",
        key="train_extra",
    )
    return [f"+experiment={preset}", *extra.split()], preset, is_search


def _resolved_config(overrides: list[str], is_search: bool) -> dict | None:
    """Composed config for *overrides*, re-validated when the selection changes.

    Keeping the YAML in session state (keyed by the exact selection) means the
    Start button below stays enabled across the reruns that every widget
    interaction triggers, without re-running `spectro validate` each time.
    """
    token = (workstation, tuple(overrides), is_search)
    if st.button("Load config", key="train_load", icon=":material/refresh:"):
        lines: list[str] = []
        rc = compute_service.run_validate(workstation, overrides, lines.append)
        if rc == 0:
            st.session_state["train_cfg_key"] = token
            st.session_state["train_cfg_yaml"] = "\n".join(lines)
        else:
            st.session_state.pop("train_cfg_key", None)
            st.session_state.pop("train_cfg_yaml", None)
            st.error("Config compose failed.", icon=":material/error:")
            # A compose traceback only reads top-down, unlike a job log.
            log_view.box("\n".join(lines), newest_first=False)

    if st.session_state.get("train_cfg_key") != token:
        return None
    try:
        return yaml.safe_load(st.session_state["train_cfg_yaml"])
    except yaml.YAMLError as exc:
        st.error(f"Could not parse resolved config: {exc}")
        return None


def _start_run(
    overrides: list[str], preset: str, output_dir: Path, is_search: bool
) -> None:
    """Launch the detached process and record the job in the catalog."""
    log_path = output_dir / ("search_stdout.log" if is_search else "train_stdout.log")
    command = "optimize" if is_search else "train"
    pid = compute_service.start_training(
        workstation, overrides, log_path, command=command
    )
    row = cat.register_job(
        workstation,
        workstation=workstation,
        kind="search (local)" if is_search else "train (local)",
        experiment_preset=preset,
        overrides=overrides,
        resolved_config=st.session_state.get("train_cfg_yaml", ""),
        output_dir=str(output_dir),
        log_path=str(log_path),
        notes=f"pid={pid}",
    )
    cat.update_job_state(workstation, row["id"], "RUNNING")
    st.session_state["train_focus_run"] = str(row["id"])
    st.toast(f"Started — PID {pid}", icon=":material/rocket_launch:")


def _launch_section(presets: list[str]) -> None:
    """Preset → resolved config → Start, in one bordered block."""
    with st.container(border=True):
        st.markdown("### 1 · Start a run")
        overrides, preset, is_search = _compose_form(presets)
        command = "optimize" if is_search else "train"
        st.code(f"spectro {command} " + " ".join(overrides), language="bash")
        resolved = _resolved_config(overrides, is_search)

        if resolved is None:
            st.caption(
                "Load the config to enable Start — it resolves the output "
                "directory and catches typos before any compute begins."
            )
            st.button(
                "Start",
                disabled=True,
                type="primary",
                icon=":material/rocket_launch:",
            )
            return

        if is_search and not resolved.get("optimization", {}).get("enabled"):
            st.warning(
                "`optimization.enabled` is false in this resolved config — "
                "`spectro optimize` exits immediately. Pick a search_*/hyper_* "
                "preset or add `optimization=<group>`.",
                icon=":material/warning:",
            )

        output_dir = Path(str(resolved.get("data", {}).get("output_dir", "")))
        with st.expander("Resolved config", icon=":material/tune:"):
            present = [c for c in _CONFIG_CATEGORIES if c in resolved]
            present += [k for k in resolved if k not in present]
            for name, tab in zip(present, st.tabs(present), strict=True):
                with tab:
                    st.json(resolved[name])

        with st.container(horizontal=True, vertical_alignment="center"):
            start = st.button(
                "Start search" if is_search else "Start training",
                type="primary",
                icon=":material/rocket_launch:",
                disabled=not str(output_dir),
            )
            st.caption(f"Output dir `{output_dir}`")
        if start:
            _start_run(overrides, preset, output_dir, is_search)
            st.rerun()


# ---------------------------------------------------------------------------
# 2 · Runs on this machine
# ---------------------------------------------------------------------------


def _runs_table(jobs: pd.DataFrame) -> pd.DataFrame:
    """One row per local run: what it is, whether it still breathes, where."""
    rows: list[dict] = []
    for r in jobs.itertuples():
        detail = cat.get_job(workstation, str(r.id))
        pid = _pid_of(str(detail.get("notes") or ""))
        alive = pid is not None and compute_service.pid_running(pid)
        latest_ckpt = Path(r.output_dir) / "checkpoints" / "latest.pt"
        is_search = str(r.kind) == "search (local)"
        rows.append(
            {
                "id": str(r.id),
                "run": str(r.experiment_preset),
                "kind": "search" if is_search else "training",
                "state": "running" if alive else "stopped",
                "started": str(r.submitted_at or "")[:16].replace("T", " "),
                # Optuna trials leave no base-dir latest.pt to resume from.
                "resumable": bool(not alive and not is_search and latest_ckpt.exists()),
                "pid": pid,
                "output_dir": str(r.output_dir),
                "log_path": str(r.log_path or ""),
            }
        )
    return pd.DataFrame(rows)


def _actions(run: dict) -> None:
    """Stop / Resume buttons for the selected run."""
    with st.container(horizontal=True, vertical_alignment="center"):
        if run["state"] == "running" and run["pid"]:
            if st.button("Stop", icon=":material/stop:", key="train_stop"):
                compute_service.stop_training(int(run["pid"]))
                cat.update_job_state(workstation, run["id"], "STOPPED")
                st.rerun()
            st.caption(
                "SIGTERM saves a resumable bundle first, same as a cluster preemption."
            )
        elif run["resumable"] and st.button(
            "Resume", icon=":material/play_arrow:", key="train_resume"
        ):
            overrides = ["--resume", run["output_dir"]]
            pid = compute_service.start_training(
                workstation, overrides, Path(run["log_path"])
            )
            detail = cat.get_job(workstation, run["id"])
            row = cat.register_job(
                workstation,
                workstation=workstation,
                kind="train (local)",
                experiment_preset=run["run"],
                overrides=overrides,
                resolved_config=detail.get("resolved_config", ""),
                output_dir=run["output_dir"],
                log_path=run["log_path"],
                notes=f"pid={pid}; resumed from {run['output_dir']}",
            )
            cat.update_job_state(workstation, row["id"], "RUNNING")
            st.session_state["train_focus_run"] = str(row["id"])
            st.rerun()


def _progress(run: dict, raw_log: str) -> None:
    """Loss metrics + chart parsed out of the run's own log."""
    loss_df = training_log_service.extract_loss_history(raw_log)
    info = training_log_service.extract_training_loss(raw_log)
    if loss_df.empty and info is None:
        st.caption("No loss lines in the log yet.")
        return

    m1, m2, m3, m4 = st.columns(4)
    latest = float(loss_df["train_loss"].iloc[-1]) if not loss_df.empty else info.loss
    delta = float(latest - loss_df["train_loss"].iloc[-2]) if len(loss_df) > 1 else None
    m1.metric(
        "Train loss",
        f"{latest:.6f}",
        delta=f"{delta:+.6f}" if delta is not None else None,
        delta_color="inverse",
        border=False,
    )
    if not loss_df.empty:
        m2.metric("Best so far", f"{loss_df['train_loss'].min():.6f}", border=False)
    if info is not None and info.epoch is not None:
        total = info.total_epochs or 100
        m3.metric(
            "Epoch",
            f"{info.epoch} / {total}",
            f"{min(1.0, info.epoch / total) * 100:.0f}%",
            border=False,
        )
    elif info is not None and info.trial is not None:
        m3.metric("HPO trial", f"#{info.trial}", border=False)
    m4.metric("Points", f"{len(loss_df)}", border=False)

    if loss_df.empty:
        return
    scale = st.segmented_control(
        "Scale",
        options=["Log", "Linear"],
        default="Log",
        key=f"train_scale_{run['id']}",
        label_visibility="collapsed",
    )
    x_col = next(
        (c for c in ("epoch", "trial", "step") if c in loss_df.columns), "step"
    )
    st.altair_chart(
        training_log_service.build_loss_chart(
            loss_df, x_col=x_col, scale_type=scale or "Log", height=220
        ),
        width="stretch",
    )


def _detail(run: dict) -> None:
    """Everything about one run: state, actions, progress, log."""
    alive = run["state"] == "running"
    log_path = Path(run["log_path"]) if run["log_path"] else None

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{run['run']}**")
            if run["kind"] == "search":
                st.badge("search", icon=":material/travel_explore:", color="violet")
            st.badge(
                "running" if alive else "stopped",
                icon=":material/play_circle:" if alive else ":material/stop_circle:",
                color="green" if alive else ("orange" if run["resumable"] else "gray"),
            )
            if run["pid"]:
                st.caption(f"PID {run['pid']}")
        st.caption(f"`{run['output_dir']}`")
        _actions(run)

        def _stats() -> None:
            raw_log = log_view.read_tail(log_path, 1500) if log_path else ""
            if run["kind"] == "search":
                detail = cat.get_job(workstation, run["id"])
                hpo_dashboard.render(
                    run["id"],
                    study_journal_service.fetch_study_journal_text("", "", detail),
                    raw_log,
                    preset=run["run"],
                )
            else:
                _progress(run, raw_log)

        # A live run's loss chart should move on its own. Its own fragment, a
        # sibling of the log panel's: the two refresh at their own rates
        # instead of one dragging the other along.
        if alive:
            st.fragment(run_every=10.0)(_stats)()
        else:
            _stats()

        st.markdown("**Log**")
        log_view.file_panel(log_path, key=f"train_log_{run['id']}", live=alive)


def _runs_section() -> None:
    """Run table (running first) with a detail panel for the selected row."""
    st.markdown("### 2 · Runs on this machine")
    jobs = cat.jobs_df(workstation)
    jobs = jobs[jobs["kind"].isin(_LOCAL_KINDS)] if not jobs.empty else jobs
    if jobs.empty:
        st.caption("No local training or search runs recorded yet.")
        return

    table = _runs_table(jobs)
    # Running first, then newest — the run you want is almost always one of
    # those two, so it is on the first screen without scrolling or sorting.
    table = table.sort_values(
        ["state", "started"], ascending=[True, False], kind="stable"
    ).reset_index(drop=True)

    focus = st.session_state.get("train_focus_run")
    default_row = table.index[table["id"] == focus].tolist() or (
        table.index[table["state"] == "running"].tolist()[:1] or [0]
    )
    event = st.dataframe(
        table.drop(columns=["id", "log_path"]),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="train_runs_table",
        column_config={
            "run": st.column_config.TextColumn("preset"),
            "resumable": st.column_config.CheckboxColumn("resumable", width="small"),
            "output_dir": st.column_config.TextColumn("output dir", width="medium"),
        },
    )
    selected = list(event.selection.rows) if event is not None else []
    idx = selected[0] if selected else int(default_row[0])
    st.session_state["train_focus_run"] = table.iloc[idx]["id"]
    _detail(table.iloc[idx].to_dict())


presets = _experiment_presets()
if not presets:
    st.info(
        "No experiment presets in configs/hydra/experiment/ — build one on the "
        "**Config builder** page first.",
        icon=":material/folder_off:",
    )
else:
    _launch_section(presets)

_runs_section()
