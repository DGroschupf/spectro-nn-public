"""Jobs — submit sbatch jobs to the cluster, monitor them, and run remote inference.

Redesigned interface featuring:
* **Cluster Overview**: Live target status, host details, and git revision tracking.
* **Submit**: Structured workflow with hardware-aware script selection,
  architecture-filtered presets, Hydra override builder, pre-flight validation,
  and live command preview.
* **Monitor**: Dual-view dashboard (Catalog Inspector, Live SLURM Queue, and
  Accounting History), status filters, real-time loss tracking, multi-log
  tailing (.log / .err), and job cancellation.
* **Remote inference**: Streamlined 2-step NPZ staging, remote execution, and
  prediction sync back to the local catalog.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_nn.config.install_paths import checkout_root, experiment_dirs
from spectro_ui.components import hpo_dashboard, log_view
from spectro_ui.config import local_outputs_dir
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import (
    compute_service,
    remote_service,
    slurm_service,
    study_journal_service,
    training_log_service,
)

TAIL_SIZES = [50, 200, 500, 2000]

_STATE_COLOR = {
    "RUNNING": "blue",
    "PENDING": "orange",
    "SUBMITTED": "orange",
    "REQUEUED": "orange",
    "COMPLETED": "green",
    "FAILED": "red",
    "CANCELLED": "red",
    "TIMEOUT": "red",
    "OUT_OF_MEMORY": "red",
    "NODE_FAIL": "red",
}

# Submit scripts live here; sbatch runs them from the repo root as slurm/<name>.
# They ship with the repo, not the package: an installed hub lists the ones in
# the directory it was started from, usually none.
_SLURM_DIR = (checkout_root() or Path.cwd()) / "slurm"

# Kind -> submit-script configuration and argument handling
_KINDS: dict[str, dict] = {
    "train": {
        "prefix": "run_job",
        "exclude": ("run_job_long",),
        "args": "overrides",
        "icon": ":material/model_training:",
        "desc": "Single or multi-GPU training with Hydra config overrides",
    },
    "train (long)": {
        "prefix": "run_job_long",
        "args": "overrides",
        "icon": ":material/timer:",
        "desc": "Long-running training runs with extended cluster walltime",
    },
    "search": {
        "prefix": "run_search",
        "args": "preset",
        "icon": ":material/travel_explore:",
        "desc": "Hyperparameter optimization (HPO) search with Optuna / Ray",
    },
    "finalize": {
        "prefix": "run_finalize",
        "args": "two_presets",
        "icon": ":material/check_circle:",
        "desc": "Finalize best HPO trials into a retrainable experiment config",
    },
    "retrain": {
        "prefix": "run_retrain",
        "args": "preset",
        "icon": ":material/replay:",
        "desc": "Retrain model with best hyperparameters from search",
    },
    "resume": {
        "prefix": "run_resume",
        "args": "overrides",
        "icon": ":material/play_circle:",
        "desc": "Resume interrupted training run from latest checkpoint",
    },
    "eval": {
        "prefix": "run_eval",
        "args": "preset",
        "icon": ":material/fact_check:",
        "desc": "Full evaluation suite on test partition",
    },
}

_ARCH_TAGS = [
    "All",
    "Restormer",
    "UNet",
    "Mamba",
    "SwinIR",
    "SwinUNETR",
    "Hyper / Search",
    "Retrain",
]

_COMMON_OVERRIDES = [
    ("1 Epoch test", "training.num_epochs=1"),
    ("50 Epochs", "training.num_epochs=50"),
    ("100 Epochs", "training.num_epochs=100"),
    ("Batch size 4", "data.batch_size=4"),
    ("Batch size 8", "data.batch_size=8"),
    ("Disable tracking", "tracking.enable=false"),
    ("Force CUDA", "runtime.device=cuda"),
]


def _experiment_presets() -> list[str]:
    """Names of the experiment presets: the shipped ones plus the user's own."""
    return sorted({p.stem for d in experiment_dirs() for p in d.glob("*.yaml")})


def _scripts_for(kind: str) -> list[str]:
    """Submit scripts of *kind*'s family, plain variant first."""
    spec = _KINDS[kind]
    prefix, exclude = spec["prefix"], spec.get("exclude", ())
    names = sorted(
        p.name
        for p in _SLURM_DIR.glob(f"{prefix}*.sh")
        if not (exclude and p.name.startswith(exclude))
    )
    base = f"{prefix}.sh"
    return [base, *[n for n in names if n != base]] if base in names else names


def _script_runs_distributed(script_path: Path) -> bool:
    """True when the script's train command turns on multi-GPU itself."""
    try:
        text = script_path.read_text(encoding="utf-8")
        return (
            "runtime.distributed" in text
            or "torchrun" in text
            or "--nproc_per_node" in text
        )
    except OSError:
        return False


def _format_script_label(script_name: str) -> str:
    """Create a human-friendly description of the submit script's hardware profile."""
    path = _SLURM_DIR / script_name
    directives = slurm_service.script_directives(path)
    gpu_type, gpu_count = slurm_service.parse_gres(directives.get("--gres", ""))
    is_dist = _script_runs_distributed(path)

    features: list[str] = []
    if gpu_type or gpu_count > 0:
        gpu_str = (
            f"{gpu_count}× {gpu_type.upper()}" if gpu_type else f"{gpu_count}× GPU"
        )
        features.append(gpu_str)
    else:
        features.append("Standard GPU")

    if "fsdp" in script_name.lower():
        features.append("FSDP")
    elif is_dist or gpu_count > 1 or "ddp" in script_name.lower():
        features.append("DDP")

    return f"{script_name} ({' · '.join(features)})"


def _task_log_label(path: str) -> str:
    """Name an array task's log by its task number: ``Task 1 · …_1.log``."""
    name = Path(path).name
    return f"Task {Path(name).stem.rsplit('_', 1)[-1]} · {name}"


def _read_preset_preview(preset_name: str) -> str:
    """Read summary lines or YAML text of an experiment preset."""
    for exp_dir in experiment_dirs():
        path = exp_dir / f"{preset_name}.yaml"
        if path.is_file():
            with contextlib.suppress(OSError):
                return path.read_text(encoding="utf-8")
    return "(Could not load preset file)"


# ===========================================================================
# Header & Target Workstation Context
# ===========================================================================
st.title(":material/rocket_launch: Cluster Jobs")

local_ws = cat.active_workstation()
targets = [w for w in cat.workstations() if cat.ssh_host_for(w) and w != local_ws]

if not targets:
    st.warning(
        "No peer workstation with an `ssh_host` in the registry. "
        "Add one to `~/.spectro/workstations.yaml` to deploy jobs."
    )
    st.stop()

default_target = "cluster" if "cluster" in targets else targets[0]

with st.container(border=True):
    top_c1, top_c2, top_c3 = st.columns([1.5, 2.5, 1.2], vertical_alignment="center")

    with top_c1:
        target = st.selectbox(
            "Target cluster",
            options=targets,
            index=targets.index(default_target),
            help="Jobs will be scheduled via sbatch on this workstation's login node.",
            label_visibility="collapsed",
        )

    host = cat.ssh_host_for(target) or ""
    workdir = cat.resolved_paths(target)["base_dir"]

    with top_c2:
        st.markdown(
            f":material/dns: **{target}** &nbsp;·&nbsp; "
            f"Host `{host}` &nbsp;·&nbsp; "
            f"Dir `{workdir}`"
        )

    with top_c3:
        rev = slurm_service.cluster_git_rev(host, workdir)
        if rev:
            is_dirty = "(dirty)" in rev
            st.badge(
                f"git: {rev}",
                color="orange" if is_dirty else "green",
                icon=":material/commit:",
            )
        else:
            st.badge("Cluster unreachable", color="red", icon=":material/wifi_off:")

# Main Navigation Tabs
tab_submit, tab_monitor, tab_infer = st.tabs(
    [
        ":material/add_task: Deploy job",
        ":material/monitoring: Monitor & logs",
        ":material/bolt: Remote inference",
    ]
)

# ===========================================================================
# TAB 1: Deploy Job (Submit)
# ===========================================================================
with tab_submit:
    st.caption(
        "Configure experiment parameters, select cluster compute resources, "
        "validate configuration pre-flight, and launch via SLURM."
    )

    col_workflow, col_experiment = st.columns([1, 1], gap="medium")

    with col_workflow, st.container(border=True):
        st.markdown("#### 1. Compute & Hardware Profile")

        kind = st.selectbox(
            "Job kind",
            options=list(_KINDS),
            key="job_kind_select",
            format_func=lambda k: f"{k.capitalize()} — {_KINDS[k]['desc']}",
        )
        spec = _KINDS[kind]

        scripts = _scripts_for(kind)
        if not scripts:
            st.error(
                f"No `{spec['prefix']}*.sh` submit script found for kind '{kind}'."
            )
            st.stop()

        script = st.selectbox(
            "Submit script & hardware preset",
            options=scripts,
            format_func=_format_script_label,
            key=f"job_script_{kind}",
            help=(
                "Scripts specify GPU allocation and multi-process "
                "distributed training modes."
            ),
        )

        script_path = _SLURM_DIR / script
        directives = slurm_service.script_directives(script_path)
        d_gpu_type, d_gpu_count = slurm_service.parse_gres(directives.get("--gres", ""))
        d_partition = directives.get("--partition", "")
        d_cpus = int(directives.get("--cpus-per-gpu") or 0)
        d_mem = directives.get("--mem", "")
        d_time = directives.get("--time", "")
        d_qos = directives.get("--qos", "")
        is_distributed = _script_runs_distributed(script_path)

        # Hardware spec summary badges
        with st.container(horizontal=True):
            st.badge(
                directives.get("--gres", "Default GPU"),
                icon=":material/memory:",
                color="blue",
            )
            if d_partition:
                st.badge(f"Part: {d_partition}", icon=":material/view_agenda:")
            if d_mem:
                st.badge(f"RAM: {d_mem}", icon=":material/storage:")
            if d_time:
                st.badge(f"Time: {d_time}", icon=":material/schedule:")
            if is_distributed:
                st.badge("Distributed Multi-GPU", icon=":material/hub:", color="purple")

        # Resource Overrides Expander
        with st.expander(
            "Customize cluster resources (override #SBATCH)", icon=":material/tune:"
        ):
            st.caption(
                "Values left at defaults will not inject extra CLI flags to sbatch."
            )
            gpu_types = sorted(
                {
                    t
                    for name in scripts
                    if (
                        t := slurm_service.parse_gres(
                            slurm_service.script_directives(_SLURM_DIR / name).get(
                                "--gres", ""
                            )
                        )[0]
                    )
                }
                | ({d_gpu_type} if d_gpu_type else set())
            )
            type_options = [*gpu_types, "any"]

            rc1, rc2, rc3 = st.columns(3)
            gpu_type = rc1.selectbox(
                "GPU model",
                options=type_options,
                index=type_options.index(d_gpu_type)
                if d_gpu_type in type_options
                else len(type_options) - 1,
                key=f"res_gpu_type_{script}",
            )
            gpu_count = int(
                rc2.number_input(
                    "GPUs per node",
                    min_value=1,
                    max_value=8,
                    value=max(d_gpu_count, 1),
                    step=1,
                    key=f"res_gpu_count_{script}",
                )
            )
            cpus = int(
                rc3.number_input(
                    "CPUs per GPU",
                    min_value=0,
                    max_value=256,
                    value=d_cpus,
                    step=1,
                    help="0 = inherit script directive",
                    key=f"res_cpus_{script}",
                )
            )

            rc4, rc5, rc6 = st.columns(3)
            partition = rc4.text_input(
                "Partition", value=d_partition, key=f"res_partition_{script}"
            )
            mem = rc5.text_input("Memory", value=d_mem, key=f"res_mem_{script}")
            time_limit = rc6.text_input(
                "Time limit",
                value=d_time,
                key=f"res_time_{script}",
                help="e.g. 08:00:00 or 1-00:00:00",
            )
            qos = st.text_input(
                "QOS",
                value=d_qos,
                key=f"res_qos_{script}",
                help="Leave empty for partition default QOS",
            )

        gres_changed = (gpu_type, gpu_count) != (
            d_gpu_type or "any",
            max(d_gpu_count, 1),
        )
        sbatch_opts = slurm_service.resource_opts(
            gpu_type=(None if gpu_type == "any" else gpu_type)
            if gres_changed
            else None,
            gpu_count=gpu_count if gres_changed else None,
            partition=partition if partition != d_partition else None,
            cpus_per_gpu=cpus if cpus != d_cpus else None,
            memory=mem if mem != d_mem else None,
            time_limit=time_limit if time_limit != d_time else None,
            qos=qos if qos != d_qos else None,
        )

        if gpu_count > 1 and not is_distributed:
            st.warning(
                f"`{script}` is a single-process script — extra GPUs will "
                "remain idle. Select a multi-GPU (DDP / FSDP) script variant "
                "instead.",
                icon=":material/warning:",
            )

    with col_experiment, st.container(border=True):
        st.markdown("#### 2. Experiment Preset & Overrides")

        all_presets = _experiment_presets()

        # Filter pills for model architectures
        arch_filter = st.pills(
            "Filter architecture",
            options=_ARCH_TAGS,
            default="All",
            label_visibility="collapsed",
        )

        filtered_presets = all_presets
        if arch_filter and arch_filter != "All":
            if arch_filter == "Hyper / Search":
                filtered_presets = [
                    p for p in all_presets if "search" in p or "hyper" in p
                ]
            elif arch_filter == "Retrain":
                filtered_presets = [p for p in all_presets if "retrain" in p]
            else:
                tag_lower = arch_filter.lower()
                filtered_presets = [p for p in all_presets if tag_lower in p.lower()]

        if not filtered_presets:
            filtered_presets = all_presets

        preset = st.selectbox(
            "Experiment preset",
            options=filtered_presets,
            key="job_experiment_preset",
            help="Configuration presets in configs/hydra/experiment/",
        )

        retrain_template = None
        if spec["args"] == "two_presets":
            retrain_template = st.selectbox(
                "Retrain template (writes <template>_generated)",
                options=[p for p in all_presets if "retrain" in p] or all_presets,
                key="job_retrain_template",
            )

        # Quick override presets pills
        st.caption("Quick override helpers:")
        override_pills = st.pills(
            "Add override",
            options=[label for label, _ in _COMMON_OVERRIDES],
            selection_mode="single",
            label_visibility="collapsed",
            key="quick_override_pills",
        )

        initial_extra = ""
        if override_pills:
            matching = next(
                (val for lbl, val in _COMMON_OVERRIDES if lbl == override_pills), ""
            )
            initial_extra = matching

        extra = st.text_input(
            "Hydra CLI overrides",
            value=initial_extra,
            placeholder="e.g. training.num_epochs=50 optimization.n_trials=30",
            help="Space-separated key=value overrides passed to the script",
            disabled=spec["args"] == "two_presets",
            key="extra_hydra_overrides",
        )

        # Show YAML Preview
        with st.expander(
            "Preview experiment preset YAML", icon=":material/description:"
        ):
            st.code(_read_preset_preview(preset), language="yaml", height=200)

    # Calculate args and command string
    overrides = [f"+experiment={preset}", *extra.split()]
    if spec["args"] == "overrides":
        args = [" ".join(overrides)]
    elif spec["args"] == "two_presets":
        args = [preset, retrain_template or ""]
    else:
        args = [preset, *extra.split()] if extra.strip() else [preset]

    opts_str = " ".join(sbatch_opts)
    cmd_preview = (
        f"sbatch {opts_str + ' ' if opts_str else ''}slurm/{script} {' '.join(args)}"
    )

    # Pre-Flight Validation and Submission Container
    with st.container(border=True):
        st.markdown("#### 3. Pre-Flight Validation & Launch")

        st.caption("Command preview:")
        st.code(f"$ {cmd_preview}", language="bash")

        val_c1, val_c2, val_c3 = st.columns([1, 1, 1.2], vertical_alignment="center")

        with val_c1:
            if st.button(
                "Validate config locally", icon=":material/checklist:", width="stretch"
            ):
                res = log_view.stream(
                    lambda on_line: compute_service.run_validate(
                        local_ws, overrides, on_line
                    ),
                    label="Validate Hydra config",
                    newest_first=False,
                    height=240,
                    success="Config composed and validated successfully.",
                )
                if res.ok:
                    st.session_state["job_validated_config"] = res.text
                else:
                    st.session_state.pop("job_validated_config", None)

        with val_c2:
            if st.button(
                "Dry run (sbatch test)", icon=":material/rule:", width="stretch"
            ):
                ok, out = slurm_service.dry_run_submit(
                    host, f"slurm/{script}", args, workdir, sbatch_opts
                )
                if ok:
                    st.success(
                        "SLURM accepted resource parameters.",
                        icon=":material/check_circle:",
                    )
                else:
                    st.error(
                        "SLURM rejected resource request.", icon=":material/error:"
                    )
                with st.expander("Dry-run output", expanded=not ok):
                    log_view.box(
                        out, empty="(no output)", height=140, newest_first=False
                    )

        with val_c3:
            submit_clicked = st.button(
                "Submit job to cluster",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
            )

        if submit_clicked:
            with st.status("Deploying job to cluster…", expanded=True) as status:
                st.write(f"Executing: `{cmd_preview}` on `{host}`")
                job_id, output = slurm_service.submit(
                    host, f"slurm/{script}", args, workdir, sbatch_opts
                )
                log_view.box(
                    output, empty="(no output)", height=150, newest_first=False
                )

                if job_id is None:
                    status.update(label="Submission failed", state="error")
                else:
                    note = " · ".join(
                        part
                        for part in (
                            f"cluster rev {rev}" if rev else "",
                            f"sbatch opts: {opts_str}" if opts_str else "",
                        )
                        if part
                    )
                    cat.register_job(
                        local_ws,
                        workstation=target,
                        kind=kind,
                        slurm_job_id=job_id,
                        experiment_preset=preset,
                        overrides=overrides,
                        resolved_config=st.session_state.get("job_validated_config"),
                        sbatch_script=script,
                        log_path=slurm_service.script_log_path(script_path, job_id),
                        notes=note or None,
                    )
                    status.update(
                        label=f"Job {job_id} successfully queued!", state="complete"
                    )
                    st.toast(f"Job {job_id} submitted to cluster!", icon="🚀")
                    st.success(
                        f"Job **{job_id}** is now scheduled. Track its "
                        "execution in the **Monitor & logs** tab."
                    )


# ===========================================================================
# TAB 2: Monitor & Logs
# ===========================================================================
with tab_monitor:
    # One squeue snapshot feeds the KPI row, the adoption sweep and the state
    # sync below, so the page makes a single round trip instead of three.
    queue_df = pd.DataFrame()
    queue_ok = False
    with contextlib.suppress(Exception):  # a dead cluster shows an empty queue
        queue_df = slurm_service.queue(host)
        queue_ok = True

    jobs = cat.jobs_df(local_ws)

    # Jobs started outside this page (a cluster shell, another machine, or
    # before the catalog existed) are in the queue but own no catalog row, so
    # the inspector below could not open their logs. Adopt them first.
    adopted: list[str] = []
    with contextlib.suppress(Exception):  # an unreachable cluster adopts nothing
        adopted = slurm_service.adopt_untracked_jobs(
            host, local_ws, target, jobs, queue_df
        )

    # Auto-sync active/pending jobs so states update without requiring manual click
    if not jobs.empty:
        try:
            # None, not {}: an empty snapshot from a reachable cluster means
            # "nothing is queued", while a squeue that never answered means
            # nothing at all. Passing {} for the second case made the sweep
            # mark every live job COMPLETED, permanently.
            updated = slurm_service.sync_pending_job_states(
                host,
                local_ws,
                jobs,
                slurm_service.queue_state_map(queue_df) if queue_ok else None,
            )
            if updated:
                jobs = cat.jobs_df(local_ws)
        except Exception:  # noqa: BLE001
            pass
    if adopted:
        jobs = cat.jobs_df(local_ws)

    q_running = (
        len(queue_df[queue_df["state"].str.upper() == "RUNNING"])
        if not queue_df.empty
        else 0
    )
    q_pending = (
        len(queue_df[queue_df["state"].str.upper() == "PENDING"])
        if not queue_df.empty
        else 0
    )
    total_cat_jobs = len(jobs) if not jobs.empty else 0

    # Top KPI Metrics row
    with st.container(horizontal=True):
        st.metric("Live running (cluster)", q_running, border=True)
        st.metric("Live pending (cluster)", q_pending, border=True)
        st.metric("Catalog records", total_cat_jobs, border=True)

    if adopted:
        st.caption(
            f":material/download_for_offline: Adopted {len(adopted)} cluster "
            f"job(s) not submitted from here ({', '.join(adopted)}) — their "
            "logs are now available in the inspector below."
        )

    # Mode switcher and toolbar
    tool_c1, tool_c2, tool_c3 = st.columns([2, 1.5, 1], vertical_alignment="center")

    with tool_c1:
        monitor_view = st.segmented_control(
            "Monitor view",
            options=[
                "Catalog inspector",
                "Live queue (squeue)",
                "Cluster history (sacct)",
            ],
            default="Catalog inspector",
            key="jobs_monitor_view_mode",
            label_visibility="collapsed",
        )

    with tool_c2:
        open_states = {"SUBMITTED", "PENDING", "RUNNING", "REQUEUED", None, ""}
        pending_ids = (
            [
                str(j)
                for j, s in zip(jobs["slurm_job_id"], jobs["last_state"], strict=False)
                if j and (s in open_states or s is None)
            ]
            if not jobs.empty
            else []
        )
        if pending_ids and st.button(
            f"Refresh states ({len(pending_ids)} active)",
            icon=":material/sync:",
            help="Query sacct to update states of all pending/running jobs",
        ):
            with st.spinner("Updating job states from cluster…"):
                states = slurm_service.job_states(host, pending_ids)
                for jid, st_val in states.items():
                    # one un-updatable row must not abort the sweep
                    with contextlib.suppress(Exception):
                        cat.update_job_state(local_ws, jid, st_val)
                st.rerun()

    with tool_c3:
        if st.button("Refresh page", icon=":material/refresh:"):
            st.rerun()

    # VIEW 1: Catalog Submissions & Inspector
    if monitor_view == "Catalog inspector":
        if jobs.empty:
            st.info(
                "No jobs recorded in the catalog yet. Launch your first job "
                "from the Deploy tab!",
                icon=":material/info:",
            )
        else:
            # Filtering bar with stable keys
            f_col1, f_col2 = st.columns([1.5, 2], vertical_alignment="center")
            with f_col1:
                status_filter = st.pills(
                    "Filter status",
                    options=[
                        "All",
                        "RUNNING",
                        "PENDING",
                        "COMPLETED",
                        "FAILED / CANCELLED",
                    ],
                    default="All",
                    key="job_status_filter_pill",
                    label_visibility="collapsed",
                )
            with f_col2:
                search_query = st.text_input(
                    "Search jobs",
                    placeholder="Search by Job ID, preset, or script name…",
                    label_visibility="collapsed",
                    key="job_search_input",
                )

            filtered_jobs = jobs.copy()
            if status_filter and status_filter != "All":
                if status_filter == "FAILED / CANCELLED":
                    filtered_jobs = filtered_jobs[
                        filtered_jobs["last_state"].isin(
                            ["FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY"]
                        )
                    ]
                else:
                    filtered_jobs = filtered_jobs[
                        filtered_jobs["last_state"] == status_filter
                    ]

            if search_query and search_query.strip():
                q = search_query.strip().lower()
                matches = (
                    filtered_jobs["slurm_job_id"]
                    .astype(str)
                    .str.lower()
                    .str.contains(q)
                    | filtered_jobs["experiment_preset"]
                    .astype(str)
                    .str.lower()
                    .str.contains(q)
                    | filtered_jobs["kind"].astype(str).str.lower().str.contains(q)
                )
                if "sbatch_script" in filtered_jobs.columns:
                    matches |= (
                        filtered_jobs["sbatch_script"]
                        .astype(str)
                        .str.lower()
                        .str.contains(q)
                    )
                filtered_jobs = filtered_jobs[matches]

            # Collapsible data table
            with st.expander(
                f"All submitted jobs ({len(filtered_jobs)} matching)",
                expanded=False,
                icon=":material/table_chart:",
            ):
                display_df = filtered_jobs.drop(
                    columns=["id", "resolved_config"], errors="ignore"
                )
                st.dataframe(display_df, width="stretch", hide_index=True)

            # Selected Job Inspector
            st.markdown("### Job Inspector")

            if filtered_jobs.empty:
                st.caption("No jobs match current filter.")
            else:
                job_options = [
                    f"Job {r.slurm_job_id or '—'} · {r.kind} · "
                    f"{r.experiment_preset or ''} ({r.last_state or '?'})"
                    for r in filtered_jobs.itertuples()
                ]

                # Maintain selected job across reruns and filter switches
                selected_idx = 0
                saved_job_id = st.session_state.get("last_inspected_job_id")
                if saved_job_id:
                    for i, r in enumerate(filtered_jobs.itertuples()):
                        if str(r.id) == saved_job_id:
                            selected_idx = i
                            break

                if st.session_state.get("job_inspector_select") not in job_options:
                    st.session_state.pop("job_inspector_select", None)

                selected_label = st.selectbox(
                    "Select job to inspect",
                    options=job_options,
                    index=min(selected_idx, len(job_options) - 1),
                    label_visibility="collapsed",
                    key="job_inspector_select",
                )
                row = filtered_jobs.iloc[job_options.index(selected_label)]
                st.session_state["last_inspected_job_id"] = str(row["id"])
                jid_str = str(row["slurm_job_id"] or "")
                job_detail = cat.get_job(local_ws, str(row["id"]))

                # Inspector Card
                with st.container(border=True):
                    # Fetch log tail early to enable accurate kind detection
                    actual_log_path = str(
                        job_detail.get("log_path") or row.get("log_path") or ""
                    )
                    loss_info = None
                    raw_log = ""
                    current_log_type = ".log"
                    log_file_target = ""
                    task_logs: list[str] = []
                    selected_log = ""
                    n_lines_val = TAIL_SIZES[1]

                    if actual_log_path and actual_log_path != "None":
                        log_type_key = f"log_type_{jid_str}"
                        current_log_type = (
                            st.session_state.get(log_type_key, ".log") or ".log"
                        )
                        if current_log_type == ".err" and actual_log_path.endswith(
                            ".log"
                        ):
                            log_file_target = actual_log_path[:-4] + ".err"
                        elif current_log_type == ".log" and actual_log_path.endswith(
                            ".err"
                        ):
                            log_file_target = actual_log_path[:-4] + ".log"
                        else:
                            log_file_target = actual_log_path

                        n_lines_key = f"n_lines_{jid_str}"
                        n_lines_val = st.session_state.get(n_lines_key, TAIL_SIZES[1])

                        # An array job writes one log per task (a search runs
                        # one Optuna worker per task), so pick which one the
                        # console shows instead of always assuming task 0.
                        task_logs = slurm_service.array_log_paths(
                            host, workdir, log_file_target
                        )
                        selected_log = st.session_state.get(f"log_task_{jid_str}", "")
                        if selected_log not in task_logs:
                            selected_log = task_logs[0] if task_logs else ""

                        raw_log = slurm_service.tail_log(
                            host, selected_log, int(n_lines_val)
                        )
                        loss_info = training_log_service.extract_training_loss(raw_log)

                        if loss_info is None and current_log_type == ".err":
                            std_log_path = (
                                selected_log[:-4] + ".log"
                                if selected_log.endswith(".err")
                                else selected_log
                            )
                            raw_std = slurm_service.tail_log(host, std_log_path, 100)
                            loss_info = training_log_service.extract_training_loss(
                                raw_std
                            )

                    # Script and metadata values
                    script_val = (
                        job_detail.get("sbatch_script")
                        or row.get("sbatch_script")
                        or "—"
                    )
                    cluster_val = (
                        row.get("workstation") or job_detail.get("workstation") or "—"
                    )
                    submitted_time = (
                        job_detail.get("submitted_at")
                        or row.get("submitted_at")
                        or job_detail.get("created_at")
                        or row.get("created_at")
                        or "—"
                    )

                    effective_kind = slurm_service.resolve_job_kind(
                        kind=str(row["kind"]),
                        preset=str(row.get("experiment_preset") or ""),
                        script=str(script_val),
                        notes=str(job_detail.get("notes") or ""),
                        log_text=raw_log,
                    )

                    # Header row: Job ID + Status badge + Action buttons
                    header_c1, header_c2 = st.columns(
                        [2, 1], vertical_alignment="center"
                    )

                    with (
                        header_c1,
                        st.container(horizontal=True, vertical_alignment="center"),
                    ):
                        st.markdown(f"### Job `{jid_str or '—'}`")
                        state = str(row["last_state"] or "?")
                        st.badge(
                            state,
                            color=_STATE_COLOR.get(state.upper(), "gray"),
                            icon=":material/circle:",
                        )
                        st.caption(
                            f"**Kind:** `{effective_kind.upper()}` · "
                            f"**Preset:** `{row['experiment_preset'] or 'none'}`"
                        )

                    with (
                        header_c2,
                        st.container(horizontal=True, horizontal_alignment="right"),
                    ):
                        cancellable = jid_str and state.upper() in (
                            "RUNNING",
                            "PENDING",
                            "SUBMITTED",
                            "REQUEUED",
                            "?",
                        )
                        if cancellable and st.button(
                            "Cancel job",
                            type="secondary",
                            icon=":material/cancel:",
                        ):
                            ok, msg = slurm_service.cancel(host, jid_str)
                            if ok:
                                st.success(f"Job {jid_str} cancelled.")
                                cat.update_job_state(local_ws, jid_str, "CANCELLED")
                                st.rerun()
                            else:
                                st.error(f"Cancel failed: {msg}")

                    # Detailed metadata row
                    meta_c1, meta_c2, meta_c3 = st.columns(3)
                    with meta_c1:
                        st.caption(f"**Script:** `{script_val}`")
                    with meta_c2:
                        st.caption(f"**Cluster:** `{cluster_val}`")
                    with meta_c3:
                        st.caption(f"**Submitted:** `{submitted_time}`")

                    overrides_list = job_detail.get("overrides") or row.get("overrides")
                    if overrides_list:
                        overrides_str = (
                            " ".join(overrides_list)
                            if isinstance(overrides_list, list)
                            else str(overrides_list)
                        )
                        st.caption(f"**Hydra overrides:** `{overrides_str}`")

                    # HPO SEARCH / OPTUNA STUDY OVERVIEW
                    if effective_kind == "search":
                        # Every array task is one Optuna worker writing its own
                        # log, so a study's trials are split across them; the
                        # dashboard has to read them together, not just the one
                        # the console happens to show.
                        search_log = "\n".join(
                            raw_log
                            if path == selected_log
                            else slurm_service.tail_log(host, path, int(n_lines_val))
                            for path in (task_logs or [selected_log])
                        )
                        # The `Saving run log to <output_dir>/run.log` banner
                        # that locates the study journal is printed at startup,
                        # so a long-running search has scrolled it out of every
                        # tail — read each worker's head as well.
                        banners = "\n".join(
                            slurm_service.head_log(host, path)
                            for path in (task_logs or [selected_log])
                        )
                        journal_text = study_journal_service.fetch_study_journal_text(
                            host, workdir, job_detail, f"{banners}\n{search_log}"
                        )
                        hpo_dashboard.render(
                            jid_str,
                            journal_text,
                            search_log,
                            preset=str(row.get("experiment_preset") or ""),
                        )

                    # Standard Training Loss Development Card
                    loss_df = training_log_service.extract_loss_history(raw_log)
                    if loss_df.empty and current_log_type == ".err":
                        std_log_path = (
                            log_file_target[:-4] + ".log"
                            if log_file_target.endswith(".err")
                            else log_file_target
                        )
                        raw_std = slurm_service.tail_log(
                            host,
                            slurm_service.remote_log_path(workdir, std_log_path),
                            1000,
                        )
                        loss_df = training_log_service.extract_loss_history(raw_std)

                    if not loss_df.empty and effective_kind != "search":
                        x_col = (
                            "epoch"
                            if "epoch" in loss_df.columns
                            else ("trial" if "trial" in loss_df.columns else "step")
                        )
                        latest_loss = float(loss_df["train_loss"].iloc[-1])
                        min_loss = float(loss_df["train_loss"].min())
                        delta_loss = (
                            float(latest_loss - loss_df["train_loss"].iloc[-2])
                            if len(loss_df) > 1
                            else None
                        )

                        with st.container(border=True):
                            ld_h1, ld_h2 = st.columns(
                                [2, 1], vertical_alignment="center"
                            )
                            with ld_h1:
                                st.markdown("#### Loss Development")
                            with ld_h2:
                                scale_choice = st.segmented_control(
                                    "Scale",
                                    options=["Log", "Linear"],
                                    default="Log",
                                    key=f"loss_scale_{jid_str}",
                                    label_visibility="collapsed",
                                )

                            m1, m2, m3 = st.columns(3, vertical_alignment="center")
                            with m1:
                                st.metric(
                                    "Latest train loss",
                                    f"{latest_loss:.6f}",
                                    delta=(
                                        f"{delta_loss:+.6f}"
                                        if delta_loss is not None
                                        else None
                                    ),
                                    delta_color="inverse",
                                    border=False,
                                )
                            with m2:
                                st.metric(
                                    "Minimum loss",
                                    f"{min_loss:.6f}",
                                    border=False,
                                )
                            with m3:
                                if loss_info and loss_info.epoch is not None:
                                    total_e = loss_info.total_epochs or 100
                                    progress_pct = min(1.0, loss_info.epoch / total_e)
                                    st.metric(
                                        "Epoch progress",
                                        f"{loss_info.epoch} / {total_e}",
                                        f"{progress_pct * 100:.1f}%",
                                        border=False,
                                    )
                                elif loss_info and loss_info.trial is not None:
                                    st.metric(
                                        "HPO trial",
                                        f"#{loss_info.trial}",
                                        border=False,
                                    )
                                else:
                                    st.metric(
                                        "Data points",
                                        f"{len(loss_df)} recorded",
                                        border=False,
                                    )

                            loss_chart = training_log_service.build_loss_chart(
                                loss_df,
                                x_col=x_col,
                                scale_type=scale_choice or "Log",
                                height=200,
                            )
                            st.altair_chart(loss_chart, width="stretch")
                    elif loss_info is not None and effective_kind != "search":
                        with st.container(border=True):
                            st.markdown("#### Training Progress")
                            p_col1, p_col2 = st.columns(2, vertical_alignment="center")
                            with p_col1:
                                st.metric(
                                    "Current train loss",
                                    f"{loss_info.loss:.6f}",
                                    border=False,
                                )
                            with p_col2:
                                if loss_info.epoch is not None:
                                    total_e = loss_info.total_epochs or 100
                                    progress_pct = min(1.0, loss_info.epoch / total_e)
                                    st.metric(
                                        "Epoch progress",
                                        f"{loss_info.epoch} / {total_e}",
                                        f"{progress_pct * 100:.1f}%",
                                        border=False,
                                    )

                    # Log Console Section
                    st.markdown("#### Execution Log")

                    log_ctl1, log_ctl2 = st.columns(
                        [1, 1.5], vertical_alignment="center"
                    )
                    with log_ctl1:
                        st.segmented_control(
                            "Log stream",
                            options=[".log", ".err"],
                            default=".log",
                            key=f"log_type_{jid_str}",
                            label_visibility="collapsed",
                        )
                    with log_ctl2:
                        st.select_slider(
                            "Lines to tail",
                            options=TAIL_SIZES,
                            value=TAIL_SIZES[1],
                            key=f"n_lines_{jid_str}",
                            label_visibility="collapsed",
                        )

                    if len(task_logs) > 1:
                        st.selectbox(
                            "Array task",
                            options=task_logs,
                            index=task_logs.index(selected_log),
                            format_func=_task_log_label,
                            key=f"log_task_{jid_str}",
                            help=(
                                f"{len(task_logs)} array tasks wrote a log for this "
                                "job; the search dashboard above reads all of them."
                            ),
                        )
                    if actual_log_path and actual_log_path != "None":
                        # Same panel as the local run logs (filter, order,
                        # download); the tail size stays above, since it is
                        # what the ssh fetch asked the cluster for.
                        log_view.panel(
                            raw_log,
                            key=f"joblog_{jid_str}",
                            empty=(
                                "(Log file is empty or not yet generated on cluster)"
                            ),
                            show_tail=False,
                        )
                        st.caption(f"Remote path: `{selected_log}`")
                    else:
                        st.info("No remote log path associated with this job.")

                    # Resolved Config Snapshot
                    if job_detail.get("resolved_config"):
                        with st.expander(
                            "Composed config snapshot at submission",
                            icon=":material/tune:",
                        ):
                            st.code(
                                job_detail["resolved_config"],
                                language="yaml",
                                height=280,
                                wrap_lines=True,
                            )

    # VIEW 2: Live SLURM Queue
    elif monitor_view == "Live queue (squeue)":
        st.markdown("### Live SLURM Queue (`squeue --me`)")

        @st.fragment(run_every="15s")
        def _render_live_queue() -> None:
            try:
                live_q = slurm_service.queue(host)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to query squeue: {exc}")
                return

            if live_q.empty:
                st.info(
                    "No active or pending jobs in the queue for current user.",
                    icon=":material/done_all:",
                )
            else:
                st.caption("Auto-refreshes every 15 s")
                st.dataframe(live_q, width="stretch", hide_index=True)

        _render_live_queue()

    # VIEW 3: Cluster Accounting History
    elif monitor_view == "Cluster history (sacct)":
        st.markdown("### Cluster Job History (`sacct`)")
        hist_days = st.select_slider(
            "History window", options=[1, 3, 7, 14, 30], value=7
        )
        try:
            with st.spinner("Fetching sacct history from cluster…"):
                hist_df = slurm_service.history(host, since_days=hist_days)
            if hist_df.empty:
                st.caption("No jobs recorded by sacct within this timeframe.")
            else:
                st.dataframe(hist_df, width="stretch", hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"sacct query failed: {exc}")


# ===========================================================================
# TAB 3: Remote Inference
# ===========================================================================
with tab_infer:
    st.caption(
        "Run inference on remote cluster nodes for large volumes. "
        "Upload/stage input NPZs, dispatch `run_infer.sh`, and sync results locally."
    )

    inf_c1, inf_c2 = st.columns([1, 1], gap="medium")

    # Step 1: Submit Remote Inference
    with inf_c1, st.container(border=True):
        st.markdown("#### 1. Configure & Dispatch Inference")

        models = cat.models_df(local_ws)
        if models.empty:
            st.info(
                "No trained models in catalog. Train or register a model first.",
                icon=":material/inventory_2:",
            )
        else:
            labels = [
                f"{r.alias} ({r.id})" if r.alias else str(r.id)
                for r in models.itertuples()
            ]
            pick = st.selectbox("Catalog model", options=labels, key="rinfer_model")
            model_ref = str(models.iloc[labels.index(pick)]["id"])

            src_mode = st.segmented_control(
                "Input NPZ source",
                options=["Local filesystem path", "Upload file"],
                default="Local filesystem path",
            )
            run_name = st.text_input(
                "Inference run name",
                placeholder="e.g. test_patient_01",
                key="rinfer_name",
                help=(
                    "Unique identifier; remote outputs will be placed in "
                    "outputs/inference_out/<run_name>/"
                ),
            )

            local_npz: Path | None = None
            if src_mode == "Local filesystem path":
                p = st.text_input(
                    "Path to .npz file or folder",
                    placeholder="/path/to/data.npz",
                    key="rinfer_path_input",
                )
                local_npz = Path(p).expanduser() if p.strip() else None
            else:
                uploaded = st.file_uploader(
                    "Upload NPZ", type=["npz"], key="rinfer_upload"
                )
                if uploaded is not None:
                    stage = Path(st.session_state.get("_rinfer_stage") or "")
                    if not stage or not stage.exists():
                        import tempfile

                        stage = Path(tempfile.mkdtemp(prefix="spectro_rinfer_"))
                        st.session_state["_rinfer_stage"] = str(stage)
                    local_npz = stage / uploaded.name
                    local_npz.write_bytes(uploaded.getvalue())
                    st.caption(f"Staged locally at `{local_npz}`")

            ready = (
                local_npz is not None and local_npz.exists() and bool(run_name.strip())
            )

            if st.button(
                "Deploy remote inference",
                type="primary",
                icon=":material/send:",
                disabled=not ready,
                width="stretch",
            ):
                name = run_name.strip()
                remote_in = f"inference_in/{name}"
                remote_out = f"outputs/inference_out/{name}"

                with st.status("Submitting remote inference…", expanded=True) as status:
                    st.write(f"1/2 Staging data to `{host}:{workdir}/{remote_in}/`")
                    remote_service.ensure_remote_dir(host, f"{workdir}/{remote_in}")

                    if local_npz.is_file():
                        ok, msg = remote_service.rsync(
                            str(local_npz), f"{host}:{workdir}/{remote_in}/"
                        )
                    else:
                        ok, msg = remote_service.push_dir(
                            host, local_npz, f"{workdir}/{remote_in}"
                        )

                    if not ok:
                        status.update(label="Data transfer failed", state="error")
                        st.error(msg)
                        st.stop()

                    st.write("2/2 Submitting `run_infer.sh` via sbatch")
                    job_id, output = slurm_service.submit(
                        host,
                        "slurm/run_infer.sh",
                        [model_ref, remote_in, remote_out],
                        workdir,
                    )
                    log_view.box(
                        output, empty="(no output)", height=140, newest_first=False
                    )

                    if job_id is None:
                        status.update(label="Job submission failed", state="error")
                    else:
                        cat.register_job(
                            local_ws,
                            workstation=target,
                            kind="infer",
                            slurm_job_id=job_id,
                            overrides=[model_ref, remote_in, remote_out],
                            sbatch_script="run_infer.sh",
                            output_dir=remote_out,
                            log_path=slurm_service.script_log_path(
                                _SLURM_DIR / "run_infer.sh", job_id
                            ),
                            notes=f"remote inference '{name}'",
                        )
                        status.update(
                            label=f"Inference job {job_id} submitted!",
                            state="complete",
                        )
                        st.success(f"Job **{job_id}** is now running on the cluster.")

    # Step 2: Fetch and Sync Results
    with inf_c2, st.container(border=True):
        st.markdown("#### 2. Fetch Results & Sync")

        inf_jobs = cat.jobs_df(local_ws)
        inf_jobs = (
            inf_jobs[inf_jobs["kind"] == "infer"] if not inf_jobs.empty else inf_jobs
        )

        if inf_jobs.empty:
            st.info(
                "No remote inference jobs recorded in catalog.",
                icon=":material/info:",
            )
        else:
            opts = [
                f"Job {r.slurm_job_id or '—'} · {r.output_dir} ({r.last_state or '?'})"
                for r in inf_jobs.itertuples()
            ]
            sel = st.selectbox(
                "Inference job to fetch", options=opts, key="rinfer_fetch_select"
            )
            job_row = inf_jobs.iloc[opts.index(sel)]
            out_rel = str(job_row["output_dir"])
            local_dest = local_outputs_dir() / "inference_out" / Path(out_rel).name

            st.caption(f"Remote source: `{host}:{workdir}/{out_rel}/`")
            st.caption(f"Local target: `{local_dest}`")

            if st.button(
                "Fetch predictions to local",
                icon=":material/download:",
                width="stretch",
            ):
                with st.status(
                    "Pulling inference predictions…", expanded=True
                ) as status:
                    lines: list[str] = []
                    ok, msg = remote_service.rsync_dir(
                        host,
                        f"{workdir}/{out_rel}",
                        local_dest,
                        on_line=lines.append,
                    )
                    if lines:
                        log_view.box("\n".join(lines), height=180)
                    if not ok:
                        status.update(label="Rsync failed", state="error")
                        st.error(msg)
                    else:
                        status.update(label="Predictions synced!", state="complete")
                        st.success(
                            f"Predictions stored in `{local_dest}`. "
                            "View them on the **Inspect** page."
                        )
