"""Search — inspect an Optuna study from a registered catalog job or a path.

Two sources, same dashboard (``components.hpo_dashboard``, shared with the
Jobs and Run pages' per-job HPO views):

* **Registered search** — any catalog job (local or cluster) whose kind
  resolves to "search". The journal is read straight off disk for a local
  job, over ssh for a job dispatched to a peer workstation.
* **Path** — a ``study.journal`` file, or a run directory containing one
  (``study.journal`` or ``optuna/study.journal``), given by hand. Useful for
  a study whose catalog job record is gone, or one that was never
  registered at all.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_ui.components import hpo_dashboard
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import slurm_service, study_journal_service

st.title(":material/travel_explore: Search analysis")
st.caption(
    "Inspect an Optuna hyperparameter search: trial history, parameter "
    "importance and the sampler's trajectory through parameter space."
)

_JOURNAL_CANDIDATES = ("study.journal", "optuna/study.journal")


def _registered_searches(workstation: str) -> pd.DataFrame:
    """Catalog jobs whose kind/preset/script look like an Optuna search."""
    jobs = cat.jobs_df(workstation)
    if jobs.empty:
        return jobs
    scripts = (
        jobs["sbatch_script"] if "sbatch_script" in jobs.columns else pd.Series("")
    )
    is_search = [
        slurm_service.resolve_job_kind(
            kind=str(k), preset=str(p or ""), script=str(s or "")
        )
        == "search"
        for k, p, s in zip(
            jobs["kind"], jobs["experiment_preset"], scripts, strict=False
        )
    ]
    return jobs[pd.Series(is_search, index=jobs.index)]


def _resolve_journal_path(p: Path) -> Path | None:
    """*p* itself if it's a journal file, else the first candidate under it."""
    if p.is_file():
        return p
    if p.is_dir():
        for candidate in _JOURNAL_CANDIDATES:
            found = p / candidate
            if found.is_file():
                return found
    return None


local_ws = cat.active_workstation()
search_jobs = _registered_searches(local_ws)

source = st.segmented_control(
    "Source",
    options=["Registered search", "Path to journal or run dir"],
    default=(
        "Registered search" if not search_jobs.empty else "Path to journal or run dir"
    ),
    key="search_analysis_source",
)

if source == "Registered search":
    if search_jobs.empty:
        st.info(
            "No catalog job here looks like an Optuna search — launch one "
            "from **Run** (local) or **Jobs** (cluster), or switch to a path.",
            icon=":material/info:",
        )
    else:
        labels = [
            f"{r.experiment_preset or '—'} · {r.workstation} · "
            f"job {r.slurm_job_id or r.id} ({r.last_state or '?'})"
            for r in search_jobs.itertuples()
        ]
        pick = st.selectbox(
            "Registered search job", options=labels, key="search_analysis_job"
        )
        row = search_jobs.iloc[labels.index(pick)]
        job_detail = cat.get_job(local_ws, str(row["id"]))

        row_ws = str(row.get("workstation") or local_ws)
        remote_host = cat.ssh_host_for(row_ws) if row_ws != local_ws else None
        host = remote_host or ""
        workdir = cat.resolved_paths(row_ws)["base_dir"] if remote_host else ""

        with st.spinner("Reading study.journal…"):
            journal_text = study_journal_service.fetch_study_journal_text(
                host, workdir, job_detail
            )
        if not journal_text.strip():
            st.warning(
                "Could not find a `study.journal` for this job — it may not "
                "have started yet, its output moved, or its preset name fits "
                "more than one study (a restart next to its predecessor) and "
                "no `study_name` is on record to tell them apart. Try a "
                "manual path instead.",
                icon=":material/warning:",
            )
        hpo_dashboard.render(
            f"reg_{row['id']}",
            journal_text,
            preset=str(row.get("experiment_preset") or ""),
        )
else:
    st.caption(
        "Point at the search's `study.journal` file, or the run directory "
        "that contains it (`study.journal` or `optuna/study.journal`)."
    )
    path_str = st.text_input(
        "Path",
        value="",
        key="search_analysis_path",
        placeholder="/path/to/output_dir or /path/to/study.journal",
    )
    if not path_str.strip():
        st.caption("Enter a path above to load a study.")
    else:
        p = Path(path_str.strip()).expanduser()
        journal_path = _resolve_journal_path(p)
        if journal_path is None:
            st.error(
                f"No `study.journal` found at or under `{p}`.",
                icon=":material/error:",
            )
        else:
            try:
                journal_text = journal_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError as exc:
                st.error(f"Could not read `{journal_path}`: {exc}")
            else:
                st.caption(f"Reading `{journal_path}`")
                hpo_dashboard.render(
                    f"path_{journal_path}", journal_text, preset=p.name
                )
