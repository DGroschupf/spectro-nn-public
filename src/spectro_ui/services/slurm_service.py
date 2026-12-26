"""SLURM control over ssh for the Jobs page.

Thin parsers around ``sbatch`` / ``squeue`` / ``sacct`` / ``scontrol`` /
``scancel`` run on the cluster's login node via :func:`remote_service.ssh`,
readers for the ``#SBATCH`` headers of the submit scripts, and the sync that
keeps the catalog's job rows in step with the queue.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pandas as pd

from spectro_ui.services import remote_service

_SUBMITTED_RE = re.compile(r"Submitted batch job (\d+)")
# `#SBATCH --flag=value`, `#SBATCH --flag value`, `#SBATCH -o value`, bare flag.
_DIRECTIVE_RE = re.compile(
    r"^#SBATCH\s+(?P<flag>--?[A-Za-z][\w-]*)(?:[=\s]+(?P<value>\S+))?\s*$"
)

# squeue/sacct field layouts; keep the parse helpers in lockstep.
_QUEUE_FORMAT = "%i|%j|%T|%M|%l|%R"
_QUEUE_COLUMNS = ["job_id", "name", "state", "elapsed", "time_limit", "reason"]
_SACCT_FIELDS = "JobID,JobName,State,Elapsed,Start,End,ExitCode"
_SACCT_COLUMNS = ["job_id", "name", "state", "elapsed", "start", "end", "exit_code"]


def submit(
    host: str,
    script: str,
    args: list[str],
    workdir: str,
    sbatch_opts: list[str] | None = None,
) -> tuple[str | None, str]:
    """``sbatch`` *script* with *args* in *workdir*; return ``(job_id, output)``.

    *sbatch_opts* are passed before the script name, so they override the
    script's own ``#SBATCH`` headers (command line wins). *args* stay after it
    and reach the script as ``$1``, ``$2``, …

    ``job_id`` is ``None`` when submission failed — the combined output then
    carries sbatch's error message.
    """
    combined, rc = _sbatch(host, script, args, workdir, sbatch_opts)
    if rc != 0:
        return None, combined or f"sbatch exited with {rc}"
    match = _SUBMITTED_RE.search(combined)
    return (match.group(1) if match else None), combined


def dry_run_submit(
    host: str,
    script: str,
    args: list[str],
    workdir: str,
    sbatch_opts: list[str] | None = None,
) -> tuple[bool, str]:
    """``sbatch --test-only`` the same command: would SLURM accept it?

    Nothing is queued — this catches a rejected flag combination or an
    unsatisfiable resource request before the real submit.
    """
    combined, rc = _sbatch(
        host, script, args, workdir, ["--test-only", *(sbatch_opts or [])]
    )
    return rc == 0, combined or f"sbatch exited with {rc}"


def _sbatch(
    host: str,
    script: str,
    args: list[str],
    workdir: str,
    sbatch_opts: list[str] | None,
) -> tuple[str, int]:
    """Run one ``sbatch`` over ssh; return its combined output and exit code."""
    quoted = " ".join(shlex.quote(a) for a in args)
    opts = " ".join(shlex.quote(o) for o in sbatch_opts or [])
    cmd = (
        f"cd {shlex.quote(workdir)} && sbatch "
        f"{opts + ' ' if opts else ''}{shlex.quote(script)} {quoted}"
    )
    out, err, rc = remote_service.ssh(host, cmd, timeout=60)
    return (out + "\n" + err).strip(), rc


def script_directives(script: Path) -> dict[str, str]:
    """``#SBATCH`` headers of *script* as ``flag -> value`` (``''`` when bare).

    Long and short forms are kept as written (``--gres``, ``-o``); an
    unreadable script yields an empty mapping.
    """
    try:
        text = Path(script).read_text(encoding="utf-8")
    except OSError:
        return {}
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = _DIRECTIVE_RE.match(line.strip())
        if match:
            found[match["flag"]] = match["value"] or ""
    return found


def parse_gres(gres: str) -> tuple[str | None, int]:
    """Split a ``--gres`` value into ``(gpu_type, count)``.

    ``gpu:b200:2`` → ``("b200", 2)``; ``gpu:2`` → ``(None, 2)``. Anything that
    is not a gpu request yields ``(None, 0)``.
    """
    parts = gres.split(":")
    if not parts or parts[0] != "gpu":
        return None, 0
    if len(parts) == 3 and parts[2].isdigit():
        return parts[1], int(parts[2])
    if len(parts) == 2 and parts[1].isdigit():
        return None, int(parts[1])
    return (parts[1] if len(parts) > 1 else None), 1


def script_log_path(script: Path, job_id: str, task_id: str = "0") -> str | None:
    """Where *script*'s stdout lands for *job_id*, from its ``-o`` header.

    SLURM's filename patterns are filled in: ``%j``/``%A`` become the job id,
    ``%a`` the array task (*task_id*, the first one by default — an array job
    writes one log per task, and :func:`array_log_paths` finds the rest),
    ``%x`` the job name. ``None`` when the script declares no output path.
    """
    directives = script_directives(script)
    pattern = directives.get("-o") or directives.get("--output")
    if not pattern:
        return None
    name = directives.get("--job-name") or directives.get("-J") or "job"
    for token, value in (
        ("%A", job_id),
        ("%j", job_id),
        ("%a", task_id),
        ("%x", name),
    ):
        pattern = pattern.replace(token, value)
    return pattern


# ``logs/spectro_search_123456_0.log`` -> stem ``…_123456``, task ``0``. The
# trailing ``_<digits>`` only reads as an array task when a job id precedes it,
# so a plain ``logs/spectro_123456.log`` never matches.
_ARRAY_LOG_RE = re.compile(r"^(?P<stem>.*_\d+)_(?P<task>\d+)(?P<ext>\.[A-Za-z]+)$")


def array_log_paths(host: str, workdir: str, log_path: str) -> list[str]:
    """Every array-task sibling of *log_path* that exists on the cluster.

    A search array runs one Optuna worker per task, each writing its own log,
    so the trials of a study are split across several files. Returns absolute
    paths, task order, and falls back to ``[log_path]`` for a non-array job or
    an unreachable host — the caller always gets something to read.
    """
    resolved = remote_log_path(workdir, log_path)
    if not resolved:
        return []
    match = _ARRAY_LOG_RE.match(Path(resolved).name)
    if not match:
        return [resolved]
    directory = str(Path(resolved).parent)
    # The `*` must stay OUTSIDE the quotes. shlex.quote() over the whole
    # pattern produced `ls -1 '.../spectro_search_123456_*.log'`, where the
    # remote shell reads the star literally: ls exited 2, the function fell
    # back to [resolved], and the Logs page showed one task of a search array
    # instead of all of them. Quoting the fixed parts separately keeps a
    # directory with a space safe while leaving the star glob-active.
    prefix = f"{directory}/{match['stem']}_"
    pattern = f"{shlex.quote(prefix)}*{shlex.quote(match['ext'])}"
    out, _, rc = remote_service.ssh(host, f"ls -1 {pattern} 2>/dev/null", timeout=15)
    found = [line.strip() for line in out.splitlines() if line.strip()]
    return sorted(found, key=_array_task_sort_key) if rc == 0 and found else [resolved]


def _array_task_sort_key(path: str) -> tuple[int, str]:
    """Order array logs by task number, so task 10 follows task 9."""
    match = _ARRAY_LOG_RE.match(Path(path).name)
    return (int(match["task"]) if match else -1, path)


def resource_opts(
    *,
    gpu_type: str | None = None,
    gpu_count: int | None = None,
    partition: str | None = None,
    cpus_per_gpu: int | None = None,
    memory: str | None = None,
    time_limit: str | None = None,
    qos: str | None = None,
    account: str | None = None,
) -> list[str]:
    """Build sbatch flags from resource choices; blank/None fields are skipped.

    ``gpu_type`` without ``gpu_count`` implies one GPU; ``gpu_count`` without a
    type asks for any GPU model.
    """
    opts: list[str] = []
    if gpu_type or gpu_count:
        count = gpu_count or 1
        opts.append(
            f"--gres=gpu:{gpu_type}:{count}" if gpu_type else f"--gres=gpu:{count}"
        )
    for flag, value in (
        ("--partition", partition),
        ("--cpus-per-gpu", cpus_per_gpu),
        ("--mem", memory),
        ("--time", time_limit),
        ("--qos", qos),
        ("--account", account),
    ):
        if value not in (None, "", 0):
            opts.append(f"{flag}={value}")
    return opts


def _parse_pipe_table(text: str, columns: list[str]) -> pd.DataFrame:
    """Parse ``a|b|c`` lines into a DataFrame with *columns*."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) == len(columns):
            rows.append(parts)
    return pd.DataFrame(rows, columns=columns)


def queue(host: str) -> pd.DataFrame:
    """The caller's pending/running jobs from ``squeue --me``."""
    out, err, rc = remote_service.ssh(
        host, f"squeue --me -h -o '{_QUEUE_FORMAT}'", timeout=30
    )
    if rc != 0:
        raise RuntimeError(err.strip() or "squeue failed")
    return _parse_pipe_table(out, _QUEUE_COLUMNS)


def history(host: str, since_days: int = 7) -> pd.DataFrame:
    """Finished (and running) jobs from ``sacct`` over the last *since_days*.

    ``-X`` keeps only the allocation rows (no ``.batch``/``.extern`` steps).
    """
    cmd = f"sacct -X -n -P --format={_SACCT_FIELDS} -S now-{int(since_days)}days"
    out, err, rc = remote_service.ssh(host, cmd, timeout=30)
    if rc != 0:
        raise RuntimeError(err.strip() or "sacct failed")
    return _parse_pipe_table(out, _SACCT_COLUMNS)


_ARRAY_STATE_PRIORITY = [
    "RUNNING",
    "PENDING",
    "REQUEUED",
    "SUBMITTED",
    "FAILED",
    "OUT_OF_MEMORY",
    "TIMEOUT",
    "NODE_FAIL",
    "CANCELLED",
    "COMPLETED",
]


def _aggregate_array_state(states: list[str]) -> str:
    """Roll up per-task array states into one overall job state.

    Picks the most "active"/severe state present (RUNNING beats PENDING beats
    FAILED beats COMPLETED, …) so a job with any task still going doesn't
    read as finished.
    """
    for candidate in _ARRAY_STATE_PRIORITY:
        if candidate in states:
            return candidate
    return states[0] if states else "COMPLETED"


def _lookup_id_state(slurm_id: str, state_map: dict[str, str]) -> str | None:
    """State for *slurm_id*, matching array task ids like ``<id>_0`` too.

    ``sbatch`` returns the parent array job id, but ``squeue``/``sacct``
    report each array task under ``<id>_<task>``; the catalog only ever
    knows the parent id.
    """
    if slurm_id in state_map:
        return state_map[slurm_id]
    prefix = f"{slurm_id}_"
    matches = [v for k, v in state_map.items() if k.startswith(prefix)]
    if matches:
        return _aggregate_array_state(matches)
    return None


def job_states(host: str, job_ids: list[str]) -> dict[str, str]:
    """Current sacct state per job id (e.g. RUNNING, COMPLETED, FAILED).

    Array jobs are aggregated: a job with any running/pending task reports
    as such even though sacct lists each task separately.

    An unreachable host is reported as "no states", which is right for callers
    that only want to display what they can. Callers that would otherwise read
    the empty map as "these jobs are gone" must use :func:`_sacct_states` and
    check the reachability flag instead.
    """
    return _sacct_states(host, job_ids)[0]


def _sacct_states(host: str, job_ids: list[str]) -> tuple[dict[str, str], bool]:
    """``(states, answered)`` — ``answered`` is False when sacct never ran.

    A failed ssh and a job sacct has never heard of both yield an empty map,
    and they mean opposite things: "I cannot see the cluster" versus "this job
    is finished and out of the queue". The flag keeps them apart.
    """
    if not job_ids:
        return {}, True
    ids = ",".join(shlex.quote(j) for j in job_ids)
    out, _, rc = remote_service.ssh(
        host, f"sacct -X -n -P --format=JobID,State -j {ids}", timeout=30
    )
    if rc != 0:
        return {}, False
    raw: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 2 and parts[0]:
            # Strip e.g. "CANCELLED by 12345" to the bare state token.
            raw[parts[0]] = parts[1].split()[0] if parts[1] else ""
    states: dict[str, str] = {}
    for jid in job_ids:
        val = _lookup_id_state(jid, raw)
        if val:
            states[jid] = val
    return states, True


_ARRAY_ID_RE = re.compile(r"^(\d+)")


def base_job_id(job_id: str) -> str:
    """Parent id of a SLURM job: ``12345_3`` / ``12345_[4-7]`` → ``12345``.

    ``squeue`` reports array *tasks*, while ``sbatch`` and the catalog only
    ever know the parent id; comparing the two needs this normalisation.
    """
    text = str(job_id or "").strip()
    match = _ARRAY_ID_RE.match(text)
    return match.group(1) if match else text


#: ``scontrol show job`` prints these alone on their line precisely because
#: the value may contain spaces; the rest are packed several per line.
_SCONTROL_LINE_KEYS = ("Command", "WorkDir", "StdOut", "StdErr")
_SCONTROL_TOKEN_KEYS = ("JobName", "JobState")


def _scontrol_line_fields(text: str) -> dict[str, str]:
    """The one-per-line ``scontrol`` fields, whose values may contain spaces."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        key, _, value = line.strip().partition("=")
        value = value.strip()
        if key in _SCONTROL_LINE_KEYS and key not in found and value != "(null)":
            found[key] = value
    return {k: v for k, v in found.items() if v}


def _scontrol_token_fields(text: str) -> dict[str, str]:
    """The ``scontrol`` fields packed several to a line, read as bare tokens."""
    found: dict[str, str] = {}
    for key in _SCONTROL_TOKEN_KEYS:
        match = re.search(rf"\b{key}=(\S*)", text)
        if match and match.group(1) not in ("", "(null)"):
            found[key] = match.group(1)
    return found


def _parse_scontrol(text: str) -> dict[str, str]:
    """Pull the fields of interest out of ``scontrol show job`` output.

    An array job prints one block per task; the first task's values win,
    which is the same task :func:`script_log_path` points at.
    """
    return {**_scontrol_line_fields(text), **_scontrol_token_fields(text)}


def job_details(host: str, job_id: str) -> dict[str, str]:
    """What ``scontrol`` knows about *job_id*: script, workdir, log paths.

    Empty when the scheduler no longer holds the job (``scontrol`` forgets
    jobs shortly after they end) or the host is unreachable.
    """
    out, _, rc = remote_service.ssh(
        host, f"scontrol show job {shlex.quote(str(job_id))}", timeout=30
    )
    return _parse_scontrol(out) if rc == 0 else {}


def remote_log_path(workdir: str, log_path: str) -> str:
    """Resolve a catalog log path against *workdir*, leaving absolutes alone.

    Jobs submitted from the page store the script's relative ``-o`` pattern;
    jobs adopted from the queue store the absolute path ``scontrol`` reported
    for them, which must not be re-rooted onto *workdir*.
    """
    path = str(log_path or "").strip()
    if not path or path == "None":
        return ""
    return path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"


def tail_log(host: str, path: str, lines: int = 120) -> str:
    """Last *lines* of a remote log file (empty string when unreadable)."""
    out, _, rc = remote_service.ssh(
        host, f"tail -n {int(lines)} {shlex.quote(path)} 2>/dev/null", timeout=30
    )
    return out if rc == 0 else ""


def head_log(host: str, path: str, lines: int = 60) -> str:
    """First *lines* of a remote log file (empty string when unreadable).

    A run's banner — the ``Saving run log to …`` line that names its
    ``output_dir`` — is printed at startup, so a long search has long since
    scrolled it out of any tail. Reading the head is the only way to recover
    where that job's study journal lives.
    """
    out, _, rc = remote_service.ssh(
        host, f"head -n {int(lines)} {shlex.quote(path)} 2>/dev/null", timeout=30
    )
    return out if rc == 0 else ""


def cancel(host: str, job_id: str) -> tuple[bool, str]:
    """``scancel`` a job; returns ``(ok, message)``."""
    out, err, rc = remote_service.ssh(
        host, f"scancel {shlex.quote(job_id)}", timeout=30
    )
    msg = (out + "\n" + err).strip()
    return rc == 0, msg or ("cancelled" if rc == 0 else "scancel failed")


def cluster_git_rev(host: str, workdir: str) -> str:
    """Short git revision of the cluster checkout (what a submit will run)."""
    out, _, rc = remote_service.ssh(
        host,
        f"cd {shlex.quote(workdir)} && git rev-parse --short HEAD "
        "&& git status --porcelain | head -1",
        timeout=20,
    )
    if rc != 0:
        return ""
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    rev = lines[0]
    return f"{rev} (dirty)" if len(lines) > 1 else rev


def _sync_slurm_job_state(
    slurm_id: str,
    q_map: dict[str, str],
    sacct_states: dict[str, str],
    *,
    answered: bool = True,
) -> str | None:
    """New state for a SLURM job (array-task-aware); ``None`` = leave it alone.

    Absent from both squeue and sacct used to mean COMPLETED unconditionally.
    But an unreachable cluster produces exactly that: ``queue()`` raises and
    the page swallows it into an empty DataFrame, ``sacct`` exits non-zero and
    returns an empty map -- so one dropped VPN marked every SUBMITTED /
    PENDING / RUNNING job COMPLETED. That write is permanent: the sweep only
    revisits rows in ``open_states``, so a three-day training run still going
    on the cluster read COMPLETED forever, and the Jobs page stopped following
    its log.

    *answered* is False when a query we needed did not reach the cluster; then
    "I saw nothing" carries no information and the catalog row is left as it
    is until the cluster is back.
    """
    q_state = _lookup_id_state(slurm_id, q_map)
    if q_state:
        return q_state
    s_state = _lookup_id_state(slurm_id, sacct_states)
    if s_state:
        return s_state
    return "COMPLETED" if answered else None


def _sync_local_job_state(local_ws: str, row_id: str) -> str:
    """Determine new state for a local job by checking PID."""
    from spectro_ui.services import catalog_service as cat
    from spectro_ui.services import compute_service

    try:
        job = cat.get_job(local_ws, row_id)
        notes = str(job.get("notes") or "")
        if "pid=" in notes:
            pid_str = (
                notes.rsplit("pid=", maxsplit=1)[-1].split(";", maxsplit=1)[0].strip()
            )
            if pid_str.isdigit() and compute_service.pid_running(int(pid_str)):
                return "RUNNING"
    except Exception:  # noqa: BLE001 - a stale pid file must not break the status column
        pass
    return "STOPPED"


def queue_state_map(queue_df: pd.DataFrame) -> dict[str, str]:
    """``job_id -> STATE`` from a ``squeue`` snapshot; array task ids kept as-is."""
    if queue_df.empty or "job_id" not in queue_df.columns:
        return {}
    return {
        str(k): str(v).upper()
        for k, v in zip(queue_df["job_id"], queue_df["state"], strict=False)
    }


def _fetch_queue_map(
    host: str, preloaded: dict[str, str] | None = None
) -> tuple[dict[str, str], bool]:
    """``(states, answered)`` from ``squeue``, reusing *preloaded* if given.

    *preloaded* is a snapshot the caller already took successfully, so it
    counts as answered even when empty. A caller whose own ``squeue`` call
    failed must pass ``None``, not ``{}`` -- see ``_sync_slurm_job_state``.
    """
    if preloaded is not None:
        return preloaded, True
    try:
        return queue_state_map(queue(host)), True
    except Exception:  # noqa: BLE001 - squeue being unavailable degrades to an empty state map
        pass
    return {}, False


def sync_pending_job_states(
    host: str,
    local_ws: str,
    jobs: pd.DataFrame,
    queue_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Auto-sync status of active/unfinished jobs using squeue + sacct and local PID.

    Updates catalog entries in-place for any job that transitioned state.
    Pass *queue_map* (as built by :func:`queue_state_map`) when the caller
    already holds a ``squeue`` snapshot, so the page needs one round trip
    instead of two.
    """
    if jobs.empty:
        return {}

    from spectro_ui.services import catalog_service as cat

    open_states = {"SUBMITTED", "PENDING", "RUNNING", "REQUEUED", None, ""}
    active_mask = jobs["last_state"].isin(open_states) | jobs["last_state"].isna()
    active_jobs = jobs[active_mask]
    if active_jobs.empty:
        return {}

    slurm_mask = active_jobs["slurm_job_id"].notna() & (
        active_jobs["slurm_job_id"] != ""
    )
    slurm_jobs = active_jobs[slurm_mask]
    local_jobs = active_jobs[~slurm_mask]

    updated: dict[str, str] = {}

    if not slurm_jobs.empty:
        q_map, queue_ok = _fetch_queue_map(host, queue_map)
        slurm_ids = [str(j) for j in slurm_jobs["slurm_job_id"] if j]
        missing_ids = [j for j in slurm_ids if _lookup_id_state(j, q_map) is None]
        sacct_states, sacct_ok = _sacct_states(host, missing_ids)
        # Only a job that both live queries agreed they cannot see is finished.
        answered = queue_ok and sacct_ok

        for row in slurm_jobs.itertuples():
            row_id = str(row.id)
            s_id = str(row.slurm_job_id)
            cur_state = str(row.last_state or "").upper()
            new_state = _sync_slurm_job_state(
                s_id, q_map, sacct_states, answered=answered
            )
            if new_state is not None and new_state != cur_state:
                try:
                    cat.update_job_state(local_ws, row_id, new_state)
                    updated[row_id] = new_state
                except Exception:  # noqa: BLE001 - one un-updatable job row must not abort the sweep
                    pass

    for row in local_jobs.itertuples():
        row_id = str(row.id)
        cur_state = str(row.last_state or "").upper()
        new_state = _sync_local_job_state(local_ws, row_id)
        if new_state != cur_state:
            try:
                cat.update_job_state(local_ws, row_id, new_state)
                updated[row_id] = new_state
            except Exception:  # noqa: BLE001 - one un-updatable job row must not abort the sweep
                pass

    return updated


_PRESET_RE = re.compile(r"\+?experiment=([\w.-]+)")


def _preset_from_args(args: list[str]) -> str | None:
    """The experiment preset named in a submit script's arguments, if any.

    Training scripts take one Hydra override string (``+experiment=exp1 …``);
    ``run_search.sh`` / ``run_eval.sh`` take the bare preset name as ``$1``.
    """
    for arg in args:
        match = _PRESET_RE.search(arg)
        if match:
            return match.group(1)
    head = args[0].split()[0] if args and args[0].split() else ""
    return head if head and "=" not in head and not head.startswith("-") else None


def _adopted_job_fields(
    host: str, job_id: str, job_name: str, target_ws: str
) -> dict[str, object]:
    """Catalog fields for a queue job the page never submitted itself.

    Everything is reconstructed from ``scontrol``: ``Command`` carries the
    script path and its arguments, ``StdOut`` the log path SLURM actually
    resolved (absolute, and already array-task specific).
    """
    info = job_details(host, job_id)
    try:
        parts = shlex.split(info.get("Command", ""))
    except ValueError:  # an unbalanced quote in the recorded command line
        parts = info.get("Command", "").split()
    script = Path(parts[0]).name if parts else ""
    args = parts[1:]
    preset = _preset_from_args(args)
    return {
        "workstation": target_ws,
        "kind": resolve_job_kind(
            kind="", preset=preset or "", script=script, notes=job_name
        ),
        "slurm_job_id": job_id,
        "experiment_preset": preset,
        "overrides": args or None,
        "sbatch_script": script or None,
        "log_path": info.get("StdOut") or None,
        "notes": f"adopted from squeue; job name '{job_name}'",
    }


def adopt_untracked_jobs(
    host: str,
    local_ws: str,
    target_ws: str,
    jobs: pd.DataFrame,
    queue_df: pd.DataFrame,
) -> list[str]:
    """Record catalog rows for live SLURM jobs the catalog has never seen.

    A job started from a cluster shell — or from another machine, or before
    this catalog existed — shows up in ``squeue`` but owns no catalog row, so
    the Monitor tab counted it as running while the inspector below had no
    entry to open its log on. Adopting it closes that gap.

    Returns the slurm ids adopted (parent ids for array jobs).
    """
    if queue_df.empty or "job_id" not in queue_df.columns:
        return []

    from spectro_ui.services import catalog_service as cat

    known = (
        {base_job_id(j) for j in jobs["slurm_job_id"] if j}
        if not jobs.empty and "slurm_job_id" in jobs.columns
        else set()
    )
    adopted: list[str] = []
    for raw_id, name, state in zip(
        queue_df["job_id"],
        queue_df.get("name", []),
        queue_df.get("state", []),
        strict=False,
    ):
        job_id = base_job_id(raw_id)
        if not job_id or job_id in known:
            continue
        known.add(job_id)
        try:
            cat.register_job(
                local_ws, **_adopted_job_fields(host, job_id, str(name), target_ws)
            )
            cat.update_job_state(local_ws, job_id, str(state).upper())
        except Exception:  # noqa: BLE001 - one unadoptable job must not abort the sweep
            continue
        adopted.append(job_id)
    return adopted


#: Job kind -> the substrings that identify it, checked in order. Each entry
#: lists which haystacks it may match, because "eval" in the notes means
#: something different from "eval" in the script name.
_KIND_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("finalize", ("finalize",)),
    ("retrain", ("retrain",)),
    ("eval", ("eval",)),
)


def _is_search(kind: str, preset: str, script: str, notes: str, log_text: str) -> bool:
    """Whether the job is a hyperparameter search, by metadata or log evidence."""
    return (
        "search" in kind
        or "hpo" in kind
        or "search" in script
        or preset.startswith("search_")
        or "hyper_" in preset
        or "spectronn_search" in notes
        or "spectronn_search" in log_text
        or "[trial " in log_text
        or "optuna" in log_text
        or "study.journal" in log_text
    )


def resolve_job_kind(
    kind: str,
    preset: str = "",
    script: str = "",
    notes: str = "",
    log_text: str = "",
) -> str:
    """Robustly detect the effective kind of a job from its metadata and logs."""
    k = (kind or "").lower()
    p = (preset or "").lower()
    s = (script or "").lower()
    n = (notes or "").lower()
    l_txt = (log_text or "").lower()

    if _is_search(k, p, s, n, l_txt):
        return "search"
    for resolved, needles in _KIND_RULES:
        if any(needle in field for needle in needles for field in (k, s, p)):
            return resolved
    if "infer" in k or "infer" in s:
        return "infer"
    if "resume" in k or "resume" in s or "resumed from" in n:
        return "resume"
    return kind or "train"
