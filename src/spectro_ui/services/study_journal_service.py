"""Find, fetch and parse an Optuna search's study journal.

A search's journal is located from its log (the run-log and ``journal:``
lines it prints) or by searching the cluster; its trials are parsed into
:class:`HPOTrialInfo` rows, with the log's trial lines as a fallback.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from spectro_ui.services import remote_service, slurm_service

# `spectro` logs this line at the top of every run, so a search's real
# `data.output_dir` is readable straight off its log — the one place the page
# does not have to guess how a preset names its output folder.
_RUN_LOG_LINE_RE = re.compile(r"Saving run log to\s+(?P<path>\S+?)/run\.log")
# Optuna's own storage URL, should the log or config echo it verbatim.
_JOURNAL_URL_RE = re.compile(r"journal:(?:/{1,3})(?P<path>[^\s'\"\\#]+study\.journal)")


def _journal_paths_in_text(text: str) -> list[str]:
    """Journal paths a run's log or composed config states outright.

    Two forms are understood: the ``journal://…`` storage URL and the
    ``Saving run log to <output_dir>/run.log`` banner, whose directory holds
    ``optuna/study.journal``.
    """
    found: list[str] = []
    for match in _JOURNAL_URL_RE.finditer(text):
        path = match["path"]
        found.append(path if path.startswith("/") else f"/{path}")
    for match in _RUN_LOG_LINE_RE.finditer(text):
        out_dir = match["path"].rstrip("/")
        found.append(f"{out_dir}/optuna/study.journal")
        found.append(f"{out_dir}/study.journal")
    return found


def _collect_journal_candidates(
    workdir: str, job_detail: dict, log_text: str = ""
) -> list[str]:
    candidates: list[str] = _journal_paths_in_text(log_text)
    cfg_raw = job_detail.get("resolved_config") or ""
    candidates.extend(_journal_paths_in_text(cfg_raw))

    out_dir = str(job_detail.get("output_dir") or "").strip()
    if out_dir:
        candidates.append(f"{out_dir}/optuna/study.journal")
        candidates.append(f"{out_dir}/study.journal")

    preset = str(job_detail.get("experiment_preset") or "").strip()
    if preset:
        candidates.append(f"{workdir}/outputs/{preset}/optuna/study.journal")
        candidates.append(f"{workdir}/outputs/{preset}/study.journal")
        candidates.append(f"outputs/{preset}/optuna/study.journal")
        candidates.append(f"outputs/{preset}/study.journal")

    seen = set()
    unique = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


# ``optimization.study_name: <name>`` as a resolved config (YAML) prints it.
_STUDY_NAME_RE = re.compile(r"^\s*study_name:\s*['\"]?(?P<name>[^\s'\"#]+)", re.M)
# Lines to inspect for the CREATE_STUDY record; it is the journal's first line,
# the slack covers a stray blank or a second worker's own CREATE record.
_JOURNAL_HEADER_LINES = 20


def expected_study_name(job_detail: dict, log_text: str = "") -> str:
    """The Optuna ``study_name`` this job's config declares, or ``""``.

    Read from the catalog's resolved config first, then from the log. This
    is the one identifier that tells two studies apart when their output
    dirs and presets share a name (``search_arch_v7`` runs both
    ``exp1-search-arch-v7`` and its restart ``exp1-search-arch-v7b``).
    """
    for text in (job_detail.get("resolved_config") or "", log_text or ""):
        match = _STUDY_NAME_RE.search(str(text))
        if match:
            return match["name"]
    return ""


def journal_study_name(journal_text: str) -> str:
    """The ``study_name`` a journal's CREATE_STUDY record carries, or ``""``."""
    for line in journal_text.splitlines()[:_JOURNAL_HEADER_LINES]:
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("op_code") == 0:
            return str(data.get("study_name") or "")
    return ""


def _journal_belongs_to(journal_text: str, expected: str) -> bool:
    """False only when both names are known and disagree.

    A journal without a readable CREATE record cannot be checked, and a job
    whose config names no study cannot check — both pass, as before.
    """
    if not expected:
        return True
    found = journal_study_name(journal_text)
    return not found or found == expected


def _read_local_journal(candidates: list[str], workdir: str, expected: str = "") -> str:
    for c in candidates:
        p = Path(c if c.startswith("/") else f"{workdir}/{c}")
        if p.is_file() and p.stat().st_size > 0:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - an unreadable log file renders as empty output
                continue
            if _journal_belongs_to(text, expected):
                return text
    return ""


def _read_remote_journal(
    host: str, candidates: list[str], workdir: str, expected: str = ""
) -> str:
    for c in candidates:
        remote_path = c if c.startswith("/") else f"{workdir}/{c}"
        out, _, rc = remote_service.ssh(
            host, f"cat {shlex.quote(remote_path)} 2>/dev/null", timeout=30
        )
        if rc == 0 and out.strip() and _journal_belongs_to(out, expected):
            return out
    return ""


def _log_banners(host: str, workdir: str, job_detail: dict, lines: int = 200) -> str:
    """The head of every log the job wrote, where the output-dir banner sits.

    Lets a caller that holds no log text (the Search page reads a catalog row,
    not a console) still locate the journal through ``Saving run log to``
    rather than through a guess from the preset name.
    """
    log_path = str(job_detail.get("log_path") or "").strip()
    if not log_path or log_path == "None":
        return ""
    if host:
        return "\n".join(
            slurm_service.head_log(host, path, lines)
            for path in slurm_service.array_log_paths(host, workdir, log_path)
        )
    local = Path(log_path)
    if not local.is_absolute():
        local = Path(workdir or ".") / log_path
    if not local.is_file():
        return ""
    try:
        with local.open(encoding="utf-8", errors="replace") as fh:
            return "".join(line for _, line in zip(range(lines), fh, strict=False))
    except OSError:
        return ""


def _normalize_path_token(text: str) -> str:
    """Fold ``-``/``_`` and case out so preset names match dir names loosely.

    Output dirs are hand-written per experiment yaml and don't reliably
    reuse the preset name verbatim (``search_l1_v5`` preset -> ``outputs/
    exp1-search-l1-v5`` dir: underscores vs dashes, plus an ``exp1-`` prefix).
    """
    return re.sub(r"[-_]", "", text.lower())


def _search_cluster_journal(
    host: str, workdir: str, preset: str, expected: str = ""
) -> str:
    """Find *preset*'s study.journal under outputs/ by name, never by guessing.

    Only ever reads a file whose path is confirmed to reference *preset* —
    it must never fall back to "the first journal found," which would
    silently show one job's HPO data on a different job's page.

    A preset name is a substring match, so it can fit several studies at
    once (``search_arch_v7`` names both ``exp1-search-arch-v7`` and its
    restart ``exp1-search-arch-v7b``). Then only the journal whose own
    ``study_name`` equals *expected* is returned; with nothing to check
    against, an ambiguous match returns ``""`` rather than the first hit.
    """
    if not preset:
        return ""
    # -maxdepth keeps the walk off the run dirs' checkpoint/prediction trees:
    # journals sit at outputs/<run>/optuna/study.journal, three levels down.
    # Without it the find outlives its ssh timeout on a populated NFS share
    # and the page reports "no journal" for a study that is plainly there.
    find_cmd = (
        f"find {shlex.quote(workdir)}/outputs -maxdepth 4 -name study.journal "
        "-type f 2>/dev/null | head -50"
    )
    out, _, rc = remote_service.ssh(host, find_cmd, timeout=30)
    if rc != 0 or not out.strip():
        return ""
    lines = [p.strip() for p in out.splitlines() if p.strip()]
    # "archived/search_l1_v5" names the same output dir as "search_l1_v5".
    preset_norm = _normalize_path_token(preset.rsplit("/", 1)[-1])
    matches = [p for p in lines if preset_norm in _normalize_path_token(p)]
    if not matches:
        return ""
    if expected:
        matches = [
            p
            for p in matches
            if journal_study_name(_remote_head(host, p, _JOURNAL_HEADER_LINES))
            == expected
        ]
    if len(matches) != 1:
        return ""
    out_c, _, rc_c = remote_service.ssh(
        host, f"cat {shlex.quote(matches[0])} 2>/dev/null", timeout=30
    )
    return out_c if rc_c == 0 and out_c.strip() else ""


def _remote_head(host: str, path: str, lines: int) -> str:
    out, _, rc = remote_service.ssh(
        host, f"head -n {int(lines)} {shlex.quote(path)} 2>/dev/null", timeout=30
    )
    return out if rc == 0 else ""


def fetch_study_journal_text(
    host: str, workdir: str, job_detail: dict, log_text: str = ""
) -> str:
    """Read Optuna study.journal text if available on the cluster or locally.

    *log_text* is the job's own log; it names the run's ``output_dir``, which
    beats every guess made from the preset name, so pass it when you have it.
    Without it the head of the job's catalogued ``log_path`` is read instead.

    Every journal found is checked against the ``study_name`` the job's
    config declares (when it declares one), so a candidate path that exists
    but holds a different study — a restart's predecessor, typically — is
    skipped rather than shown as this job's search.
    """
    if not log_text.strip():
        log_text = _log_banners(host, workdir, job_detail)
    expected = expected_study_name(job_detail, log_text)
    candidates = _collect_journal_candidates(workdir, job_detail, log_text)

    local_text = _read_local_journal(candidates, workdir, expected)
    if local_text:
        return local_text

    remote_text = _read_remote_journal(host, candidates, workdir, expected)
    if remote_text:
        return remote_text

    preset = str(job_detail.get("experiment_preset") or "").strip()
    return _search_cluster_journal(host, workdir, preset, expected)


def journal_filename(preset: str, job_id: str) -> str:
    """A journal file name that says which search it came from.

    Every search writes a file called ``study.journal``; kept under that name
    locally, the second saved search would overwrite the first.
    """
    stem = "_".join(
        re.sub(r"[^A-Za-z0-9._-]+", "-", part).strip("-")
        for part in (preset, job_id)
        if part and part.strip()
    )
    return f"{stem or 'search'}_study.journal"


def save_study_journal(text: str, dest_dir: Path, filename: str) -> Path:
    """Write a fetched journal into *dest_dir*, creating the folder if needed.

    Returns the path written. Raises ``OSError`` when the outputs folder is
    not mounted or not writable — the caller reports that to the user rather
    than pretending the save happened.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / filename
    path.write_text(text, encoding="utf-8")
    return path


@dataclass
class HPOTrialInfo:
    """One trial of a study, read from its journal or log."""

    trial: int
    state: str  # COMPLETE, PRUNED, FAIL, RUNNING
    train_loss: float | None = None
    objective: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _decode_param(data: dict) -> object:
    """External value of a sampled parameter, not Optuna's internal encoding.

    ``param_value_internal`` is a float for every distribution: a categorical
    is stored as its INDEX into ``choices``. Reading it raw made
    ``lr_scheduler_type`` show as 2 and ``patch_size`` as 0, then routed both
    to ``hpo_charts._numeric_importance`` — a Spearman correlation over an arbitrary
    index — instead of the eta-squared path written for categoricals, and put
    that index on every scatter/contour/PCA axis under the real parameter's
    name.

    The decoding information is in the same journal record, in the
    ``distribution`` field the old code discarded.
    """
    raw = data.get("param_value_internal")
    spec = data.get("distribution")
    if not isinstance(spec, str):
        return raw
    try:
        import optuna

        return optuna.distributions.json_to_distribution(spec).to_external_repr(raw)
    except Exception:  # noqa: BLE001 - an unreadable spec falls back to the raw value
        return raw


def _apply_journal_entry(data: dict, trials: dict[int, HPOTrialInfo]) -> None:
    state_names = {
        0: "RUNNING",
        1: "COMPLETE",
        2: "PRUNED",
        3: "FAIL",
        4: "WAITING",
    }
    tid_val = data.get("trial_id")
    if tid_val is None:
        return
    tid = int(tid_val)
    if tid not in trials:
        trials[tid] = HPOTrialInfo(trial=tid, state="RUNNING")

    op = data.get("op_code")
    if op == 5:
        pname = data.get("param_name")
        pval = _decode_param(data)
        if pname is not None:
            trials[tid].params[pname] = pval
    elif op == 6:
        vals = data.get("values") or []
        # A multi-objective study reports a VECTOR here. Taking vals[0] named a
        # different "best" than the optimizer's own _rank_key, which ranks on
        # the sum; four shipped search configs are multi-objective.
        obj_val = float(sum(vals)) if vals else None
        trials[tid].state = state_names.get(data.get("state"), "COMPLETE")
        # Journal ``values`` are the study objective, NOT a training loss — the
        # objective is a composite score (recovery coefficients, NMAE, …).
        # Copying it into train_loss would relabel it as something it is not.
        trials[tid].objective = obj_val


def _parse_journal_trials(journal_text: str, trials: dict[int, HPOTrialInfo]) -> None:
    for line in journal_text.splitlines():
        line_str = line.strip()
        if line_str.startswith("{"):
            try:
                _apply_journal_entry(json.loads(line_str), trials)
            except Exception:  # noqa: BLE001 - a corrupt journal line is skipped, not fatal
                continue


_TRIAL_MATCH_RE = re.compile(
    r"\[trial\s+(?P<trial>\d+)\]\s+(?P<state>completed|finished|pruned|failed)"
    r"(?:[^\n]*?train_loss=(?P<loss>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?"
    r"(?:[^\n]*?objective=(?P<obj>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?",
    re.IGNORECASE,
)


def _apply_log_trial_match(m: re.Match[str], trials: dict[int, HPOTrialInfo]) -> None:
    tid = int(m.group("trial"))
    st_raw = m.group("state").upper()
    st_name = "COMPLETE" if st_raw in ("COMPLETED", "FINISHED") else st_raw
    loss_val = float(m.group("loss")) if m.group("loss") else None
    obj_val = float(m.group("obj")) if m.group("obj") else None
    if tid not in trials:
        trials[tid] = HPOTrialInfo(trial=tid, state=st_name)
    trials[tid].state = st_name
    if loss_val is not None:
        trials[tid].train_loss = loss_val
    if obj_val is not None:
        trials[tid].objective = obj_val
    elif loss_val is not None and trials[tid].objective is None:
        trials[tid].objective = loss_val


def _parse_log_trials(log_text: str, trials: dict[int, HPOTrialInfo]) -> None:
    for line in log_text.splitlines():
        m = _TRIAL_MATCH_RE.search(line)
        if m:
            _apply_log_trial_match(m, trials)


def _numeric_tendency(
    values: list[float], losses: list[float | None], best_str: str
) -> str:
    if len(values) < 3 or len(set(values)) <= 1:
        return f"🎯 Best: {best_str}"
    try:
        s = pd.Series(values, dtype=float)
        l_s = pd.Series(losses, dtype=float)
        valid = (~s.isna()) & (~l_s.isna())
        corr = s[valid].corr(l_s[valid], method="spearman")
        if not pd.isna(corr):
            if corr < -0.35:
                return "📉 Lower loss at higher values"
            if corr > 0.35:
                return "📈 Lower loss at lower values"
    except Exception:  # noqa: BLE001 - a degenerate correlation falls back to the generic hint
        pass
    return f"🎯 Optimal near {best_str}"


def _numeric_param_summary(
    param_name: str,
    num_vals: list[float],
    losses: list[float | None],
    best_val: object,
) -> dict[str, Any]:
    min_v, max_v = min(num_vals), max(num_vals)
    range_str = f"{min_v:.4g} → {max_v:.4g}" if min_v != max_v else f"{min_v:.4g}"
    best_str = (
        f"{best_val:.4g}" if isinstance(best_val, (int, float)) else str(best_val)
    )
    tendency = _numeric_tendency(num_vals, losses, best_str)
    return {
        "parameter": param_name,
        "explored_range": range_str,
        "best_value": best_str,
        "tendency": tendency,
        "samples": len(num_vals),
    }


def _categorical_param_summary(
    param_name: str,
    values: list[object],
    best_val: object,
) -> dict[str, Any]:
    unique_vals = list(dict.fromkeys(str(v) for v in values))
    range_str = ", ".join(unique_vals[:3]) + ("..." if len(unique_vals) > 3 else "")
    best_str = str(best_val) if best_val is not None else "—"
    return {
        "parameter": param_name,
        "explored_range": range_str,
        "best_value": best_str,
        "tendency": f"🎯 Best: {best_str}",
        "samples": len(values),
    }


def _compute_param_summary(
    param_name: str,
    values: list[object],
    losses: list[float | None],
    best_val: object,
) -> dict[str, Any]:
    if not values:
        return {
            "parameter": param_name,
            "explored_range": "—",
            "best_value": "—",
            "tendency": "—",
            "samples": 0,
        }
    is_num = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
    )
    if is_num:
        num_vals = [float(v) for v in values]  # type: ignore[arg-type]
        return _numeric_param_summary(param_name, num_vals, losses, best_val)
    return _categorical_param_summary(param_name, values, best_val)


def hpo_target_column(df: pd.DataFrame) -> tuple[str, str]:
    """Which trial metric to plot, and what to honestly call it.

    The study **minimises its objective**, so that is what ranks trials and
    what every chart should show. ``train_loss`` only exists when a log line
    happened to report one; it is a different quantity from the objective and
    is never what Optuna optimised, so it is a fallback rather than the
    default. Returns ``(column, label)``.
    """
    for column, label in (("objective", "Objective"), ("train_loss", "Train loss")):
        if column in df.columns and df[column].notna().any():
            return column, label
    return "objective", "Objective"


def extract_hpo_summary(log_text: str, journal_text: str = "") -> dict[str, Any]:
    """Extract HPO study metrics, trial counts, and trial history from journal/logs."""
    trials: dict[int, HPOTrialInfo] = {}

    if journal_text:
        _parse_journal_trials(journal_text, trials)
    if log_text:
        _parse_log_trials(log_text, trials)

    if not trials:
        return {}

    trial_list = sorted(trials.values(), key=lambda t: t.trial)
    total = len(trial_list)
    completed = [t for t in trial_list if t.state in ("COMPLETE", "COMPLETED")]
    pruned = [t for t in trial_list if t.state == "PRUNED"]
    failed = [t for t in trial_list if t.state in ("FAIL", "FAILED")]
    running = [t for t in trial_list if t.state == "RUNNING"]

    valid_objs = [
        t for t in completed if t.objective is not None or t.train_loss is not None
    ]
    best_trial = None
    if valid_objs:
        # Rank on the objective — that is the quantity the study minimises.
        # train_loss is only a fallback for trials seen solely through logs.
        best_trial = min(
            valid_objs,
            key=lambda t: (
                t.objective if t.objective is not None else t.train_loss  # type: ignore[return-value]
            ),
        )

    param_names = sorted({k for t in trial_list for k in t.params})

    rows = []
    for t in trial_list:
        params_str = (
            ", ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in t.params.items()
            )
            if t.params
            else ""
        )
        row_dict: dict[str, Any] = {
            "trial": t.trial,
            "state": t.state,
            "train_loss": t.train_loss,
            "objective": t.objective,
            "parameters": params_str,
        }
        for p in param_names:
            row_dict[p] = t.params.get(p)
        rows.append(row_dict)
    df = pd.DataFrame(rows)

    summaries = []
    for p in param_names:
        p_vals = [t.params[p] for t in trial_list if p in t.params]
        p_losses = [
            t.objective if t.objective is not None else t.train_loss
            for t in trial_list
            if p in t.params
        ]
        b_val = best_trial.params.get(p) if best_trial else None
        summaries.append(_compute_param_summary(p, p_vals, p_losses, b_val))

    param_summary_df = pd.DataFrame(summaries)
    target_col, target_label = hpo_target_column(df)

    return {
        "total": total,
        "completed": len(completed),
        "pruned": len(pruned),
        "failed": len(failed),
        "running": len(running),
        "best_trial": best_trial,
        "trials_df": df,
        "param_names": param_names,
        "param_summary_df": param_summary_df,
        "target_col": target_col,
        "target_label": target_label,
    }
