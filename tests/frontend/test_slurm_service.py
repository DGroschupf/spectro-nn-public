"""slurm_service: sbatch/squeue/sacct/scontrol parsing and catalog job sync."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from spectro_ui.services import (
    remote_service,
    slurm_service,
)
from tests.frontend.conftest import capturing_ssh, fake_ssh


def test_submit_parses_job_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        remote_service, "ssh", fake_ssh(out="Submitted batch job 987654\n")
    )
    job_id, output = slurm_service.submit(
        "cluster-login", "run_job.sh", ["+experiment=exp1"], "/data2/repo"
    )
    assert job_id == "987654"
    assert "987654" in output


def test_submit_failure_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        remote_service, "ssh", fake_ssh(err="sbatch: error: invalid partition", rc=1)
    )
    job_id, output = slurm_service.submit("h", "run_job.sh", [], "/x")
    assert job_id is None
    assert "invalid partition" in output


def test_queue_parses_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    out = (
        "123|SpectroNN_Train|RUNNING|1:02:03|8:00:00|b200-node1\n"
        "124|SpectroNN_Search|PENDING|0:00|7-00:00:00|(Priority)\n"
    )
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=out))
    df = slurm_service.queue("h")
    assert list(df["job_id"]) == ["123", "124"]
    assert list(df["state"]) == ["RUNNING", "PENDING"]


def test_queue_raises_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(err="ssh: timeout", rc=255))
    with pytest.raises(RuntimeError, match="ssh: timeout"):
        slurm_service.queue("h")


def test_history_parses_sacct(monkeypatch: pytest.MonkeyPatch) -> None:
    out = (
        "120|SpectroNN_Train|COMPLETED|01:00:00|2026-07-15T10:00:00|"
        "2026-07-15T11:00:00|0:0\n"
    )
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=out))
    df = slurm_service.history("h")
    assert df.iloc[0]["state"] == "COMPLETED"
    assert df.iloc[0]["exit_code"] == "0:0"


def test_job_states_strips_cancelled_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    out = "120|COMPLETED\n121|CANCELLED by 5001\n"
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=out))
    states = slurm_service.job_states("h", ["120", "121"])
    assert states == {"120": "COMPLETED", "121": "CANCELLED"}


def test_job_states_aggregates_array_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """sbatch returns the parent id, but sacct lists each array task separately."""
    out = "12345_0|RUNNING\n12345_1|COMPLETED\n"
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=out))
    states = slurm_service.job_states("h", ["12345"])
    assert states == {"12345": "RUNNING"}


def test_sync_slurm_job_state_array_running_beats_completed() -> None:
    """One array task still running must not read as COMPLETED overall."""
    q_map = {"12345_0": "RUNNING"}
    sacct_states = {"12345_1": "COMPLETED"}
    state = slurm_service._sync_slurm_job_state("12345", q_map, sacct_states)
    assert state == "RUNNING"


def test_sync_slurm_job_state_array_falls_back_to_sacct() -> None:
    q_map: dict[str, str] = {}
    sacct_states = {"12345_0": "COMPLETED", "12345_1": "COMPLETED"}
    assert (
        slurm_service._sync_slurm_job_state("12345", q_map, sacct_states) == "COMPLETED"
    )


def test_job_states_empty_input_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not ssh for an empty id list")

    monkeypatch.setattr(remote_service, "ssh", boom)
    assert slurm_service.job_states("h", []) == {}


def test_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_service, "ssh", fake_ssh())
    ok, msg = slurm_service.cancel("h", "123")
    assert ok
    assert msg == "cancelled"


def test_cluster_git_rev_dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out="b1c9a64\n M src/foo.py\n"))
    assert slurm_service.cluster_git_rev("h", "/repo") == "b1c9a64 (dirty)"


def test_submit_puts_opts_before_the_script(monkeypatch: pytest.MonkeyPatch) -> None:
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", capturing_ssh(cmds))
    slurm_service.submit(
        "h",
        "run_job.sh",
        ["+experiment=exp1"],
        "/repo",
        ["--gres=gpu:a100:2", "--time=12:00:00"],
    )
    cmd = cmds[0]
    assert "sbatch --gres=gpu:a100:2 --time=12:00:00 run_job.sh" in cmd
    assert cmd.index("--gres") < cmd.index("run_job.sh")


def test_submit_without_opts_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", capturing_ssh(cmds))
    slurm_service.submit("h", "run_job.sh", ["+experiment=exp1"], "/repo")
    assert "sbatch run_job.sh +experiment=exp1" in cmds[0]


def test_script_directives_and_log_path(tmp_path: Path) -> None:
    script = tmp_path / "run_job.sh"
    script.write_text(
        "#!/bin/bash\n"
        "#SBATCH --job-name=SpectroNN_Train\n"
        "#SBATCH --partition=jobs-gpu\n"
        "#SBATCH --gres=gpu:b200:2\n"
        "#SBATCH --mem=192G\n"
        "#SBATCH -o logs/spectro_%j.log\n"
        "echo not a directive\n",
        encoding="utf-8",
    )
    directives = slurm_service.script_directives(script)
    assert directives["--gres"] == "gpu:b200:2"
    assert directives["--mem"] == "192G"
    assert slurm_service.script_log_path(script, "77") == "logs/spectro_77.log"


def test_script_log_path_fills_array_pattern(tmp_path: Path) -> None:
    script = tmp_path / "run_search.sh"
    script.write_text(
        "#SBATCH --array=0-3%4\n#SBATCH -o logs/spectro_search_%A_%a.log\n",
        encoding="utf-8",
    )
    assert slurm_service.script_log_path(script, "99") == "logs/spectro_search_99_0.log"


def test_script_helpers_tolerate_a_missing_script(tmp_path: Path) -> None:
    missing = tmp_path / "nope.sh"
    assert slurm_service.script_directives(missing) == {}
    assert slurm_service.script_log_path(missing, "1") is None


@pytest.mark.parametrize(
    ("gres", "expected"),
    [
        ("gpu:b200:2", ("b200", 2)),
        ("gpu:4", (None, 4)),
        ("gpu:a100", ("a100", 1)),
        ("", (None, 0)),
    ],
)
def test_parse_gres(gres: str, expected: tuple[str | None, int]) -> None:
    assert slurm_service.parse_gres(gres) == expected


def test_resource_opts_skips_unset_fields() -> None:
    assert slurm_service.resource_opts() == []
    assert slurm_service.resource_opts(
        gpu_type="a100", gpu_count=2, partition="", cpus_per_gpu=0, memory="256G"
    ) == [
        "--gres=gpu:a100:2",
        "--mem=256G",
    ]


def test_resource_opts_pairs_tasks_with_gpus() -> None:
    assert slurm_service.resource_opts(gpu_count=4) == ["--gres=gpu:4"]
    assert slurm_service.resource_opts(gpu_type="b200") == ["--gres=gpu:b200:1"]


def test_dry_run_submit_passes_test_only_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", capturing_ssh(cmds))
    ok, _ = slurm_service.dry_run_submit(
        "h", "run_job.sh", ["+experiment=exp1"], "/repo", ["--gres=gpu:a100:2"]
    )
    assert ok
    assert "sbatch --test-only --gres=gpu:a100:2 run_job.sh" in cmds[0]


def test_dry_run_submit_reports_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        remote_service,
        "ssh",
        fake_ssh(err="sbatch: error: Invalid generic resource specification", rc=1),
    )
    ok, out = slurm_service.dry_run_submit("h", "run_job.sh", [], "/repo")
    assert not ok
    assert "Invalid generic resource" in out


def test_resolve_job_kind() -> None:
    assert slurm_service.resolve_job_kind("train", preset="search_l1_v4") == "search"
    assert (
        slurm_service.resolve_job_kind("train", script="run_search.sh", preset="exp1")
        == "search"
    )
    assert (
        slurm_service.resolve_job_kind("train", preset="hyper_l1_v4_t96_best_restormer")
        == "search"
    )
    assert (
        slurm_service.resolve_job_kind("train", log_text="SpectroNN_Search worker 0")
        == "search"
    )
    assert (
        slurm_service.resolve_job_kind("train", preset="exp1_l1_retrain_from_journal")
        == "retrain"
    )
    assert (
        slurm_service.resolve_job_kind("train", preset="finalize_model") == "finalize"
    )
    assert slurm_service.resolve_job_kind("train", preset="eval_exp1") == "eval"
    assert slurm_service.resolve_job_kind("train", preset="train_unet") == "train"


# ---------------------------------------------------------------------------
# Adopting cluster jobs the page never submitted itself
# ---------------------------------------------------------------------------

_SCONTROL_OUT = """JobId=123456 JobName=SpectroNN_Train_b200_1GPU
   UserId=user(1234) GroupId=group(100) MCS_label=N/A
   Priority=4294 Nice=0 Account=my-account QOS=normal
   JobState=RUNNING Reason=None Dependency=(null)
   WorkDir=/data2/repo
   StdErr=/data2/repo/logs/spectro_123456.err
   StdIn=/dev/null
   StdOut=/data2/repo/logs/spectro_123456.log
   Command=/data2/repo/run_job.sh +experiment=exp1 model=swinunetr
   Power=
"""


def test_base_job_id_normalises_array_tasks() -> None:
    assert slurm_service.base_job_id("12345") == "12345"
    assert slurm_service.base_job_id("12345_0") == "12345"
    assert slurm_service.base_job_id("12345_[4-7%2]") == "12345"


def test_job_details_reads_paths_and_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=_SCONTROL_OUT))
    info = slurm_service.job_details("cluster-login", "123456")
    assert info["JobName"] == "SpectroNN_Train_b200_1GPU"
    assert info["JobState"] == "RUNNING"
    assert info["StdOut"].endswith("/logs/spectro_123456.log")
    # The command keeps its arguments, which live past a space.
    assert info["Command"].endswith("run_job.sh +experiment=exp1 model=swinunetr")


def test_job_details_empty_when_scheduler_forgot_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        remote_service, "ssh", fake_ssh(err="Invalid job id specified", rc=1)
    )
    assert slurm_service.job_details("cluster-login", "123456") == {}


def test_remote_log_path_joins_relative_but_keeps_absolute() -> None:
    assert (
        slurm_service.remote_log_path("/data2/repo", "logs/spectro_7.log")
        == "/data2/repo/logs/spectro_7.log"
    )
    assert (
        slurm_service.remote_log_path("/data2/repo", "/elsewhere/spectro_7.log")
        == "/elsewhere/spectro_7.log"
    )
    assert slurm_service.remote_log_path("/data2/repo", "") == ""
    assert slurm_service.remote_log_path("/data2/repo", "None") == ""


def _queue_frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["job_id", "name", "state"])


class _FakeCatalog:
    """Records what the page would write, standing in for catalog_service."""

    def __init__(self) -> None:
        self.registered: list[dict] = []
        self.states: list[tuple[str, str]] = []

    def register_job(self, ws: str, **kwargs: object) -> dict:
        self.registered.append({"ws": ws, **kwargs})
        return {}

    def update_job_state(self, ws: str, ref: str, state: str) -> dict:
        self.states.append((ref, state))
        return {}


def _patch_catalog(monkeypatch: pytest.MonkeyPatch, fake: _FakeCatalog) -> None:
    import spectro_ui.services.catalog_service as cat_mod

    monkeypatch.setattr(cat_mod, "register_job", fake.register_job)
    monkeypatch.setattr(cat_mod, "update_job_state", fake.update_job_state)


def test_adopt_untracked_jobs_records_queue_only_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=_SCONTROL_OUT))

    adopted = slurm_service.adopt_untracked_jobs(
        "cluster-login",
        "mac",
        "cluster",
        pd.DataFrame(),
        _queue_frame([("123456", "SpectroNN_Train_b200_1GPU", "RUNNING")]),
    )

    assert adopted == ["123456"]
    row = fake.registered[0]
    assert row["ws"] == "mac"
    assert row["workstation"] == "cluster"
    assert row["slurm_job_id"] == "123456"
    assert row["sbatch_script"] == "run_job.sh"
    assert row["experiment_preset"] == "exp1"
    assert row["overrides"] == ["+experiment=exp1", "model=swinunetr"]
    # The absolute path scontrol resolved, so the log tail needs no guessing.
    assert row["log_path"].endswith("/logs/spectro_123456.log")
    assert fake.states == [("123456", "RUNNING")]


def test_adopt_untracked_jobs_skips_jobs_already_in_the_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=_SCONTROL_OUT))

    known = pd.DataFrame({"slurm_job_id": ["123456"], "id": ["row-1"]})
    adopted = slurm_service.adopt_untracked_jobs(
        "cluster-login",
        "mac",
        "cluster",
        known,
        _queue_frame([("123456", "SpectroNN_Train_b200_1GPU", "RUNNING")]),
    )

    assert adopted == []
    assert fake.registered == []


def test_adopt_untracked_jobs_adopts_an_array_job_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=_SCONTROL_OUT))

    adopted = slurm_service.adopt_untracked_jobs(
        "cluster-login",
        "mac",
        "cluster",
        pd.DataFrame(),
        _queue_frame(
            [
                ("777_0", "SpectroNN_Search", "RUNNING"),
                ("777_1", "SpectroNN_Search", "RUNNING"),
                ("777_[2-3]", "SpectroNN_Search", "PENDING"),
            ]
        ),
    )

    assert adopted == ["777"]
    assert len(fake.registered) == 1


def test_sync_pending_job_states_reuses_a_preloaded_queue_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The page already holds a squeue snapshot; syncing must not fetch again."""

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("squeue was queried a second time")

    monkeypatch.setattr(slurm_service, "queue", boom)
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)

    jobs = pd.DataFrame(
        {
            "id": ["row-1"],
            "slurm_job_id": ["123456"],
            "last_state": ["SUBMITTED"],
        }
    )
    updated = slurm_service.sync_pending_job_states(
        "cluster-login", "mac", jobs, {"123456": "RUNNING"}
    )
    assert updated == {"row-1": "RUNNING"}


def test_an_unreachable_cluster_does_not_complete_every_live_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dropped VPN must leave catalog rows alone, not finish them.

    squeue raising and sacct exiting non-zero both degrade to an empty map,
    and the sweep read "absent from both" as COMPLETED. The write is
    permanent -- only rows in ``open_states`` are ever revisited -- so one
    network blip marked a three-day training run COMPLETED forever and the
    Jobs page stopped following its log.
    """

    def unreachable(*args: object, **kwargs: object) -> None:
        raise OSError("ssh: connect to host cluster-login: Network is unreachable")

    monkeypatch.setattr(slurm_service, "queue", unreachable)
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(err="ssh: timeout", rc=255))
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)

    jobs = pd.DataFrame(
        {
            "id": ["row-1", "row-2"],
            "slurm_job_id": ["123456", "123457"],
            "last_state": ["RUNNING", "PENDING"],
        }
    )
    # queue_map=None: the caller's own squeue never answered either.
    assert (
        slurm_service.sync_pending_job_states("cluster-login", "mac", jobs, None) == {}
    )


def test_a_reachable_cluster_that_has_forgotten_a_job_still_completes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flip side: absent from a queue and a sacct that both answered."""
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out="", rc=0))
    fake = _FakeCatalog()
    _patch_catalog(monkeypatch, fake)

    jobs = pd.DataFrame(
        {
            "id": ["row-1"],
            "slurm_job_id": ["123456"],
            "last_state": ["RUNNING"],
        }
    )
    updated = slurm_service.sync_pending_job_states("cluster-login", "mac", jobs, {})
    assert updated == {"row-1": "COMPLETED"}


def test_sync_slurm_job_state_reports_unknown_when_nothing_answered() -> None:
    assert slurm_service._sync_slurm_job_state("12345", {}, {}, answered=False) is None
    assert (
        slurm_service._sync_slurm_job_state("12345", {}, {}, answered=True)
        == "COMPLETED"
    )


# ---------------------------------------------------------------------------
# Array jobs write one log per task
# ---------------------------------------------------------------------------


def test_script_log_path_can_target_another_array_task(tmp_path: Path) -> None:
    script = tmp_path / "run_search.sh"
    script.write_text(
        "#!/bin/bash\n"
        "#SBATCH --array=0-1%2\n"
        "#SBATCH -o logs/spectro_search_%A_%a.log\n",
        encoding="utf-8",
    )
    assert slurm_service.script_log_path(script, "99") == "logs/spectro_search_99_0.log"
    assert (
        slurm_service.script_log_path(script, "99", "1")
        == "logs/spectro_search_99_1.log"
    )


def test_array_log_paths_lists_every_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = (
        "/data2/repo/logs/spectro_search_555_0.log\n"
        "/data2/repo/logs/spectro_search_555_10.log\n"
        "/data2/repo/logs/spectro_search_555_1.log\n"
    )
    cmds: list[str] = []

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        cmds.append(cmd)
        return listing, "", 0

    monkeypatch.setattr(remote_service, "ssh", fake)
    found = slurm_service.array_log_paths(
        "cluster-login", "/data2/repo", "logs/spectro_search_555_0.log"
    )
    assert "spectro_search_555_*.log" in cmds[0]
    # Task order, not lexical order: task 10 comes after task 1.
    assert [p.rsplit("_", 1)[-1] for p in found] == ["0.log", "1.log", "10.log"]


def test_array_log_glob_is_expanded_by_the_remote_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The `*` must reach the remote shell unquoted, and be the only thing that does.

    ``shlex.quote()`` over the whole pattern emitted
    ``ls -1 '.../spectro_search_555_*.log'``; the shell reads that star
    literally, ls exits 2, and array_log_paths silently falls back to the
    single log it was handed -- so the Logs page showed one worker of a search
    array instead of all of them. The sibling test above cannot catch it: it
    asserts on the command STRING, and the substring is present either way.
    This one actually runs the command.
    """
    logs = tmp_path / "a b" / "logs"  # a space, to pin the quoting that remains
    logs.mkdir(parents=True)
    for task in (0, 1, 10):
        (logs / f"spectro_search_555_{task}.log").write_text("x", encoding="utf-8")
    (logs / "spectro_search_999_0.log").write_text("other study", encoding="utf-8")

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        done = subprocess.run(
            ["sh", "-c", cmd], capture_output=True, text=True, check=False
        )
        return done.stdout, done.stderr, done.returncode

    monkeypatch.setattr(remote_service, "ssh", fake)
    found = slurm_service.array_log_paths(
        "cluster-login", str(tmp_path), "a b/logs/spectro_search_555_0.log"
    )

    assert [Path(p).name for p in found] == [
        "spectro_search_555_0.log",
        "spectro_search_555_1.log",
        "spectro_search_555_10.log",
    ]


def test_array_log_paths_leaves_a_plain_job_log_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("a non-array log must not be globbed")

    monkeypatch.setattr(remote_service, "ssh", boom)
    assert slurm_service.array_log_paths(
        "cluster-login", "/data2/repo", "logs/spectro_123456.log"
    ) == ["/data2/repo/logs/spectro_123456.log"]


def test_array_log_paths_falls_back_when_the_host_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(err="ssh: timeout", rc=255))
    assert slurm_service.array_log_paths(
        "cluster-login", "/data2/repo", "logs/spectro_search_555_0.log"
    ) == ["/data2/repo/logs/spectro_search_555_0.log"]


def test_head_log_reads_the_start_of_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The output-dir banner sits at the top, past any tail of a long search."""
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", capturing_ssh(cmds))
    slurm_service.head_log(
        "cluster-login", "/data2/repo/logs/spectro_search_555_0.log", 40
    )
    assert cmds[0].startswith("head -n 40 ")
    assert "spectro_search_555_0.log" in cmds[0]


# ---------------------------------------------------------------------------
# Telling a study apart from its restart (same preset, same name prefix)
# ---------------------------------------------------------------------------
