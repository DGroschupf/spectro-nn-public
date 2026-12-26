"""study_journal_service: locating, fetching and parsing study journals."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from spectro_ui.services import (
    remote_service,
    study_journal_service,
)
from tests.frontend.conftest import capturing_ssh, fake_ssh


def test_extract_hpo_summary_from_logs() -> None:
    log = (
        "[trial 0] completed  train_loss=0.081234  val_vaa=0.912345  "
        "objective=0.912345\n"
        "[trial 1] pruned at epoch 12  objective=0.456789\n"
        "[trial 2] completed  train_loss=0.071234  val_vaa=0.932345  "
        "objective=0.932345\n"
        "[trial 3] failed with exception: CUDA out of memory\n"
    )
    summary = study_journal_service.extract_hpo_summary(log)
    assert summary["total"] == 4
    assert summary["completed"] == 2
    assert summary["pruned"] == 1
    assert summary["failed"] == 1
    assert summary["best_trial"] is not None
    # The study minimises its objective, so the best trial is the one with the
    # lowest objective (trial 0 at 0.912) — NOT the lowest train_loss (trial 2).
    # train_loss is a different quantity and is not what Optuna optimised.
    assert summary["best_trial"].trial == 0
    assert summary["best_trial"].objective == pytest.approx(0.912345)


def test_extract_hpo_summary_reports_objective_as_target() -> None:
    """Journal values are the objective and must not be relabelled a loss."""
    journal = (
        '{"op_code":4,"trial_id":0}\n'
        '{"op_code":5,"trial_id":0,"param_name":"lr","param_value_internal":0.001}\n'
        '{"op_code":6,"trial_id":0,"state":1,"values":[0.051234]}\n'
    )
    summary = study_journal_service.extract_hpo_summary("", journal_text=journal)
    assert summary["target_col"] == "objective"
    assert summary["target_label"] == "Objective"
    # The objective must not be copied into train_loss.
    assert summary["best_trial"].train_loss is None
    assert summary["trials_df"]["train_loss"].isna().all()


def test_hpo_target_column_prefers_objective() -> None:

    both = pd.DataFrame({"objective": [0.5, 0.4], "train_loss": [0.9, 0.8]})
    assert study_journal_service.hpo_target_column(both) == ("objective", "Objective")

    # Log-only trials have no objective recorded; fall back honestly.
    loss_only = pd.DataFrame({"objective": [None, None], "train_loss": [0.9, 0.8]})
    assert study_journal_service.hpo_target_column(loss_only) == (
        "train_loss",
        "Train loss",
    )


def test_extract_hpo_summary_from_journal() -> None:
    journal = (
        '{"op_code":4,"trial_id":0}\n'
        '{"op_code":5,"trial_id":0,"param_name":"lr","param_value_internal":0.001}\n'
        '{"op_code":6,"trial_id":0,"state":1,"values":[0.051234]}\n'
        '{"op_code":4,"trial_id":1}\n'
        '{"op_code":5,"trial_id":1,"param_name":"lr","param_value_internal":0.0005}\n'
        '{"op_code":6,"trial_id":1,"state":2,"values":[0.120000]}\n'
    )
    summary = study_journal_service.extract_hpo_summary("", journal_text=journal)
    assert summary["total"] == 2
    assert summary["completed"] == 1
    assert summary["pruned"] == 1
    assert summary["best_trial"] is not None
    assert summary["best_trial"].trial == 0
    assert summary["best_trial"].objective == pytest.approx(0.051234)


def test_search_cluster_journal_matches_despite_separator_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preset ``search_l1_v5`` vs real dir ``exp1-search-l1-v5`` (dash + prefix)."""
    found_paths = (
        "/data/repo/outputs/exp1-search-l1-v5/optuna/study.journal\n"
        "/data/repo/outputs/exp1-search-mamba-v4/optuna/study.journal\n"
    )

    calls: list[str] = []

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        calls.append(cmd)
        if cmd.startswith("find"):
            return found_paths, "", 0
        return "journal-content-for-l1-v5", "", 0

    monkeypatch.setattr(remote_service, "ssh", fake)
    text = study_journal_service._search_cluster_journal(
        "h", "/data/repo", "search_l1_v5"
    )
    assert text == "journal-content-for-l1-v5"
    assert "exp1-search-l1-v5" in calls[-1]


def test_search_cluster_journal_never_guesses_wrong_study(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No path references the preset -> must return empty, not the first hit."""
    found_paths = "/data/repo/outputs/some-unrelated-study/optuna/study.journal\n"
    monkeypatch.setattr(remote_service, "ssh", fake_ssh(out=found_paths))
    text = study_journal_service._search_cluster_journal(
        "h", "/data/repo", "search_l1_v5"
    )
    assert text == ""


def test_journal_filename_identifies_the_search() -> None:
    """Two searches saved side by side must not overwrite each other."""
    assert (
        study_journal_service.journal_filename("exp1_search_l1", "123456")
        == "exp1_search_l1_123456_study.journal"
    )
    # Path separators and spaces would escape the outputs folder.
    assert "/" not in study_journal_service.journal_filename("a/b c", "9")
    assert study_journal_service.journal_filename("", "") == "search_study.journal"


def test_save_study_journal_creates_the_outputs_folder(tmp_path: Path) -> None:
    dest = tmp_path / "outputs" / "hpo_journals"
    written = study_journal_service.save_study_journal(
        "{}\n{}\n", dest, "s_study.journal"
    )
    assert written == dest / "s_study.journal"
    assert written.read_text(encoding="utf-8") == "{}\n{}\n"


def test_save_study_journal_reports_an_unwritable_target(tmp_path: Path) -> None:
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("", encoding="utf-8")
    with pytest.raises(OSError):
        study_journal_service.save_study_journal(
            "x", blocked / "sub", "s_study.journal"
        )


# ---------------------------------------------------------------------------
# Finding the study journal of a search
# ---------------------------------------------------------------------------

_RUN_BANNER = (
    "2026-09-04 09:12:01 INFO Saving run log to "
    "/data2/repo/outputs/hydra-run/exp1-search-l1-v6/run.log\n"
)


def test_journal_candidates_prefer_the_output_dir_the_log_states() -> None:
    candidates = study_journal_service._collect_journal_candidates(
        "/data2/repo", {"experiment_preset": "search_l1_v6"}, _RUN_BANNER
    )
    # The preset name ("search_l1_v6") does not match the output folder
    # ("exp1-search-l1-v6"); only the log knows where the study really is.
    assert candidates[0] == (
        "/data2/repo/outputs/hydra-run/exp1-search-l1-v6/optuna/study.journal"
    )


def test_journal_candidates_read_a_journal_url_from_the_config() -> None:
    detail = {
        "resolved_config": (
            "storage: journal:///data2/repo/outputs/exp1-search/optuna/study.journal\n"
        )
    }
    candidates = study_journal_service._collect_journal_candidates(
        "/data2/repo", detail
    )
    assert "/data2/repo/outputs/exp1-search/optuna/study.journal" in candidates


def test_fetch_study_journal_uses_the_path_from_the_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The log names the output dir, so no `find` sweep should be needed."""
    wanted = "/data2/repo/outputs/hydra-run/exp1-search-l1-v6/optuna/study.journal"
    cmds: list[str] = []

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        cmds.append(cmd)
        if wanted in cmd:
            return '{"op_code":0}\n', "", 0
        return "", "", 1

    monkeypatch.setattr(remote_service, "ssh", fake)
    text = study_journal_service.fetch_study_journal_text(
        "cluster-login",
        "/data2/repo",
        {"experiment_preset": "search_l1_v6"},
        _RUN_BANNER,
    )
    assert text.strip() == '{"op_code":0}'
    assert not any(c.startswith("find") for c in cmds)


def test_cluster_journal_find_is_depth_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unbounded find over a populated NFS outputs tree outlives its timeout."""
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", capturing_ssh(cmds))
    study_journal_service._search_cluster_journal(
        "cluster-login", "/data2/repo", "search_l1_v6"
    )
    assert "-maxdepth 4" in cmds[0]


def _create_record(study: str) -> str:
    return f'{{"op_code":0,"worker_id":"w","study_name":"{study}","directions":[1]}}\n'


_V7_PATH = "/data2/repo/outputs/hydra-run/exp1-search-arch-v7/optuna/study.journal"
_V7B_PATH = "/data2/repo/outputs/hydra-run/exp1-search-arch-v7b/optuna/study.journal"
_V7_JOURNAL = _create_record("spectro-exp1-arch-search-v7")
_V7B_JOURNAL = _create_record("spectro-exp1-arch-search-v7b")
_V7B_CONFIG = "optimization:\n  study_name: spectro-exp1-arch-search-v7b\n"


def _v7_cluster(cmds: list[str]) -> Callable[..., tuple[str, str, int]]:
    """A cluster holding both v7 and its restart v7b, journals included."""
    journals = {_V7_PATH: _V7_JOURNAL, _V7B_PATH: _V7B_JOURNAL}

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        cmds.append(cmd)
        if cmd.startswith("find"):
            return f"{_V7_PATH}\n{_V7B_PATH}\n", "", 0
        for path, text in journals.items():
            if path in cmd and (cmd.startswith("cat") or cmd.startswith("head")):
                return text, "", 0
        return "", "", 1

    return fake


def test_expected_study_name_reads_the_resolved_config() -> None:
    detail = {"resolved_config": _V7B_CONFIG}
    assert (
        study_journal_service.expected_study_name(detail)
        == "spectro-exp1-arch-search-v7b"
    )
    assert study_journal_service.expected_study_name({}) == ""


def test_journal_study_name_reads_the_create_record() -> None:
    assert (
        study_journal_service.journal_study_name(_V7B_JOURNAL)
        == "spectro-exp1-arch-search-v7b"
    )
    assert study_journal_service.journal_study_name("not json\n") == ""


def test_search_cluster_journal_refuses_an_ambiguous_name_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`search_arch_v7` names v7 and v7b alike; without a study name, no guess."""
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", _v7_cluster(cmds))
    text = study_journal_service._search_cluster_journal(
        "h", "/data2/repo", "search_arch_v7"
    )
    assert text == ""
    assert not any(c.startswith("cat") for c in cmds)


def test_search_cluster_journal_picks_the_study_the_config_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", _v7_cluster(cmds))
    text = study_journal_service._search_cluster_journal(
        "h", "/data2/repo", "search_arch_v7", expected="spectro-exp1-arch-search-v7b"
    )
    assert text == _V7B_JOURNAL


def test_fetch_study_journal_skips_a_candidate_holding_another_study(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An output_dir pointing at v7 must not pass as the v7b job's journal."""
    cmds: list[str] = []
    monkeypatch.setattr(remote_service, "ssh", _v7_cluster(cmds))
    detail = {
        "experiment_preset": "search_arch_v7",
        "output_dir": "/data2/repo/outputs/hydra-run/exp1-search-arch-v7",
        "resolved_config": _V7B_CONFIG,
    }
    text = study_journal_service.fetch_study_journal_text("h", "/data2/repo", detail)
    assert text == _V7B_JOURNAL


def test_fetch_study_journal_reads_the_log_banner_from_the_catalogued_log_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller without log text (the Search page) still gets the banner route."""
    cmds: list[str] = []
    cluster = _v7_cluster(cmds)
    banner = (
        "INFO Saving run log to "
        "/data2/repo/outputs/hydra-run/exp1-search-arch-v7b/run.log\n"
    )

    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        if cmd.startswith("head") and "spectro_search_555_0.log" in cmd:
            cmds.append(cmd)
            return banner, "", 0
        return cluster(host, cmd, timeout)

    monkeypatch.setattr(remote_service, "ssh", fake)
    detail = {
        "experiment_preset": "search_arch_v7",
        "log_path": "logs/spectro_search_555_0.log",
    }
    text = study_journal_service.fetch_study_journal_text("h", "/data2/repo", detail)
    assert text == _V7B_JOURNAL
    assert not any(c.startswith("find") for c in cmds)


def test_log_banners_reads_a_local_log_head(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_text("line1\nSaving run log to /out/exp/run.log\n" + "x\n" * 500)
    text = study_journal_service._log_banners(
        "", str(tmp_path), {"log_path": "run.log"}, lines=5
    )
    assert "Saving run log to /out/exp/run.log" in text
    assert text.count("\n") == 5
