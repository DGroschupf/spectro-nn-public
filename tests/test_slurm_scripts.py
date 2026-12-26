"""Invariants over the ``run_*.sh`` SLURM submit scripts.

The frontend Jobs page discovers these by glob and reads their ``#SBATCH``
directives to build the hardware picker, so the header is data, not decoration:
a job-name that disagrees with ``--gres`` mislabels every job in the catalog.
Six such disagreements existed while the bodies were copy-pasted; the train /
finalize / retrain families are therefore rendered from ``slurm/job_matrix.yaml``
by ``scripts/gen_slurm_scripts.py`` and checked here for staleness.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = sorted((_REPO / "slurm").glob("run_*.sh"))
_GRES_RE = re.compile(r"gpu:(?P<type>[a-z0-9]+):(?P<count>\d+)")
_GENERATOR = _REPO / "scripts" / "gen_slurm_scripts.py"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_slurm_scripts", _GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _directives(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("#SBATCH "):
            continue
        body = line.removeprefix("#SBATCH ").split("#")[0].strip()
        key, _, value = body.partition("=")
        out[key.strip()] = value.strip()
    return out


def test_scripts_are_discovered() -> None:
    assert len(_SCRIPTS) > 20, "run_*.sh glob found nothing — wrong repo root?"


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda p: p.name)
class TestEachScript:
    def test_is_syntactically_valid_bash(self, script: Path) -> None:
        result = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr

    def test_sources_the_shared_library_instead_of_inlining_the_container_call(
        self, script: Path
    ) -> None:
        """Gated on ``#SBATCH``, not on ``singularity``.

        The guard used to be ``if "singularity" not in text: skip``, which is
        the condition backwards: the whole point of the rule is that no submit
        script mentions singularity, so it skipped all 33 of them and the two
        assertions below never ran once. The only branch that could execute
        them was a script that already inlines the container call -- i.e. the
        test could report pass or skip, never the failure it exists to catch.

        A script carrying ``#SBATCH`` directives is one sbatch runs with a
        payload, so it must go through slurm/lib.sh; run_pipeline.sh has none
        (it only submits other scripts from the login node) and is the one
        legitimate skip.
        """
        text = script.read_text()
        if "#SBATCH " not in text:
            pytest.skip("dispatch-only script: no #SBATCH payload")
        assert "slurm/lib.sh" in text, (
            f"{script.name}: sbatch payload must source slurm/lib.sh"
        )
        assert "singularity exec" not in text, (
            "container invocation belongs in slurm/lib.sh"
        )

    def test_job_name_agrees_with_the_requested_gpus(self, script: Path) -> None:
        directives = _directives(script)
        gres = directives.get("--gres", "")
        name = directives.get("--job-name", "")
        match = _GRES_RE.search(gres)
        if not match or not name:
            pytest.skip("no GPU request or no job name")

        name_gpu = re.search(r"_(a100|b200)_", f"_{name.lower()}_")
        if name_gpu:
            assert name_gpu.group(1) == match.group("type"), (
                f"{script.name}: job-name says {name_gpu.group(1)}, "
                f"--gres requests {match.group('type')}"
            )

        name_count = re.search(r"(\d+)gpu", name.lower())
        if name_count:
            # A search runs as an array: N tasks x --gres GPUs each, so the
            # total the name advertises is the product, not --gres alone.
            array = directives.get("--array", "")
            width = 1
            span = re.match(r"(\d+)-(\d+)", array)
            if span:
                width = int(span.group(2)) - int(span.group(1)) + 1
            total = width * int(match.group("count"))
            assert int(name_count.group(1)) == total, (
                f"{script.name}: job-name says {name_count.group(1)} GPU(s), "
                f"but --array={array or 'none'} x --gres={gres} gives {total}"
            )


def test_library_is_sourced_never_executed() -> None:
    lib = _REPO / "slurm" / "lib.sh"
    assert lib.is_file()
    assert not lib.read_text().startswith("#!"), (
        "lib.sh is sourced; a shebang invites running it directly"
    )
    result = subprocess.run(
        ["bash", "-n", str(lib)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_no_script_still_carries_a_duplicated_env_block() -> None:
    offenders = [
        p.name for p in _SCRIPTS if "export PYTORCH_CUDA_ALLOC_CONF" in p.read_text()
    ]
    assert not offenders, f"job environment belongs in slurm/lib.sh: {offenders}"


def test_no_script_resolves_the_library_through_bash_source() -> None:
    """sbatch runs a copy of the submit script, so BASH_SOURCE is not the repo.

    The staged copy lives at ``/var/spool/slurmd/job<id>/slurm_script``; a
    ``source "$(dirname "${BASH_SOURCE[0]}")/slurm/lib.sh"`` therefore looks for
    the library next to that copy and misses. Job 4210438 died on it -- every
    helper was undefined and the job exited 127 after the banner had already
    claimed it had started.
    """
    offenders = []
    for script in _SCRIPTS:
        for line in script.read_text().splitlines():
            code = line.split("#", 1)[0]
            if "lib.sh" in code and "BASH_SOURCE" in code:
                offenders.append(script.name)
                break
    assert not offenders, (
        f"resolve slurm/lib.sh through SPECTRO_REPO_DIR, not BASH_SOURCE: {offenders}"
    )


class TestGeneratedScripts:
    """The rendered train / finalize / retrain scripts match the matrix."""

    def test_rendered_scripts_are_up_to_date(self) -> None:
        result = subprocess.run(
            [sys.executable, str(_GENERATOR), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            "regenerate with `python scripts/gen_slurm_scripts.py`:\n"
            + result.stdout
            + result.stderr
        )

    def test_every_matrix_row_is_a_committed_script(self) -> None:
        gen = _load_generator()
        names = {row["name"] for row in gen.load_matrix()}
        present = {p.name for p in _SCRIPTS}
        assert names <= present, sorted(names - present)

    def test_generated_scripts_carry_the_marker(self) -> None:
        gen = _load_generator()
        for row in gen.load_matrix():
            text = (_REPO / "slurm" / row["name"]).read_text()
            assert "GENERATED FILE -- do not edit by hand" in text, row["name"]

    def test_job_name_encodes_kind_partition_gpus_and_parallelism(self) -> None:
        gen = _load_generator()
        base = {
            "name": "run_job_x.sh",
            "kind": "train",
            "gpu": "a100",
            "gpus": 2,
            "partition": "jobs-gpu",
            "mem": "192G",
            "time": "08:00:00",
            "distributed": "auto",
        }
        assert gen.job_name(base) == "SpectroNN_Train_a100_2GPU"
        assert (
            gen.job_name({**base, "partition": "jobs-gpu-long"})
            == "SpectroNN_TrainLong_a100_2GPU"
        )
        assert (
            gen.job_name({**base, "distributed": "fsdp"})
            == "SpectroNN_Train_a100_2GPU_FSDP"
        )
        assert (
            gen.job_name({**base, "kind": "finalize", "partition": "jobs-gpu-long"})
            == "SpectroNN_Finalize_a100_2GPU"
        )

    def test_render_puts_the_hardware_into_the_sbatch_header(self) -> None:
        gen = _load_generator()
        row = {
            "name": "run_retrain_b200_2gpu.sh",
            "kind": "retrain",
            "gpu": "b200",
            "gpus": 2,
            "partition": "jobs-gpu-long",
            "mem": "192G",
            "time": "7-00:00:00",
            "distributed": "fsdp",
        }
        text = gen.render(row)
        assert "#SBATCH --gres=gpu:b200:2" in text
        assert "#SBATCH --mem=192G" in text
        assert "#SBATCH --time=7-00:00:00" in text
        assert "#SBATCH --partition=jobs-gpu-long" in text
        assert "runtime.distributed=fsdp" in text
        assert "runtime.fsdp.sharding_strategy=full_shard" in text
        assert "{{" not in text, "unfilled placeholder"

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("kind", "search", "kind must be one of"),
            ("gpu", "h100", "gpu must be one of"),
            ("gpus", 0, "gpus must be >= 1"),
            ("mem", "lots", "must look like 128G"),
            ("time", "8h", "must be [D-]HH:MM:SS"),
            ("distributed", "ddp", "distributed must be one of"),
            ("name", "job.sh", "must look like run_<x>.sh"),
        ],
    )
    def test_malformed_matrix_rows_are_rejected(
        self, tmp_path: Path, field: str, value: object, message: str
    ) -> None:
        import yaml

        gen = _load_generator()
        row = {
            "name": "run_job_x.sh",
            "kind": "train",
            "gpu": "a100",
            "gpus": 1,
            "partition": "jobs-gpu",
            "mem": "128G",
            "time": "08:00:00",
            "distributed": "auto",
            field: value,
        }
        matrix = tmp_path / "job_matrix.yaml"
        matrix.write_text(yaml.safe_dump({"scripts": [row]}))
        with pytest.raises(gen.MatrixError, match=re.escape(message)):
            gen.load_matrix(matrix)

    def test_duplicate_script_names_are_rejected(self, tmp_path: Path) -> None:
        import yaml

        gen = _load_generator()
        row = {
            "name": "run_job_x.sh",
            "kind": "train",
            "gpu": "a100",
            "gpus": 1,
            "partition": "jobs-gpu",
            "mem": "128G",
            "time": "08:00:00",
            "distributed": "auto",
        }
        matrix = tmp_path / "job_matrix.yaml"
        matrix.write_text(yaml.safe_dump({"scripts": [row, dict(row)]}))
        with pytest.raises(gen.MatrixError, match="duplicate"):
            gen.load_matrix(matrix)


def _code_lines(path: Path) -> list[str]:
    """Script lines with comments dropped — a rule must not trip on prose.

    The comments below each fix quote the wrong form verbatim, which is the
    point of them; matching that text would make these checks unfixable.
    """
    return [
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]


class TestSignalAndLauncherWiring:
    """Two script-level defects nothing else could see."""

    def test_no_script_hands_srun_the_shell_function(self) -> None:
        """``spectro_exec`` is a bash function; srun exec's a program.

        run_job_ddp.sh:78 read ``srun --kill-on-bad-exit=1 spectro_exec "..."``,
        which fails every task with "spectro_exec: command not found", exit
        127 -- the exact failure slurm/lib.sh:31 warns about -- so that script
        never started a DDP rank. spectro_exec has a ``--srun`` flag for
        precisely this, and every other multi-rank script already uses it.
        """
        templates = sorted((_REPO / "slurm" / "templates").glob("*.tmpl"))
        offenders = [
            path.name
            for path in _SCRIPTS + templates
            if any(
                re.search(r"\bsrun\b.*\bspectro_exec\b", line)
                for line in _code_lines(path)
            )
        ]

        assert not offenders, (
            f"{offenders}: use `spectro_exec --srun`, not `srun ... spectro_exec`"
        )

    def test_a_script_asking_for_a_wall_time_signal_traps_it(self) -> None:
        """``--signal=B:USR1@N`` targets the BATCH SHELL -- the B: prefix.

        Bash's default disposition for SIGUSR1 is to terminate, so a script
        that requests the pre-kill warning without trapping it dies at T-N,
        taking the training with it and never letting the trainer save
        latest.pt. run_resume_b200_1gpu.sh promised exactly that behaviour in
        its header and had no trap; on a resume script the cost is the whole
        epoch, since the next resume restarts from an older checkpoint.
        """
        untrapped = [
            path.name
            for path in _SCRIPTS
            if any("signal=B:USR1" in line for line in path.read_text().splitlines())
            and not any(
                re.match(r"\s*trap\b.*\bUSR1\b", line) for line in _code_lines(path)
            )
        ]

        assert not untrapped, (
            f"{untrapped}: --signal=B:USR1 without a `trap ... USR1` kills the "
            "batch shell instead of warning the trainer"
        )


class TestEveryReferencedPresetExists:
    """A preset named in a shipped script or the README must be composable.

    The generated training scripts defaulted to ``+experiment=exp1`` and
    ``configs/hydra/experiment/exp1.yaml`` has never existed, so a bare
    ``sbatch run_job.sh`` queued, waited for GPUs and died with "Could not find
    'experiment/exp1'". README.md:18 still makes it the first Quick Start
    command. Nothing checked the two against each other.
    """

    _PRESET = re.compile(r"\+experiment=([A-Za-z0-9_/]+)")

    @staticmethod
    def _available() -> set[str]:
        root = Path(__file__).resolve().parents[1] / "configs" / "hydra" / "experiment"
        # Group-relative names: archived/ presets are referenced as archived/<name>.
        return {
            p.relative_to(root).with_suffix("").as_posix() for p in root.rglob("*.yaml")
        }

    def _referenced(self, paths: list[Path]) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for path in paths:
            for name in self._PRESET.findall(path.read_text(encoding="utf-8")):
                found.setdefault(name, []).append(path.name)
        return found

    def test_generated_scripts_and_templates(self) -> None:
        root = Path(__file__).resolve().parents[1]
        paths = sorted((root / "slurm").glob("run_*.sh")) + sorted(
            (root / "slurm" / "templates").glob("*.tmpl")
        )
        available = self._available()

        missing = {
            name: where
            for name, where in self._referenced(paths).items()
            if name not in available
        }

        assert not missing, f"scripts name presets that do not exist: {missing}"

    def test_the_readme_quick_start(self) -> None:
        root = Path(__file__).resolve().parents[1]
        available = self._available()

        missing = {
            name: where
            for name, where in self._referenced([root / "README.md"]).items()
            if name not in available
        }

        assert not missing, f"README names presets that do not exist: {missing}"
