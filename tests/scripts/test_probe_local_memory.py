"""Model mode must find the VRAM ceiling without enumerating the grid.

The probe is a script, not a package, so it is loaded by path. The GPU is
replaced by a synthetic device whose memory follows the same closed form with a
hard ceiling — which lets the test assert the thing that actually matters: the
bisection brackets the true ceiling, and it does so in far fewer probes than the
blind sweep it replaces.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_local_memory.py"


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_probe_local_memory", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe_script = _load_script()

_TRUE_CEILING_GB = 171.0
_PARAM = {2: 7.3891e-06, 3: 3.0547e-05, 4: 1.2318e-04, 5: 4.9271e-04, 6: 1.9708e-03}
_ACT = {2: 3.2655e-08, 3: 3.3542e-08, 4: 3.3764e-08, 5: 3.3820e-08, 6: 3.3834e-08}
_BASE = 7.4514e-09


def _synthetic_peak(blocks: int, patch: int, filters: int, batch: int) -> float:
    params = _PARAM[blocks] * filters**2
    return params + batch * patch**3 * (_ACT[blocks] * filters + _BASE)


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int, int]]:
    """Replace the subprocess probe with an exact, capped memory simulator."""
    calls: list[tuple[int, int, int, int]] = []

    def _fake(combo, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        calls.append(combo)
        peak = _synthetic_peak(*combo)
        if peak > _TRUE_CEILING_GB:
            return False, None, "OOM"
        return True, peak, None

    monkeypatch.setattr(probe_script, "_probe_in_subprocess", _fake)
    return calls


def _args(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "model_tolerance": 0.02,
        "bisect_steps": 8,
        "bisect_tolerance": 2.0,
        "fine_filter_step": 8,
        "filter_step": 32,
        "report_at": [192, 4],
        "safety": 0.9,
    }
    return argparse.Namespace(**{**defaults, **overrides})


def _sweep() -> probe_script._Sweep:
    return probe_script._Sweep(
        recorder=probe_script._Recorder(None),
        use_batchnorm=False,
        amp=True,
        amp_dtype_choice="bfloat16",
    )


_GRID = probe_script._Grid(
    blocks=[2, 3, 4, 5],
    patch=[192, 224, 256],
    filters=[64, 96, 128, 160, 192, 224, 256],
    batch=[1, 2, 4, 8],
)


class TestModelMode:
    def test_brackets_the_ceiling_and_fits_the_model(
        self, fake_gpu: list[tuple[int, int, int, int]]
    ) -> None:
        sweep = _sweep()
        fit = probe_script._run_model_mode(sweep, _GRID, _args())
        assert fit is not None
        assert fit.max_abs_error_gb < 1e-6
        largest_fit = max(peak for *_, peak in sweep.fits)
        smallest_fail = min(probe_script._peak(fit, combo) for combo in sweep.failures)
        assert largest_fit <= _TRUE_CEILING_GB < smallest_fail
        # The blind grid left this band 13 GB wide after 84 probes.
        assert smallest_fail - largest_fit < 0.05 * _TRUE_CEILING_GB

    def test_costs_a_fraction_of_the_blind_grid(
        self, fake_gpu: list[tuple[int, int, int, int]]
    ) -> None:
        """The grid it replaces spent 84 spawns and left a 13 GB bracket."""
        probe_script._run_model_mode(_sweep(), _GRID, _args())
        assert len(fake_gpu) < 40

    def test_excludes_only_the_depth_that_fails_verification(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One depth off the closed form must not condemn the whole report."""

        def _fake(combo, **_kwargs):  # noqa: ANN001, ANN003, ANN202
            peak = _synthetic_peak(*combo)
            if combo[0] == 6:
                peak = peak * 1.35 + 6.0
            if peak > _TRUE_CEILING_GB:
                return False, None, "OOM"
            return True, peak, None

        monkeypatch.setattr(probe_script, "_probe_in_subprocess", _fake)
        grid = probe_script._Grid(
            blocks=[4, 5, 6], patch=[192, 256], filters=[64, 96, 128], batch=[1, 2, 4]
        )
        sweep = _sweep()
        fit = probe_script._run_model_mode(sweep, grid, _args())
        assert fit is not None
        assert 6 in fit.suspect_levels(0.02)
        assert 4 not in fit.suspect_levels(0.02)
        assert 5 not in fit.suspect_levels(0.02)
        trusted = probe_script._trusted_grid(fit, grid, {}, 0.02)
        assert trusted.blocks == [4, 5]

    def test_a_csv_re_read_excludes_the_depths_the_live_run_excluded(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--from-csv must not recommend a wider space than the run it re-reads.

        The report path is the product this script sells, so the two ways of
        reaching it have to agree. Re-reading a CSV has no verify phase, so the
        per-depth residual is the only evidence there is that a depth is off the
        closed form — and it is enough: job 4211490's blocks=6 misses by 9.9%,
        and before the fix a re-read of its own CSV handed blocks=6 a frontier
        row and pulled the joint rectangle down to 96 filters, contradicting the
        128 the live run reported.
        """
        rows = ["blocks,patch,filters,batch,fits,peak_gb,note,pred_gb,phase"]
        for blocks in (4, 5, 6):
            for filters, patch, batch in (
                (64, 192, 1),
                (96, 192, 1),
                (128, 192, 1),
                (64, 192, 2),
                (64, 256, 1),
            ):
                peak = _synthetic_peak(blocks, patch, filters, batch)
                if blocks == 6:
                    peak = peak * 1.35 + 6.0
                rows.append(
                    f"{blocks},{patch},{filters},{batch},True,{peak},,,calibrate"
                )
        csv_path = tmp_path / "probe.csv"
        csv_path.write_text("\n".join(rows) + "\n")

        grid = probe_script._Grid(
            blocks=[4, 5, 6], patch=[192], filters=[64, 96, 128], batch=[4]
        )
        assert probe_script._report_from_csv(_args(from_csv=csv_path), grid) == 0

        report = capsys.readouterr().out
        assert "EXCLUDING depths [6]" in report
        assert "blocks=6: max filters" not in report
        assert "blocks=5: max filters" in report

    def test_calibration_stays_cheap(
        self, fake_gpu: list[tuple[int, int, int, int]]
    ) -> None:
        """Calibration must not itself OOM — it runs before anything is known."""
        for combo in probe_script._calibration_combos(_GRID):
            assert _synthetic_peak(*combo) < _TRUE_CEILING_GB


class TestFrontierReport:
    def test_filters_bound_holds_at_every_depth_in_range(self) -> None:
        """Optuna samples the product, so the rectangle must be jointly safe."""
        fit = probe_script.fit_memory_model(
            [
                (
                    blocks,
                    patch,
                    filters,
                    batch,
                    _synthetic_peak(blocks, patch, filters, batch),
                )
                for blocks in (2, 3, 4)
                for patch in (192, 256)
                for filters in (64, 128)
                for batch in (1, 2)
            ]
        )
        budget = 150.0
        per_depth = [
            probe_script._max_on_axis(
                fit, budget, (blocks, 192, 32, 4), "filters", list(range(32, 289, 32))
            )
            for blocks in (2, 3, 4)
        ]
        joint = min(v for v in per_depth if v is not None)
        for blocks in (2, 3, 4):
            assert _synthetic_peak(blocks, 192, joint, 4) <= budget

    def test_structurally_invalid_combos_never_enter_the_frontier(self) -> None:
        """patch 224 at depth 6 is not divisible — that is not a memory question."""
        assert not probe_script._valid((6, 224, 64, 1))
        assert probe_script._valid((5, 192, 64, 1))


class TestFailureDiagnostics:
    """A node-level CUDA fault must not read as "this machine has no GPU"."""

    def test_names_the_fabric_manager_for_cuda_error_802(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Job 4209749: driver present, GPU allocated, CUDA still would not start."""
        message = (
            "CUDA initialization: Unexpected error from cudaGetDeviceCount(). "
            "Error 802: system not yet initialized"
        )
        monkeypatch.setattr(
            probe_script, "_cuda_init_report", lambda: (False, (message,))
        )
        monkeypatch.setattr(
            probe_script, "_fabric_state", lambda: ("Completed", ["Fabric"])
        )
        report = "\n".join(probe_script._cuda_diagnostics())
        assert "NODE FAULT" in report
        assert "fabricmanager" in report
        assert "--exclude=" in report

    def test_a_missing_driver_is_reported_as_a_container_problem(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The opposite fault needs the opposite fix, so it must not say node."""
        monkeypatch.setattr(probe_script, "_cuda_init_report", lambda: (False, ()))
        import ctypes

        def _boom(_name: str) -> None:
            raise OSError("libcuda.so.1: cannot open shared object file")

        monkeypatch.setattr(ctypes, "CDLL", _boom)
        report = "\n".join(probe_script._cuda_diagnostics())
        assert "--nv" in report
        assert "NODE FAULT" not in report

    def test_an_unconverged_fabric_is_a_node_fault_even_with_no_error_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Job 4209753: torch had cached its init, so no error code survived.

        nvidia-smi listed the GPU, fabricmanager reported 'active', and the only
        honest signal left was Fabric State sitting at 'In Progress'.
        """
        monkeypatch.setattr(probe_script, "_cuda_init_report", lambda: (False, ()))
        monkeypatch.setattr(
            probe_script,
            "_fabric_state",
            lambda: ("In Progress", ["Fabric", "State : In Progress"]),
        )
        report = "\n".join(probe_script._cuda_diagnostics())
        assert "NODE FAULT" in report
        assert "In Progress" in report

    def test_a_converged_fabric_is_not_blamed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(probe_script, "_cuda_init_report", lambda: (False, ()))
        monkeypatch.setattr(
            probe_script, "_fabric_state", lambda: ("Completed", ["Fabric"])
        )
        assert "NODE FAULT" not in "\n".join(probe_script._cuda_diagnostics())
