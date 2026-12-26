"""``scripts/dosimetry_nifti.py`` integrates the curve the way the package does.

The script is standalone (no package entry point imports it), and it used to
carry its own AUC arithmetic. That second implementation was wrong twice, both
times in the same direction on every patient, so a dose it reported could not
be compared with one the pipeline produced.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from spectro_nn.core.dosimetry.curves import (
    LU177_HALFLIFE_HOURS,
    SECONDS_PER_HOUR,
    fit_tac,
    hybrid_auc,
)

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dosimetry_nifti.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dosimetry_nifti", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TIMEPOINTS = [24.0, 48.0, 72.0]
#: A kidney TAC with a 50 h effective half-life -- physical 177Lu decay plus
#: ordinary biological clearance.
T_EFF_HOURS = 50.0
ACTIVITIES = [1.0e6 * 0.5 ** (t / T_EFF_HOURS) for t in TIMEPOINTS]


def test_the_script_reports_the_packages_cumulated_activity() -> None:
    module = _load()

    auc, tail_h, tail_source = module.cumulated_activity(ACTIVITIES, TIMEPOINTS)

    expected = hybrid_auc(TIMEPOINTS, ACTIVITIES, fit_tac(TIMEPOINTS, ACTIVITIES))
    assert expected is not None
    assert auc == pytest.approx(expected.cumulated_activity_bq_s)
    assert tail_h == pytest.approx(T_EFF_HOURS, rel=1e-3)
    assert tail_source == "fitted"


def test_the_old_arithmetic_overstated_this_curve_by_half() -> None:
    """Pins the size of what was fixed, so a regression is not subtle.

    The replaced code was ``trapezoid(activities, timepoints) +
    activities[-1] / (ln2 / 159.5)``: no 0 -> 24h head, and a tail
    extrapolated at the PHYSICAL half-life for a curve that clears in 50 h.
    """
    module = _load()

    auc_bq_h = module.cumulated_activity(ACTIVITIES, TIMEPOINTS)[0] / SECONDS_PER_HOUR
    old = float(np.trapezoid(ACTIVITIES, TIMEPOINTS)) + ACTIVITIES[-1] / (
        np.log(2) / LU177_HALFLIFE_HOURS
    )

    assert (old - auc_bq_h) / auc_bq_h == pytest.approx(0.593, abs=0.01)


def test_the_tail_falls_back_to_the_physical_half_life_when_the_fit_is_unusable() -> (
    None
):
    """A flat curve has no decay to fit; 159.5 h is then the upper bound."""
    module = _load()

    _auc, tail_h, tail_source = module.cumulated_activity(
        [1.0e6, 1.0e6, 1.0e6], TIMEPOINTS
    )

    assert tail_h == pytest.approx(LU177_HALFLIFE_HOURS)
    assert tail_source == "physical"


def test_the_dose_factor_consumes_bq_seconds() -> None:
    """The AUC unit changed from Bq*h to Bq*s; the factor had to drop its 3600.

    Reads as: one Bq/mL held for one second deposits one mean beta energy per
    mL, over a kidney of 1.04 g/mL.
    """
    module = _load()

    factor = float(module.DOSE_FACTOR_GY_PER_BQ_S_ML)
    assert factor == pytest.approx(
        module.LU177_MEAN_ENERGY_JOULES / module.KIDNEY_DENSITY_KG_ML
    )
    assert not hasattr(module, "DOSE_FACTOR_GY_PER_BQ_H_ML")
    assert not hasattr(module, "tail_integral")
