"""The "what this page computes" explainer for a dosimetry result.

Long-form text with the formulas the numbers come from. It lives in its own
module because it is ~100 lines of prose that told you nothing about the page's
structure while it sat inline in the middle of the tab definitions.
"""

from __future__ import annotations

import streamlit as st


def _fit_section() -> None:
    st.markdown("#### 1 · Fit a decay curve per ROI")
    st.latex(r"A(t) = A_0 \cdot e^{-\ln 2 \cdot t / T_{eff}}")
    st.markdown(
        "The measured activity points (one per timepoint) are fit with least "
        "squares (`scipy.optimize.curve_fit`, in hours) to this "
        "mono-exponential decay:\n"
        "- **A₀** — activity at injection time, extrapolated back from the "
        "fit (Bq).\n"
        "- **T_eff** — *effective* half-life (h): physical decay combined "
        "with biological clearance, so it can never exceed ¹⁷⁷Lu's physical "
        "half-life of 159.5 h.\n"
        "- **R²** — how well the curve matches the measured points "
        "(1.0 = perfect)."
    )


def _integration_section() -> None:
    st.markdown("#### 2 · Integrate to cumulated activity Ã")
    st.markdown(
        "Ã is the total number of decays in the ROI from injection to "
        "infinity — the quantity dose is built from. Two ways to get it (pick "
        "with **Integration method** at the top of the page):"
    )
    ic1, ic2 = st.columns(2)
    with ic1:
        st.markdown("**Fitted** (closed-form)")
        st.latex(r"\tilde{A} = \frac{A_0 \cdot T_{eff}}{\ln 2}")
        st.caption(
            "Analytic integral of the fitted exponential. Only valid when the "
            "fit is *physically admissible* — see below."
        )
    with ic2:
        st.markdown("**Hybrid** (always defined)")
        st.latex(
            r"\tilde{A} = A(t_1)t_1 + \int_{t_1}^{t_N}\!A\,dt "
            r"+ \frac{A(t_N)\cdot T_{tail}}{\ln 2}"
        )
        st.caption(
            "First point held flat back to t=0, trapezoid rule across the "
            "measured points, then a tail using T_eff when admissible or the "
            "159.5 h physical half-life otherwise. Never diverges."
        )
    st.markdown("#### 3 · Fit reliability")
    st.markdown(
        "A fit is flagged **unreliable** — its fitted Ã withheld, hybrid still "
        "shown — when any of:\n"
        "- **poor_fit** — R² < 0.5\n"
        "- **non_finite_half_life** — T_eff is ≤ 0 or not finite\n"
        "- **half_life_exceeds_physical** — T_eff > 159.5 h, i.e. the "
        "timepoints don't constrain a real decay (uptake still rising, or "
        "noise dominates)"
    )


def _roi_section(margin_suffix: str, margin_iters: int) -> None:
    st.markdown("#### Regions of interest")
    st.markdown(
        "- **Lesion** — voxels labelled ≥ 3 in the lesion map, one ROI per "
        "lesion.\n"
        f"- **Lesion (with margin)** (`…{margin_suffix}`) — the lesion mask "
        f"dilated by {margin_iters} voxels, i.e. the lesion plus its "
        "surrounding ring.\n"
        "- **Kidney** — labels 1/2 from the same map; `kidneys` is the union "
        "of both.\n"
        "- **Marrow** — a lesion-bearing vertebra/sacrum, minus the lesion "
        "voxels (so leftover spill-in is kept).\n"
        f"- **Marrow, ring removed** (`…{margin_suffix}`) — same bone, minus "
        f"the lesion dilated by {margin_iters} voxels — strips out the "
        "partial-volume ring right around the lesion, leaving only marrow "
        "further away. Comparing the two says how much activity sits in that "
        "ring (see **Regions → marrow spill-in**).\n"
        "- **Clean vertebra** (`clean_vertebrae_…`) — a vertebra that does "
        "*not* contain any lesion; `all_clean_vertebraes` is their union."
    )


def _dose_section(payload: dict) -> None:
    st.markdown("#### Absorbed dose")
    s_ref = payload.get("s_value_ref_mgy_mbq_s")
    m_ref = payload.get("ref_mass_g")
    rho = payload.get("tissue_density_g_ml")
    st.latex(
        r"S = 10^{-9}\cdot"
        + f"{s_ref}"
        + r"\cdot\frac{"
        + f"{m_ref}"
        + r"}{m_{ROI}}\ \left[\tfrac{Gy}{Bq\cdot s}\right]"
        r"\qquad D = S\cdot\tilde{A}"
    )
    st.caption(
        f"m_ROI = V_ROI · {rho} g/mL is the ROI's own mass; the reference "
        f"S-value ({s_ref} mGy/MBq/s) is for the *whole* reference red marrow "
        f"({m_ref} g), rescaled down to the much smaller ROI. That makes the "
        "absolute Gy read high for a single vertebra — but since the same S "
        "applies to every source for a given ROI, *ratios* between input, "
        "prediction and true are unaffected."
    )


def _sources_section() -> None:
    st.markdown("#### Comparing sources")
    st.markdown(
        "`input` = reconstruction fed to the model, `prediction` = the model's "
        "(partial-volume-corrected) output, `true` = ground truth, when "
        "available. Percent differences are computed on cumulated activity as "
        "`(value − reference) / reference · 100`:\n"
        "- **pred_vs_input** — how much the model changed the measurement.\n"
        "- **input_vs_true** — how far off the uncorrected reconstruction "
        "was.\n"
        "- **pred_vs_true** — how far off the model's output still is.\n\n"
        "Since dose is Ã scaled by a constant per ROI/source, these same "
        "percentages describe the dose difference too — see **Overview → "
        "performance** for where the model helps or hurts."
    )


def render(payload: dict, margin_suffix: str) -> None:
    """The full explainer for *payload*'s result."""
    st.markdown(
        "### What this page computes\n"
        "Dosimetry estimates how much radiation dose a region of tissue "
        "absorbed from an injected radiotracer (¹⁷⁷Lu), by measuring activity "
        "(Bq) in that region at a few scan timepoints (e.g. 4 h, 24 h, 48 h, "
        "168 h) and integrating over time. Three steps, run per ROI and per "
        "source (`input`, `prediction`, `true`):"
    )
    _fit_section()
    _integration_section()
    _roi_section(margin_suffix, int(payload.get("lesion_margin_iters", 3)))
    if payload.get("dose_enabled"):
        _dose_section(payload)
    _sources_section()
