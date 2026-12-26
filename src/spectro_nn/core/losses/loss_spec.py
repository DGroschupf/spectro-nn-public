"""Structural types describing what the losses read off a loss config.

Same reason as ``core.networks.model_spec``: ``core`` may not import
``config``, and a loss should be constructible in a test from plain numbers.
``config.LossConfig`` / ``config.PVCLossConfig`` satisfy these by shape, so
there is no adapter to maintain and no second copy of the defaults — the
defaults live once, on the Pydantic models.
"""

from __future__ import annotations

from typing import Literal, Protocol


class PVCLossSpec(Protocol):
    """Every term weight :meth:`PVCLoss.from_config` reads."""

    @property
    def weight_l1_body(self) -> float: ...

    @property
    def weight_l1_other(self) -> float: ...

    @property
    def region_normalized_l1(self) -> bool: ...

    @property
    def weight_boundary_rmse(self) -> float: ...

    @property
    def weight_gradient(self) -> float: ...

    @property
    def weight_gaussblurred_gradient(self) -> float: ...

    @property
    def gauss_gradient_sigma(self) -> float: ...

    @property
    def weight_rc(self) -> float: ...

    @property
    def weight_activity_conservation(self) -> float: ...

    @property
    def weight_masked_gradient(self) -> float: ...

    weight_l1_kidney: float
    weight_l1_lesion: float
    weight_l2_body: float
    weight_l2_other: float
    weight_l2_kidney: float
    weight_l2_lesion: float

    @property
    def weight_false_hotspot(self) -> float: ...

    @property
    def weight_metabolic_fidelity(self) -> float: ...

    @property
    def weight_focal_frequency(self) -> float: ...

    @property
    def focal_frequency_alpha(self) -> float: ...

    @property
    def weight_ring_rc(self) -> float: ...

    @property
    def weight_ring_overshoot(self) -> float: ...

    @property
    def ring_steps(self) -> int: ...

    @property
    def weight_transport(self) -> float: ...

    @property
    def transport_sigmas(self) -> list[float]: ...

    @property
    def transport_total_weight(self) -> float: ...

    @property
    def weight_lesion_balance(self) -> float: ...

    @property
    def boundary_width(self) -> int: ...

    @property
    def selected_indices(self) -> list[int] | None: ...

    @property
    def boundary_shell(self) -> Literal["seg_and_lesion_map", "lesion_map"]: ...


class LossSpec(Protocol):
    """The two composite weights plus the nested PVC term weights."""

    @property
    def pvc_weight(self) -> float: ...

    @property
    def dice_weight(self) -> float: ...

    @property
    def dice_reduction(self) -> str: ...

    @property
    def pvc(self) -> PVCLossSpec: ...
