"""Structural types describing what ``build_model`` reads off a model config.

``core`` may not import ``config``: the dependency rule points inward, and a
network should be constructible in a test without composing a Hydra
experiment. These Protocols name exactly the attributes the factory touches,
so ``config.ModelConfig`` still satisfies them by shape — no adapter, no
duplicated defaults, and pyright reports a drift on either side.
"""

from __future__ import annotations

from typing import Protocol


class UnetSpec(Protocol):
    """``build_model``'s view of ``config.UnetConfig`` (builds ``UNet3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def use_batchnorm(self) -> bool: ...

    @property
    def activation(self) -> str: ...


class SwinIRSpec(Protocol):
    """``build_model``'s view of ``config.SwinIRConfig`` (builds ``SwinIR3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def window_size(self) -> int: ...


class SwinFIRSpec(Protocol):
    """``build_model``'s view of ``config.SwinFIRConfig`` (builds ``SwinFIR3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def window_size(self) -> int: ...

    @property
    def global_residual(self) -> bool: ...


class RestormerSpec(Protocol):
    """``build_model``'s view of ``config.RestormerConfig`` (builds ``Restormer3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def expansion_factor(self) -> float: ...


class MambaSpec(Protocol):
    """``build_model``'s view of ``config.MambaConfig`` (builds ``Mamba3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def state_dim(self) -> int: ...

    @property
    def expansion_factor(self) -> float: ...


class SwinUNETRSpec(Protocol):
    """``build_model``'s view of ``config.SwinUNETRConfig`` (builds ``SwinUNETR3D``)."""

    @property
    def num_filters(self) -> int: ...

    @property
    def num_blocks(self) -> int: ...

    @property
    def num_heads(self) -> int: ...

    @property
    def window_size(self) -> int: ...


class ModelSpec(Protocol):
    """The model-selection surface: a name, the channel counts, per-arch knobs."""

    @property
    def name(self) -> object:
        """Architecture name; a plain string or anything with ``.value``."""
        ...

    @property
    def in_channels(self) -> int: ...

    @property
    def out_channels(self) -> int: ...

    @property
    def unet(self) -> UnetSpec: ...

    @property
    def swinir(self) -> SwinIRSpec: ...

    @property
    def swinfir(self) -> SwinFIRSpec: ...

    @property
    def restormer(self) -> RestormerSpec: ...

    @property
    def mamba(self) -> MambaSpec: ...

    @property
    def swinunetr(self) -> SwinUNETRSpec: ...
