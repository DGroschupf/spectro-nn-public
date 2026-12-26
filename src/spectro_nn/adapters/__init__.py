"""Adapter implementations for external systems.

``TrainingService`` is deliberately absent: it wires adapters,
application services and the pipeline together, which makes it a
composition root, not an adapter. It lives in ``orchestration``.
"""

from spectro_nn.adapters.model_registry_adapter import ModelRegistryAdapter
from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
from spectro_nn.adapters.optuna_adapter import OptunaAdapter

__all__ = [
    "ModelRegistryAdapter",
    "NiftiAdapter",
    "OptunaAdapter",
]
