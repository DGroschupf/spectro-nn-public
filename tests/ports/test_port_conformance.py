"""Every adapter must satisfy the port it claims to implement.

The ports are ``Protocol``s, so nothing enforces conformance at import time —
a renamed method or a drifted signature only surfaces when the wiring runs on
a cluster. Three layers of guard here:

* **Static** — the annotated assignments in :func:`_static_conformance` are
  checked by pyright (``tests/ports`` is inside ``include``). It is the layer
  that reads annotations properly, but it does NOT run in CI: the CI workflow
  runs ruff, complexipy and pytest only, and [tool.pyright] says so
  ("Not in CI yet: 44 pre-existing errors under src/ have to be cleared
  first"). So nothing automated enforces it today.
* **Runtime, names** — ``issubclass`` against the runtime-checkable protocols
  catches a *missing* method.
* **Runtime, signatures** — :class:`TestSignatureConformance`. The
  ``issubclass`` check above is signature-blind by design: a class given every
  one of DataPort's method names as ``lambda self, *a, **k: None`` passes it.
  With pyright out of CI that left a renamed or dropped parameter with no
  guard at all, on exactly the wiring that only executes on a cluster.

Adapters are imported inside the test bodies: several drag torch/MONAI, and a
module-level import would tax every collection (see ``test_import_weight``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from spectro_nn.ports.catalog_port import CatalogPort
    from spectro_nn.ports.data_port import DataPort
    from spectro_nn.ports.dataset_check_port import DatasetCheckPort
    from spectro_nn.ports.model_registry_port import ModelRegistryPort
    from spectro_nn.ports.optimization_port import OptimizationPort
    from spectro_nn.ports.tracking_port import TrackingPort
    from spectro_nn.ports.training import TrainingPort


def _static_conformance() -> None:
    """Never called — exists so pyright checks every adapter against its port.

    Each assignment is an assignability check: if an adapter's method set or
    signatures drift from the protocol, this function stops type-checking.
    """
    from spectro_nn.adapters.dataset_inspector import NpzDatasetInspector
    from spectro_nn.adapters.model_registry_adapter import ModelRegistryAdapter
    from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
    from spectro_nn.adapters.optuna_adapter import OptunaAdapter
    from spectro_nn.adapters.sqlite_catalog_adapter import SqliteCatalogAdapter
    from spectro_nn.adapters.sqlite_tracking_adapter import SqliteTrackingAdapter
    from spectro_nn.orchestration.training_service import (
        TrainingService,
        _NullTrackingAdapter,
    )

    _data: type[DataPort] = NiftiAdapter
    _check: type[DatasetCheckPort] = NpzDatasetInspector
    _registry: type[ModelRegistryPort] = ModelRegistryAdapter
    _optimization: type[OptimizationPort] = OptunaAdapter
    _catalog: type[CatalogPort] = SqliteCatalogAdapter
    _tracking: type[TrackingPort] = SqliteTrackingAdapter
    _null_tracking: type[TrackingPort] = _NullTrackingAdapter
    _training: type[TrainingPort] = TrainingService


class TestRuntimeConformance:
    """``isinstance`` guards: a missing protocol method fails here."""

    def test_nifti_adapter_is_a_data_port(self) -> None:
        from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter
        from spectro_nn.ports.data_port import DataPort

        assert issubclass(NiftiAdapter, DataPort)

    def test_dataset_inspector_is_a_dataset_check_port(self) -> None:
        from spectro_nn.adapters.dataset_inspector import NpzDatasetInspector
        from spectro_nn.ports.dataset_check_port import DatasetCheckPort

        assert issubclass(NpzDatasetInspector, DatasetCheckPort)

    def test_local_registry_is_a_model_registry_port(self) -> None:
        from spectro_nn.adapters.model_registry_adapter import ModelRegistryAdapter
        from spectro_nn.ports.model_registry_port import ModelRegistryPort

        assert issubclass(ModelRegistryAdapter, ModelRegistryPort)

    def test_optuna_adapter_is_an_optimization_port(self) -> None:
        from spectro_nn.adapters.optuna_adapter import OptunaAdapter
        from spectro_nn.ports.optimization_port import OptimizationPort

        assert issubclass(OptunaAdapter, OptimizationPort)

    def test_sqlite_catalog_adapter_is_a_catalog_port(self) -> None:
        from spectro_nn.adapters.sqlite_catalog_adapter import SqliteCatalogAdapter
        from spectro_nn.ports.catalog_port import CatalogPort

        assert issubclass(SqliteCatalogAdapter, CatalogPort)

    def test_both_tracking_adapters_are_tracking_ports(self) -> None:
        from spectro_nn.adapters.sqlite_tracking_adapter import SqliteTrackingAdapter
        from spectro_nn.orchestration.training_service import _NullTrackingAdapter
        from spectro_nn.ports.tracking_port import TrackingPort

        assert issubclass(SqliteTrackingAdapter, TrackingPort)
        assert issubclass(_NullTrackingAdapter, TrackingPort)

    def test_training_service_is_a_training_port(self) -> None:
        from spectro_nn.orchestration.training_service import TrainingService
        from spectro_nn.ports.training import TrainingPort

        assert issubclass(TrainingService, TrainingPort)


#: ``(adapter, port)`` by import path, so collection stays cheap — several
#: adapters drag torch/MONAI. Mirrors :func:`_static_conformance` exactly; a
#: new pair belongs in both.
_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("spectro_nn.adapters.npz_nifti_adapter", "NiftiAdapter", "data_port", "DataPort"),
    (
        "spectro_nn.adapters.dataset_inspector",
        "NpzDatasetInspector",
        "dataset_check_port",
        "DatasetCheckPort",
    ),
    (
        "spectro_nn.adapters.model_registry_adapter",
        "ModelRegistryAdapter",
        "model_registry_port",
        "ModelRegistryPort",
    ),
    (
        "spectro_nn.adapters.optuna_adapter",
        "OptunaAdapter",
        "optimization_port",
        "OptimizationPort",
    ),
    (
        "spectro_nn.adapters.sqlite_catalog_adapter",
        "SqliteCatalogAdapter",
        "catalog_port",
        "CatalogPort",
    ),
    (
        "spectro_nn.adapters.sqlite_tracking_adapter",
        "SqliteTrackingAdapter",
        "tracking_port",
        "TrackingPort",
    ),
    (
        "spectro_nn.orchestration.training_service",
        "_NullTrackingAdapter",
        "tracking_port",
        "TrackingPort",
    ),
    (
        "spectro_nn.orchestration.training_service",
        "TrainingService",
        "training",
        "TrainingPort",
    ),
)


def _callable_signature(owner: type, name: str) -> object:
    """``inspect.signature`` of *name* on *owner*, minus ``self``."""
    import inspect

    params = list(inspect.signature(getattr(owner, name)).parameters.values())
    return [(p.name, p.kind, p.default is not inspect.Parameter.empty) for p in params]


class TestSignatureConformance:
    """A protocol method's parameters must match on the adapter, not just exist.

    ``issubclass`` against a runtime-checkable Protocol compares method NAMES
    only -- a class handed every DataPort name as ``lambda self, *a, **k: None``
    passes it. pyright is the layer that reads the annotations, and it is not
    in CI (see the module docstring), so a renamed, added or dropped parameter
    had no automated guard whatsoever.

    Parameter names, kinds and has-a-default are compared; annotations are
    left to pyright, where they are checked properly and where string-vs-object
    forms under ``from __future__ import annotations`` do not produce noise.
    """

    @pytest.mark.parametrize(
        ("adapter_module", "adapter_name", "port_module", "port_name"),
        _PAIRS,
        ids=lambda value: value.rsplit(".", 1)[-1],
    )
    def test_every_protocol_method_matches(
        self,
        adapter_module: str,
        adapter_name: str,
        port_module: str,
        port_name: str,
    ) -> None:
        import importlib

        adapter = getattr(importlib.import_module(adapter_module), adapter_name)
        port = getattr(
            importlib.import_module(f"spectro_nn.ports.{port_module}"), port_name
        )

        methods = [
            name
            for name in vars(port)
            if not name.startswith("_") and callable(getattr(port, name, None))
        ]
        assert methods, f"{port_name} declares no methods — pairing is wrong"

        mismatches = {
            name: (_callable_signature(port, name), _callable_signature(adapter, name))
            for name in methods
            if hasattr(adapter, name)
            and _callable_signature(port, name) != _callable_signature(adapter, name)
        }

        missing = [name for name in methods if not hasattr(adapter, name)]
        assert not missing, f"{adapter_name} is missing {missing}"
        assert not mismatches, f"{adapter_name} drifted from {port_name}: " + "; ".join(
            f"{name}: port {port_sig} vs adapter {adapter_sig}"
            for name, (port_sig, adapter_sig) in mismatches.items()
        )

    def test_the_issubclass_guard_alone_would_not_catch_this(self) -> None:
        """Pins why the class above exists, so it is not "simplified" away."""
        from spectro_nn.ports.data_port import DataPort

        drifted = type(
            "Drifted",
            (),
            {
                name: (lambda self, *args, **kwargs: None)
                for name in vars(DataPort)
                if not name.startswith("_")
            },
        )

        assert issubclass(drifted, DataPort)  # names only — no signature seen
        assert _callable_signature(DataPort, "load_train") != _callable_signature(
            drifted, "load_train"
        )


class TestPortsDeclareNoImplementation:
    """``ports/`` holds protocols only — no concrete logic may leak in."""

    def test_every_port_module_defines_only_protocols(self) -> None:
        import importlib
        import inspect
        import pkgutil
        from typing import Protocol

        import spectro_nn.ports as ports_pkg

        for mod_info in pkgutil.iter_modules(ports_pkg.__path__):
            module = importlib.import_module(f"spectro_nn.ports.{mod_info.name}")
            for name, obj in vars(module).items():
                if not inspect.isclass(obj) or obj.__module__ != module.__name__:
                    continue
                assert Protocol in obj.__bases__, (
                    f"{module.__name__}.{name} is a concrete class; "
                    "ports/ may only define Protocols"
                )
