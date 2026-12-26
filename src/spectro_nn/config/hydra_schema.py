"""Hydra structured-config schema generated from the Pydantic models.

``hydra_zen.builds`` introspects ``ExperimentConfig``'s signature (including
all nested Pydantic sub-models) and produces a typed dataclass schema. The
schema is registered in Hydra's ConfigStore and listed first in
``configs/hydra/base.yaml``'s defaults, so:

- the schema can never drift from the code — it IS derived from the code,
- composed configs carry ``_target_`` chains, so ``hydra_zen.instantiate``
  constructs real ``ExperimentConfig`` objects and every Pydantic validator
  runs before any compute starts.
"""

from hydra.core.config_store import ConfigStore
from hydra_zen import builds

from spectro_nn.config.experiment import ExperimentConfig

# Typed dataclass mirroring ExperimentConfig's full signature; nested Pydantic
# defaults are converted recursively.
ExperimentSchema = builds(ExperimentConfig, populate_full_signature=True)

_SCHEMA_NAME = "base_schema"


def register_schemas() -> None:
    """Register the generated schema in Hydra's ConfigStore (idempotent)."""
    cs = ConfigStore.instance()
    cs.store(name=_SCHEMA_NAME, node=ExperimentSchema)
