"""spectro_db: pure-stdlib SQLite catalog for spectro-nn.

Tracks models, inferences, evaluations, hyperparameter searches and NPZ
datasets across the mac / cluster / nuk workstations. Contains no torch or
ML dependencies so it can run on any machine (CLI, frontend, sync) without
importing the heavy ``spectro_nn`` stack.

Dependency direction is strictly ``spectro_nn -> spectro_db``; this package
must never import from ``spectro_nn``.
"""

from spectro_db.schema import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION", "__version__"]

__version__ = "0.1.0"
