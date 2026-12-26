"""Public package interface for spectro_nn."""

__all__ = ["__version__", "hello"]

__version__ = "0.1.0"


def hello() -> str:
    """Return a simple package health string for smoke checks."""
    return "Hello from spectro-nn!"
