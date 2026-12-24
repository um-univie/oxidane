"""Compatibility imports for the original molecules-py bindings."""
import oxidane as _oxidane
from oxidane import *
from oxidane import __all__, __version__


def __getattr__(name):
    renamed = _oxidane._RENAMED.get(name)
    if renamed is None:
        raise AttributeError(f"module 'molecules' has no attribute {name!r}")
    import warnings

    warnings.warn(
        f"molecules.{name} is renamed to oxidane.{renamed}",
        DeprecationWarning,
        stacklevel=2,
    )
    return getattr(_oxidane, renamed)
