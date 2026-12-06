"""XChroma's installable distribution and command-line entry point.

Scientific modules remain available as xtrain, xatac and xbench. Importing
xchroma does not load models, initialize CUDA or download checkpoints.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xchroma")
except PackageNotFoundError:
    __version__ = "0.3.1"

__all__ = ["__version__"]
