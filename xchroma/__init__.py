"""XChroma's installable distribution and command-line entry point.

Scientific modules remain available as xtrain, xatac and xbench. Importing
xchroma does not load models, initialize CUDA or download checkpoints.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xchroma")
except PackageNotFoundError:
    __version__ = "0.4.0"

__all__ = ["__version__", "Predictor", "PredictionResult"]


def __getattr__(name):
    if name in ("Predictor", "PredictionResult"):
        from .api import Predictor, PredictionResult
        return {"Predictor": Predictor, "PredictionResult": PredictionResult}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
