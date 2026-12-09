"""Multiclass novelty detectors with Euclidean and learned distances."""

from importlib import import_module

# Load core estimators only when requested so models.others can stand alone.
_DETECTOR_MODULES = {
    "KLMNNNoveltyDetector": ".klmnn_nd",
    "KNNNoveltyDetector": ".knn_nd",
    "LMNNNoveltyDetector": ".lmnn_nd",
}
__all__ = list(_DETECTOR_MODULES)


def __getattr__(name):
    if name not in _DETECTOR_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    detector = getattr(import_module(_DETECTOR_MODULES[name], __name__), name)
    globals()[name] = detector
    return detector


def __dir__():
    return sorted(set(globals()) | set(__all__))
