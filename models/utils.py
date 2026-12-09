"""Input validation and label encoding shared by the novelty detectors."""

from numbers import Integral

import numpy as np


def samples(X):
    if np.iscomplexobj(X):
        raise ValueError("X must contain real-valued samples")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional array with at least one feature")
    return X


def encode_labels(y, n_samples, novelty_label):
    y = np.asarray(y)
    if not n_samples or y.ndim != 1 or len(y) != n_samples:
        raise ValueError("fit requires a nonempty X and a one-dimensional y with one label per row")
    if y.dtype.kind not in "biufUS" or (y.dtype.kind == "f" and not np.isfinite(y).all()):
        raise ValueError("y must contain finite numeric or string labels")
    novelty = np.asarray(novelty_label)
    if novelty.ndim or novelty.dtype.kind not in "biufUS" or (
        novelty.dtype.kind == "f" and not np.isfinite(novelty)
    ):
        raise ValueError("novelty_label must be a single finite numeric or string label")
    if novelty.item() in y.tolist():
        raise ValueError("novelty_label is reserved and cannot be a training label")

    classes, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
    dtype = np.result_type(y.dtype, novelty.dtype)
    if {y.dtype.kind, novelty.dtype.kind} <= {"b", "i", "u"}:
        dtype = dtype if dtype.kind in "biu" else np.dtype(object)
    elif y.dtype.kind == "f" and novelty.dtype.kind in "biu":
        if int(dtype.type(novelty.item())) != novelty.item():
            dtype = np.dtype(object)
    elif y.dtype.kind != novelty.dtype.kind:
        dtype = np.dtype(object)
    return classes, labels, counts, novelty.item(), dtype


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
