"""Seeded class holdout and row splitting for novelty detection experiments."""

from numbers import Integral

import numpy as np


def select_classes(y, n_untrained, rng):
    """Return the known classes and a random selection of held-out classes."""
    classes = np.unique(y)
    if isinstance(n_untrained, bool) or not isinstance(n_untrained, Integral):
        raise ValueError("n_untrained must be an integer")
    if not 0 <= n_untrained < len(classes):
        raise ValueError("n_untrained must leave at least one known class")
    held_out = rng.choice(classes, size=n_untrained, replace=False)
    return classes[~np.isin(classes, held_out)], held_out


def train_test_indices(y, training_ratio, held_out, rng):
    """Put floor(ratio * n) rows per known class in training and sample each class for evaluation."""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y):
        raise ValueError("y must be a nonempty label vector")
    if not 0 < training_ratio < 1:
        raise ValueError("training_ratio must be in (0, 1)")
    classes = np.unique(y)
    if not np.isin(held_out, classes).all():
        raise ValueError(f"held-out labels must be among {classes.tolist()}")
    train, test = [], []
    for label in classes:
        rows = rng.permutation(np.flatnonzero(y == label))
        cutoff = int(training_ratio * len(rows))
        if label not in held_out:
            train.extend(rows[:cutoff])
        test.extend(rows[cutoff:])
    if not train:
        raise ValueError("the split must leave at least one training sample")
    return np.asarray(train, dtype=np.intp), np.asarray(test, dtype=np.intp)


def data_train_test(train_indices, test_indices, X, y=None):
    """Extract feature rows and optional labels using the supplied index arrays."""
    X = np.asarray(X)
    if y is None:
        return X[train_indices], X[test_indices], None, None
    y = np.asarray(y)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def mark_novelty(y, known_classes, novelty_label=-1):
    """Replace labels outside the known classes with the experiment's novelty label."""
    y = np.asarray(y)
    novelty = np.asarray(novelty_label)
    dtype = np.result_type(y.dtype, novelty.dtype)
    if y.dtype.kind in "US" or novelty.dtype.kind in "US":
        dtype = object
    result = y.astype(dtype)
    result[~np.isin(y, known_classes)] = novelty_label
    return result
