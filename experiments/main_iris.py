"""Load and split the data for the Python Iris experiment."""

import numpy as np

from .datasets import Datasets
from .simple_split import data_train_test, mark_novelty, train_test_indices


def iris_split(path, rng, held_out_class):
    X, y = Datasets().load_iris(path)
    classes = np.unique(y)
    if held_out_class not in classes:
        raise ValueError(f"Iris labels are {classes.tolist()}")

    train, test = train_test_indices(y, 0.8, [held_out_class], rng)
    X_train, X_test, y_train, y_test = data_train_test(train, test, X, y)
    return X_train, y_train, X_test, mark_novelty(y_test, np.unique(y_train))
