"""Shared class-holdout and synthetic evaluation protocols for the experiment scripts."""

from dataclasses import replace

import numpy as np

from models.lmnn_nd import CenterScale

from .datasets import Datasets
from .manager import ExperimentManager, ExperimentSplit
from .reporting import KNN_METHODS
from .simple_split import select_classes


def parameter_grids(preset, args, splits):
    selected_methods = args.method or preset.keys()
    if any(method in KNN_METHODS for method in selected_methods):
        smallest_class = min(
            np.unique(split.y_train, return_counts=True)[1].min() for split in splits
        )
        max_neighbors = min(args.max_neighbors, int(smallest_class) - 1)
        if max_neighbors < 1:
            raise ValueError("a KNN experiment needs at least two training rows in every known class")
    grids = {}
    for method in selected_methods:
        grid = {name: _grid_values(name, value, args.grid_points) for name, value in preset[method].items()}
        if method in KNN_METHODS and "n_neighbors" not in grid:
            grids[method] = [dict(grid, n_neighbors=[k], min_neighbors=list(range(1, k + 1)))
                             for k in range(1, max_neighbors + 1)]
        else:
            if method == "mcsvm":
                grid["random_state"] = [args.seed]
            grids[method] = grid
    return grids


def _grid_values(name, value, points):
    if not isinstance(value, tuple):
        return [value]
    if name == "degree":
        low, high = value
        count = min(points, high - low + 1)
        return np.rint(np.linspace(low, high, count)).astype(int).tolist()
    return np.linspace(*value, points).tolist()


def run_class_holdout(args, loader, preset, extra_held_out=0, *, held_out_count=None):
    """Run the real-data protocol with scaling fitted on each training partition."""
    rng = np.random.default_rng(args.seed)
    X, y = loader(Datasets(args.datasets_dir))
    n_held_out = len(np.unique(y)) // 4 + extra_held_out if held_out_count is None else held_out_count
    splits = []
    for _ in range(args.repetitions):
        _, held_out = select_classes(y, n_held_out, rng)
        split = ExperimentSplit.from_pool(X, y, 0.8, held_out, rng)
        scaler = CenterScale()
        X_train = scaler.fit_transform(split.X_train)
        splits.append(replace(split, X_train=X_train, X_eval=scaler.transform(split.X_eval),
                              feature_mean=scaler.mean_, feature_scale=scaler.scale_))
    manager = ExperimentManager(args.output_dir)
    return manager.run_experiments(parameter_grids(preset, args, splits), splits)


def run_synthetic(args, dataset, preset, rng, *, output_dir=None):
    """Calibrate on the sample pool and evaluate on the separate synthetic test data."""
    splits = [ExperimentSplit.from_pool(dataset.X, dataset.y, 0.7, [-1], rng)
              for _ in range(args.repetitions)]
    manager = ExperimentManager(args.output_dir if output_dir is None else output_dir)
    selected = manager.run_experiments(parameter_grids(preset, args, splits), splits)
    train_indices = np.flatnonzero(dataset.y != -1)
    X_train, y_train = dataset.X[train_indices], dataset.y[train_indices]
    eval_indices = np.arange(len(dataset.ytest))
    test_arrays = [dataset.xtest] if dataset.xtest.ndim == 2 else np.moveaxis(dataset.xtest, -1, 0)
    test = [ExperimentSplit(X_train, y_train, X_test, dataset.ytest, train_indices, eval_indices)
            for X_test in test_arrays]
    return selected, manager.run_evaluation_tests(selected, test)
