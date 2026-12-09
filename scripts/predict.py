"""Predict using saved calibration settings."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .manager import DETECTORS, ExperimentManager, load_splits
from .reporting import knn_grid_results, read_metric_rows


def _prediction_settings(directory, methods, knn_grid):
    if knn_grid:
        settings = {}
        for row in knn_grid_results(read_metric_rows(directory / "calibration.csv")):
            method = row["method"]
            if methods is None or method in methods:
                pair = f"K={row['n_neighbors']}-kappa={row['min_neighbors']}"
                settings.setdefault(pair, {})[method] = {"parameters": json.loads(row["parameters"])}
    else:
        selected = json.loads((directory / "selected.json").read_text())
        settings = {"": {method: record for method, record in selected.items()
                         if methods is None or method in methods}}
    available = {method for selected in settings.values() for method in selected}
    if not available:
        raise ValueError("no calibration settings for the requested prediction")
    missing = set(methods or ()) - available
    if missing:
        raise ValueError(f"no calibrated settings for {', '.join(sorted(missing))}")
    return settings


def predict_from_run(directory, *, methods=None, knn_grid=False, output_dir=None, splits_path=None,
                     split=None, query_path=None):
    """Refit saved settings and predict on saved splits or new query rows."""
    source = splits_path
    if source is None:
        source = directory / "evaluation_splits.npz"
        if not source.exists():
            source = directory / "calibration_splits.npz"
    output = output_dir or directory / "prediction"
    settings = _prediction_settings(directory, methods, knn_grid)
    index = 0 if query_path is not None and split is None else split
    splits = load_splits(source, index=index)
    if query_path is not None:
        training = splits[0]
        if query_path.suffix != ".npy":
            raise ValueError("--queries requires a .npy file")
        queries = np.load(query_path, allow_pickle=False)
        if queries.ndim != 2 or queries.shape[1] != training.X_train.shape[1]:
            raise ValueError("query rows must have the same feature count as the training rows")
        if training.feature_mean is not None:
            queries = (queries - training.feature_mean) / training.feature_scale
        splits = [replace(training, X_eval=queries, y_eval=np.empty(0, dtype=int),
                          eval_indices=np.arange(len(queries)))]
    for group, selected in settings.items():
        manager = ExperimentManager(output / group)
        if query_path is None:
            manager.run_evaluation_tests(selected, splits,
                                         validation_replay=source.name == "calibration_splits.npz")
        else:
            manager.run_predictions(selected, splits)
    print(f"Saved predictions from {source} to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output-dir", type=Path, help="defaults to the prediction subdirectory")
    parser.add_argument("--method", choices=DETECTORS, action="append")
    parser.add_argument("--splits", type=Path, help="override the saved experiment split archive")
    parser.add_argument("--split", type=int, help="use only this zero-based split")
    parser.add_argument("--queries", type=Path, help="predict new feature rows from a .npy file")
    parser.add_argument("--knn-grid", action="store_true", help="predict for every calibrated K/kappa pair")
    args = parser.parse_args(argv)
    try:
        predict_from_run(args.run_directory, methods=args.method, knn_grid=args.knn_grid, output_dir=args.output_dir,
                         splits_path=args.splits, split=args.split, query_path=args.queries)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
