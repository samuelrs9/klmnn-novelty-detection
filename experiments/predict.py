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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output-dir", type=Path, help="defaults to the prediction subdirectory")
    parser.add_argument("--method", choices=DETECTORS, action="append")
    parser.add_argument("--splits", type=Path, help="override the saved experiment split archive")
    parser.add_argument("--split", type=int, help="use only this zero-based split")
    parser.add_argument("--queries", type=Path, help="predict new feature rows from a .npy file")
    parser.add_argument("--knn-grid", action="store_true", help="predict for every calibrated K/kappa pair")
    args = parser.parse_args()
    directory = args.run_directory
    source = args.splits
    if source is None:
        source = directory / "evaluation_splits.npz"
        if not source.exists():
            source = directory / "calibration_splits.npz"
    output = args.output_dir or directory / "prediction"
    try:
        settings = _prediction_settings(directory, args.method, args.knn_grid)
        index = 0 if args.queries is not None and args.split is None else args.split
        splits = load_splits(source, index=index)
        if args.queries is not None:
            training = splits[0]
            if args.queries.suffix != ".npy":
                raise ValueError("--queries requires a .npy file")
            queries = np.load(args.queries, allow_pickle=False)
            if queries.ndim != 2 or queries.shape[1] != training.X_train.shape[1]:
                raise ValueError("query rows must have the same feature count as the training rows")
            if training.feature_mean is not None:
                queries = (queries - training.feature_mean) / training.feature_scale
            splits = [replace(training, X_eval=queries, y_eval=np.empty(0, dtype=int),
                              eval_indices=np.arange(len(queries)))]
        for group, selected in settings.items():
            manager = ExperimentManager(output / group)
            if args.queries is None:
                manager.run_evaluation_tests(selected, splits,
                                             validation_replay=source.name == "calibration_splits.npz")
            else:
                manager.run_predictions(selected, splits)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved predictions from {source} to {output}")


if __name__ == "__main__":
    main()
