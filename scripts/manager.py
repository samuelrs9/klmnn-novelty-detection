"""Run calibration and test experiments with the seven Python detectors."""

import argparse
import json
import sys
from dataclasses import MISSING, dataclass, fields
from datetime import UTC, datetime
from importlib import import_module
from importlib.util import find_spec
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import ParameterGrid

from models import KLMNNNoveltyDetector, KNNNoveltyDetector, LMNNNoveltyDetector
from models.others import (
    KNFSTNoveltyDetector,
    KPCANoveltyDetector,
    MultiClassSVMNoveltyDetector,
    OneClassSVMNoveltyDetector,
)

from .datasets import Datasets
from .metrics_report import MetricsReport
from .reporting import KNN_METHODS, ranking_mcc, save_knn_grid, summarize_results, write_class_scores, write_csv
from .simple_split import data_train_test, mark_novelty, select_classes, train_test_indices
from .synthetic_datasets import concentric_circles


DETECTORS = {
    "knn": KNNNoveltyDetector,
    "lmnn": LMNNNoveltyDetector,
    "klmnn": KLMNNNoveltyDetector,
    "knfst": KNFSTNoveltyDetector,
    "kpca": KPCANoveltyDetector,
    "osvm": OneClassSVMNoveltyDetector,
    "mcsvm": MultiClassSVMNoveltyDetector,
}

STUDIES = {
    "glass": ".main_glass",
    "libras": ".main_libras",
    "body": ".main_body",
    "lines": ".main_sim_1",
    "parabolas": ".main_sim_2",
    "scaling": ".main_sim_4",
}


PAPER_HOLDOUT = {"glass": 3, "body": 9, "libras": 5}
PAPER_STUDIES = ("lines", "parabolas", "circles", "iris", *PAPER_HOLDOUT, "uniform")
MULTICLASS_METHODS = (*KNN_METHODS, "knfst", "mcsvm")


@dataclass(frozen=True)
class ExperimentSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_eval: np.ndarray
    y_eval: np.ndarray
    train_indices: np.ndarray
    eval_indices: np.ndarray
    feature_mean: np.ndarray | None = None
    feature_scale: float | None = None

    @classmethod
    def from_pool(cls, X, y, training_ratio, held_out, rng):
        train_idx, eval_idx = train_test_indices(y, training_ratio, held_out, rng)
        X_train, X_eval, y_train, y_eval = data_train_test(train_idx, eval_idx, X, y)
        return cls(X_train, y_train, X_eval, mark_novelty(y_eval, np.unique(y_train)), train_idx, eval_idx)


def load_splits(path, *, index=None):
    """Read the experiment split arrays saved by the manager."""
    with np.load(path, allow_pickle=False) as arrays:
        indices = sorted(int(name.removeprefix("X_train_")) for name in arrays if name.startswith("X_train_"))
        if not indices or (index is not None and index not in indices):
            raise ValueError(f"no matching splits in {path}")
        if index is not None:
            indices = [index]
        splits = []
        for i in indices:
            values = {}
            for field in fields(ExperimentSplit):
                key = f"{field.name}_{i}"
                if field.default is MISSING or key in arrays:
                    values[field.name] = arrays[key]
            splits.append(ExperimentSplit(**values))
        return splits


class ExperimentManager:
    """Select configurations by mean validation MCC and evaluate them on supplied test sets."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

    def run_experiments(self, grids, splits):
        """Evaluate every parameter combination on the same calibration splits."""
        splits = _validated_splits(splits)
        if not grids:
            raise ValueError("provide at least one detector grid")
        rows, selected, summaries = [], {}, []
        for method, grid in grids.items():
            started = perf_counter()
            candidates, groups = _calibration_plan(method, grid)
            if not candidates:
                raise ValueError(f"empty parameter grid for {method}")
            for fit_group, (fit_options, trials) in enumerate(groups.values()):
                for index, split in enumerate(splits):
                    model, row = _fit(method, fit_options, split, index, "")
                    masks = _novelty_masks(method, model, split.X_eval, [options for _, options in trials])
                    for (candidate, _), mask in zip(trials, masks):
                        metrics = _binary_metrics(MetricsReport.for_novelty(split.y_eval, mask))
                        candidate["rows"].append(dict(row, parameters=candidate["json"],
                                                      fit_group=fit_group, **metrics))

            for candidate in candidates:
                rows.extend(candidate["rows"])
                candidate["summary"] = summarize_results(candidate["rows"])[0]
            best = max(candidates, key=lambda candidate: ranking_mcc(candidate["summary"]["mean_mcc"]))
            summary = best["summary"]
            selected[method] = {"parameters": best["parameters"], "validation_mcc": summary["mean_mcc"]}
            summaries.append(dict(summary, parameters=best["json"], calibration_seconds=perf_counter() - started))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        _save_splits(self.output_dir / "calibration_splits.npz", splits)
        write_csv(self.output_dir / "calibration.csv", rows)
        write_csv(self.output_dir / "validation_summary.csv", summaries)
        (self.output_dir / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
        save_knn_grid(self.output_dir, rows)
        return selected

    def run_evaluation_tests(self, selected, splits, *, validation_replay=False):
        """Refit selected settings and save predictions and metrics for the test sets."""
        splits = _validated_splits(splits)
        rows, predictions = [], {}
        for method, index, row, y_pred in self._predict(selected, splits):
            split = splits[index]
            if validation_replay:
                row["source"] = "validation_replay"
            row.update(_binary_metrics(MetricsReport.for_novelty(split.y_eval, y_pred == -1)))
            row["class_labels"], row["class_confusion"] = "", ""
            if method != "kpca":
                report = MetricsReport.from_labels(split.y_eval, y_pred)
                row["class_labels"] = json.dumps(report.labels)
                row["class_confusion"] = json.dumps(report.confusion_matrix.tolist())
            rows.append(row)
            predictions[f"{method}_{index}"] = y_pred
        _save_splits(self.output_dir / "evaluation_splits.npz", splits)
        write_csv(self.output_dir / "evaluation.csv", rows)
        summary_name = "validation_replay_summary.csv" if validation_replay else "test_summary.csv"
        write_csv(self.output_dir / summary_name, summarize_results(rows))
        np.savez_compressed(self.output_dir / "predictions.npz", **predictions)
        return rows

    def run_predictions(self, selected, splits):
        """Refit selected settings and save labels for queries with no ground truth."""
        splits = _validated_splits(splits)
        rows, predictions = [], {}
        for method, index, row, y_pred in self._predict(selected, splits):
            rows.append(row)
            predictions[f"{method}_{index}"] = y_pred
        write_csv(self.output_dir / "prediction_timing.csv", rows)
        np.savez_compressed(self.output_dir / "predictions.npz", **predictions)
        return predictions

    def _predict(self, selected, splits):
        if not selected:
            raise ValueError("provide at least one selected detector")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for method, record in selected.items():
            parameters = record["parameters"]
            parameters_json = json.dumps(parameters, sort_keys=True)
            for index, split in enumerate(splits):
                model, row = _fit(method, parameters, split, index, parameters_json)
                started = perf_counter()
                y_pred = np.concatenate([model.predict(split.X_eval[start:start + 4096])
                                         for start in range(0, len(split.X_eval), 4096)])
                row["predict_seconds"] = perf_counter() - started
                if method == "klmnn":
                    np.savez_compressed(self.output_dir / f"klmnn_diagnostics_{index}.npz",
                                        **model.projection_diagnostics())
                yield method, index, row, y_pred


def _fit(method, parameters, split, index, parameters_json):
    model = DETECTORS[method](**parameters)
    started = perf_counter()
    model.fit(split.X_train, split.y_train)
    return model, {"method": method, "split": index, "parameters": parameters_json,
                   "fit_seconds": perf_counter() - started}


def _validated_splits(splits):
    splits = tuple(splits)
    if not splits or any(not len(split.X_train) or not len(split.X_eval) for split in splits):
        raise ValueError("provide at least one nonempty training and evaluation split")
    return splits


def _binary_metrics(report):
    metrics = {name: getattr(report, name)[1] for name in ("tpr", "tnr", "fpr", "fnr", "afr", "f1", "mcc")}
    metrics["f1_inlier"] = report.f1[0]
    counts = {name: int(getattr(report, name)[1]) for name in ("tn", "fp", "fn", "tp")}
    return dict(metrics, **counts)


def _save_splits(path, splits):
    arrays = {}
    for index, split in enumerate(splits):
        for field in fields(ExperimentSplit):
            value = getattr(split, field.name)
            if value is not None:
                arrays[f"{field.name}_{index}"] = value
    np.savez_compressed(path, **arrays)


def _calibration_plan(method, grid):
    candidates, groups = [], {}
    core = method in KNN_METHODS
    for parameters in ParameterGrid(grid):
        parameters = {key: value.item() if isinstance(value, np.generic) else value
                      for key, value in parameters.items()}
        candidate = {"parameters": parameters, "json": json.dumps(parameters, sort_keys=True), "rows": []}
        candidates.append(candidate)
        fit_options = parameters.copy()
        rejection = {}
        if core or method in {"knfst", "mcsvm"}:
            if "threshold" in fit_options:
                threshold = fit_options.pop("threshold")
                if not isinstance(threshold, Real) or not 0 <= threshold < np.inf:
                    raise ValueError("threshold must be a finite nonnegative number")
                rejection["threshold"] = threshold
        if core and "min_neighbors" in fit_options:
            rejection["min_neighbors"] = fit_options["min_neighbors"]
            fit_options["min_neighbors"] = 1
        key = json.dumps(fit_options, sort_keys=True)
        _, trials = groups.setdefault(key, (fit_options, []))
        trials.append((candidate, rejection))
    return candidates, groups


def _novelty_masks(method, model, X, settings):
    if method == "knfst":
        scores = model.score_samples(X)
        for options in settings:
            threshold = options.get("threshold", model.threshold) * model.centroid_separation_
            yield scores >= threshold
    elif method == "mcsvm":
        scores = model.score_samples(X)
        for options in settings:
            yield scores < options.get("threshold", model.threshold_)
    else:
        for options in settings:
            yield model.predict_novelty(X, **options)


def _grids(dataset, points, max_neighbors, seed):
    def values(low, high):
        return np.linspace(low, high, points).tolist()

    if dataset == "iris":
        knn_thresholds, lmnn_thresholds, klmnn_thresholds = (0.5, 2), (0.5, 2.5), (0.5, 2.5)
        kernel = ["gaussian"]
        klmnn = {"kernel_width": values(20, 70)}
        knfst = {"kernel_width": values(0.2, 0.8), "threshold": values(0.01, 0.3)}
        kpca = {"kernel_width": values(0.1, 0.8), "reduction_ratio": values(0.7, 1)}
        osvm_width, mcsvm_width, mcsvm_threshold = (1.2, 1.9), (2, 3.5), (0.6, 1)
    else:
        knn_thresholds, lmnn_thresholds, klmnn_thresholds = (0.01, 1), (0.01, 1), (0.01, 3)
        kernel = ["poly"]
        degrees = np.unique(np.rint(np.linspace(1, 5, min(points, 5))).astype(int)).tolist()
        klmnn = {"degree": degrees}
        knfst = {"degree": degrees, "threshold": values(0.001, 0.1)}
        kpca = {"degree": degrees, "reduction_ratio": values(0.5, 1)}
        osvm_width, mcsvm_width, mcsvm_threshold = (0.1, 2), (3, 6), (0.3, 1)

    neighbors = [{"n_neighbors": [k], "min_neighbors": list(range(1, k + 1))}
                 for k in range(1, max_neighbors + 1)]
    return {
        "knn": [dict(config, threshold=values(*knn_thresholds)) for config in neighbors],
        "lmnn": [dict(config, threshold=values(*lmnn_thresholds)) for config in neighbors],
        "klmnn": [dict(config, kernel=kernel, threshold=values(*klmnn_thresholds), **klmnn)
                  for config in neighbors],
        "knfst": dict(knfst, kernel=kernel),
        "kpca": dict(kpca, kernel=kernel),
        "osvm": {"kernel_width": values(*osvm_width)},
        "mcsvm": {"kernel_width": values(*mcsvm_width), "threshold": values(*mcsvm_threshold),
                  "random_state": [seed]},
    }


def create_run_directory(dataset):
    while True:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = Path("scripts") / f"runs-{dataset}-{timestamp}"
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue


def main(dataset=None, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    paper = dataset is None and len(argv) > 0 and argv[0] == "paper"
    parser = argparse.ArgumentParser(
        description="Run the studies behind Tables 1–6." if paper else __doc__,
        epilog=None if paper or dataset else "Use 'paper [study]' to run all or one of the paper studies.",
    )
    parser.add_argument("--grid-points", type=int, default=50 if paper else 3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    if paper:
        parser.prog += " paper"
        parser.add_argument("study", choices=("all", *PAPER_STUDIES), nargs="?", default="all")
        parser.set_defaults(seed=0, max_neighbors=5, method=None, plots=False, iris_file=None)
        args = parser.parse_args(argv[1:])
        if min(args.grid_points, args.repetitions) < 1:
            parser.error("--grid-points and --repetitions must be positive")
        studies = PAPER_STUDIES if args.study == "all" else (args.study,)
        for study in studies:
            args.dataset = study
            args.output_dir = create_run_directory(study)
            _run_study(args, paper=True)
        return

    if dataset is None:
        parser.add_argument("dataset", choices=["iris", "circles", *STUDIES])
    else:
        parser.set_defaults(dataset=dataset)
    parser.add_argument("--output-dir", type=Path,
                        help="defaults to scripts/runs-<experiment>-<UTC timestamp>")
    parser.add_argument("--max-neighbors", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=DETECTORS, action="append")
    parser.add_argument("--iris-file", type=Path)
    parser.add_argument("--plots", action="store_true", help="save PDF figures for the synthetic studies")
    parser.add_argument("--sweep", choices=["both", "samples", "dimensions"], default="both")
    parser.add_argument("--sample-counts", type=int, nargs="+")
    parser.add_argument("--dimensions", type=int, nargs="+")
    parser.add_argument("--fixed-dimension", type=int, default=10)
    parser.add_argument("--fixed-sample-count", type=int, default=800)
    parser.add_argument("--test-points", type=int, default=10_000, help="scaling test points per class")
    parser.add_argument("--test-repetitions", type=int, default=5)
    args = parser.parse_args(argv)
    if min(args.repetitions, args.grid_points, args.max_neighbors) < 1:
        parser.error("--repetitions, --grid-points, and --max-neighbors must be positive")
    if args.plots:
        if args.dataset not in {"lines", "parabolas", "circles", "scaling"}:
            parser.error("--plots applies to lines, parabolas, circles, and scaling")
        if find_spec("matplotlib") is None:
            parser.error("--plots requires Matplotlib, available with pip install -e '.[plots]'")
    if args.dataset == "scaling":
        if min(args.test_points, args.test_repetitions) < 1:
            parser.error("--test-points and --test-repetitions must be positive")
        active_dimensions = [] if args.sweep == "samples" else args.dimensions or []
        if args.sweep != "dimensions":
            active_dimensions = [args.fixed_dimension, *active_dimensions]
        if any(dimension < 2 for dimension in active_dimensions):
            parser.error("the scaling study needs at least two dimensions")
        active_sizes = [] if args.sweep == "dimensions" else args.sample_counts or []
        if args.sweep != "samples":
            active_sizes = [args.fixed_sample_count, *active_sizes]
        methods = args.method or DETECTORS
        minimum = 12 if set(methods) & {"knn", "lmnn", "klmnn", "mcsvm"} else 8
        if any(size < minimum for size in active_sizes):
            parser.error(f"the selected methods need at least {minimum} requested training samples per condition")
    if args.output_dir is None:
        args.output_dir = create_run_directory(args.dataset)
    _run_study(args)


def _run_study(args, *, paper=False):
    if args.dataset == "uniform":
        from .main_sim_4 import run_uniform

        run_uniform(args, MULTICLASS_METHODS)
        write_class_scores(args.output_dir, MULTICLASS_METHODS)
    elif args.dataset in STUDIES:
        study = import_module(STUDIES[args.dataset], __package__)
        if paper and args.dataset in PAPER_HOLDOUT:
            study.run(args, held_out_count=PAPER_HOLDOUT[args.dataset])
        else:
            study.run(args)
        if paper and args.dataset == "parabolas":
            from .predict import predict_from_run

            predict_from_run(args.output_dir, knn_grid=True)
    else:
        _run_iris_or_circles(args, paper=paper)
    print(f"Saved {args.dataset} experiment results to {args.output_dir}", flush=True)


def _run_iris_or_circles(args, *, paper):
    rng = np.random.default_rng(args.seed)
    grids = _grids(args.dataset, args.grid_points, args.max_neighbors, args.seed)
    if args.method:
        grids = {method: grids[method] for method in args.method}
    manager = ExperimentManager(args.output_dir)
    if args.dataset == "iris":
        X, y = Datasets(args.datasets_dir).load_iris(args.iris_file)
        splits = [ExperimentSplit.from_pool(X, y, 0.8, select_classes(y, 1, rng)[1], rng)
                  for _ in range(args.repetitions)]
        selected = manager.run_experiments(grids, splits)
        if paper:
            directory = args.output_dir / "prediction"
            classifiers = {name: selected[name] for name in MULTICLASS_METHODS}
            ExperimentManager(directory).run_evaluation_tests(classifiers, splits, validation_replay=True)
            write_class_scores(directory, MULTICLASS_METHODS)
    else:
        data = concentric_circles(rng)
        splits = [ExperimentSplit.from_pool(data.X, data.y, 0.7, [-1], rng)
                  for _ in range(args.repetitions)]
        selected = manager.run_experiments(grids, splits)
        test = ExperimentSplit(data.xtrain, data.ytrain, data.xtest, data.ytest,
                               np.flatnonzero(data.y != -1), np.arange(len(data.ytest)))
        manager.run_evaluation_tests(selected, [test])
        if args.plots:
            from .plots import decision_regions

            decision_regions(args.output_dir, data, "Concentric circles", y_limits=(-1, 1), equal_aspect=True)


if __name__ == "__main__":
    main()
