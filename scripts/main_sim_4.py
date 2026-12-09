"""Training-size and dimensionality studies from main_sim_4.m."""

import csv

import numpy as np

from .protocols import run_synthetic
from .reporting import KNN_METHODS, summarize_results, write_csv
from .synthetic_datasets import uniform_distributions


SAMPLE_COUNTS = (100, 200, 300, 400, 500, 750, 1000, 1500, 2000)
DIMENSIONS = tuple(range(2, 21))

GRID = {
    "knn": {"threshold": (0.5, 1.5)},
    "lmnn": {"threshold": (0.5, 1.5)},
    "klmnn": {"kernel_width": (0.1, 2.0), "threshold": (0.5, 4.5), "reduction_ratio": 0.9},
    "knfst": {"kernel_width": (0.1, 1.5), "threshold": (0.01, 1.0)},
    "kpca": {"kernel": "poly", "degree": 1, "reduction_ratio": (0.5, 0.99)},
    "osvm": {"kernel_width": (0.1, 1.5)},
    "mcsvm": {"kernel_width": (0.1, 1.5), "threshold": (0.0, 1.5)},
}


def run_uniform(args, classifiers):
    """Evaluate the uniform-distribution condition from Table 5."""
    rng = np.random.default_rng(args.seed)
    data = uniform_distributions(rng, 1000, 10000, 10, repetitions=1)
    grid = {name: GRID[name].copy() for name in classifiers}
    for method in KNN_METHODS:
        grid[method].update(n_neighbors=3, min_neighbors=1)
    run_synthetic(args, data, grid, rng)


def _run_condition(args, size, dimension):
    output_dir = args.output_dir / f"N={size}-DIM={dimension}"
    rng = np.random.default_rng(args.seed)
    data = uniform_distributions(rng, size, args.test_points, dimension, repetitions=args.test_repetitions)
    _, rows = run_synthetic(args, data, GRID, rng, output_dir=output_dir)
    with (output_dir / "validation_summary.csv").open(newline="") as handle:
        timings = {row["method"]: float(row["calibration_seconds"]) for row in csv.DictReader(handle)}
    return [dict(summary, sample_count=size, actual_training_count=len(data.ytrain), dimension=dimension,
                 calibration_seconds=timings[summary["method"]]) for summary in summarize_results(rows)]


def run(args):
    sweeps = []
    if args.sweep in {"both", "samples"}:
        counts = args.sample_counts or SAMPLE_COUNTS
        sweeps.append(("sample_count", [(size, args.fixed_dimension) for size in counts]))
    if args.sweep in {"both", "dimensions"}:
        dimensions = args.dimensions or DIMENSIONS
        sweeps.append(("dimension", [(args.fixed_sample_count, dimension) for dimension in dimensions]))

    results = {}
    for name, conditions in sweeps:
        rows = []
        for size, dimension in dict.fromkeys(conditions):
            if (size, dimension) not in results:
                print(f"Running scaling condition N={size}, dimension={dimension}", flush=True)
                results[size, dimension] = _run_condition(args, size, dimension)
            rows.extend(results[size, dimension])
        write_csv(args.output_dir / f"{name}.csv", rows)
        if args.plots:
            from .plots import scaling_report

            scaling_report(args.output_dir / f"{name}.pdf", rows, name)


if __name__ == "__main__":
    from .manager import main

    main("scaling")
