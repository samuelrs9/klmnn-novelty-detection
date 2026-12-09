"""Plot decision regions for the three simulated datasets in Figure 5."""

import argparse
from pathlib import Path

import numpy as np

from .manager import DETECTORS, create_run_directory
from .metrics_report import MetricsReport
from .reporting import write_csv
from .synthetic_datasets import concentric_circles, horizontal_lines, parabolas


DATASETS = {"lines": horizontal_lines, "parabolas": parabolas, "circles": concentric_circles}

# Fixed K and kappa from the original figure scripts. The remaining settings
# maximize mean validation MCC over ten splits with seed 0 and nine grid points.
DEMO_PARAMETERS = {
    "lines": {
        "knn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 0.45},
        "lmnn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 1.6},
        "klmnn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 1.8, "kernel": "poly", "degree": 1},
        "knfst": {"kernel": "poly", "degree": 1, "threshold": 0.01},
        "osvm": {"kernel_width": 1.25},
        "mcsvm": {"kernel_width": 5.0, "threshold": 0.475},
        "kpca": {"kernel": "poly", "degree": 3, "reduction_ratio": 1.0},
    },
    "parabolas": {
        "knn": {"n_neighbors": 1, "min_neighbors": 1, "threshold": 1.0},
        "lmnn": {"n_neighbors": 1, "min_neighbors": 1, "threshold": 1.0},
        "klmnn": {"n_neighbors": 1, "min_neighbors": 1, "threshold": 3.0, "kernel": "poly", "degree": 2},
        "knfst": {"kernel": "poly", "degree": 2, "threshold": 0.001},
        "osvm": {"kernel_width": 0.8},
        "mcsvm": {"kernel_width": 4.5, "threshold": 0.3875},
        "kpca": {"kernel": "poly", "degree": 6, "reduction_ratio": 1.0},
    },
    "circles": {
        "knn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 0.505},
        "lmnn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 0.505},
        "klmnn": {"n_neighbors": 2, "min_neighbors": 1, "threshold": 1.87875, "kernel": "poly", "degree": 2},
        "knfst": {"kernel": "poly", "degree": 2, "threshold": 0.001},
        "osvm": {"kernel_width": 0.3375},
        "mcsvm": {"kernel_width": 4.875, "threshold": 0.475},
        "kpca": {"kernel": "poly", "degree": 1, "reduction_ratio": 0.5},
    },
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=DATASETS, help="show a single row (default: all three)")
    parser.add_argument("--seed", type=int, default=0, help="dataset and model seed (default: 0)")
    parser.add_argument("--positive-class", choices=("inlier", "novelty"), default="inlier",
                        help="positive class for reported metrics (default: inlier)")
    parser.add_argument("--pdf", action="store_true", help="save figure5.pdf instead of opening a window")
    parser.add_argument("--output-dir", type=Path, help="export the CSV and PDF to this directory")
    args = parser.parse_args(argv)
    try:
        from .plots import plot_demo
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("the demo requires Matplotlib. Install it with python -m pip install -e '.[plots]'")

    rows = {}
    results = []
    datasets = {args.dataset: DATASETS[args.dataset]} if args.dataset else DATASETS
    print(f"Metrics treat {args.positive_class} as positive. Confusion matrices use [[TN, FP], [FN, TP]].")
    for name, generate in datasets.items():
        data = generate(np.random.default_rng(args.seed))
        print(f"{name} | seed {args.seed} | {len(data.ytrain)} train | {len(data.ytest)} test")
        masks = {}
        for method, preset in DEMO_PARAMETERS[name].items():
            parameters = dict(preset, random_state=args.seed) if method == "mcsvm" else preset
            model = DETECTORS[method](**parameters).fit(data.xtrain, data.ytrain)
            masks[method] = np.concatenate([
                model.predict_novelty(data.xtest[start:start + 4096])
                for start in range(0, len(data.xtest), 4096)
            ])
            report = MetricsReport.for_novelty(data.ytest, masks[method])
            if args.positive_class == "inlier":
                report = MetricsReport.from_confusion_matrix(report.confusion_matrix[::-1, ::-1])
            tn, fp, fn, tp = report.confusion_matrix.ravel()
            results.append(dict(dataset=name, method=method, seed=args.seed,
                                n_train=len(data.ytrain), n_test=len(data.ytest), positive_class=args.positive_class,
                                precision=report.ppv[1], recall=report.tpr[1],
                                f1=report.f1[1], mcc=report.mcc[1], afr=report.afr[1],
                                tn=tn, fp=fp, fn=fn, tp=tp))
            print(f"  {method.upper():<5} precision={report.ppv[1]:.3f}  recall={report.tpr[1]:.3f}"
                  f"  F1={report.f1[1]:.3f}  MCC={report.mcc[1]:.3f}"
                  f"  AFR={report.afr[1]:.3f}  {report.confusion_matrix.tolist()}")
        rows[name] = (data, masks)

    directory = args.output_dir or create_run_directory("demo")
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "results.csv", results)
    print(f"Saved {directory / 'results.csv'}")
    if args.pdf or args.output_dir is not None:
        path = directory / "figure5.pdf"
        plot_demo(rows, path=path)
        print(f"Saved {path}")
    else:
        plot_demo(rows)


if __name__ == "__main__":
    main()
