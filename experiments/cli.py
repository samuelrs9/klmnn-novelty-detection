"""Run the first two Python examples with fixed parameters and a repeatable split."""

import argparse
from pathlib import Path

import numpy as np

from models import KLMNNNoveltyDetector, KNNNoveltyDetector, LMNNNoveltyDetector
from models.others import (
    KNFSTNoveltyDetector,
    KPCANoveltyDetector,
    MultiClassSVMNoveltyDetector,
    OneClassSVMNoveltyDetector,
)

from .main_iris import iris_split
from .main_sim_3 import circles_split
from .metrics_report import MetricsReport


def novelty_metrics(actual, predictions):
    report = MetricsReport.for_novelty(actual, np.asarray(predictions) == -1)
    return (float(np.nan_to_num(report.f1[1])), float(np.nan_to_num(report.mcc[1])),
            report.afr[1], report.confusion_matrix.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["iris", "circles"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iris-file", type=Path, default=Path("datasets/iris/iris.mat"))
    parser.add_argument("--held-out-class", type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.dataset == "iris":
        X_train, y_train, X_test, y_test = iris_split(args.iris_file, rng, args.held_out_class)
        kernel = {"kernel_width": 20.0}
        knfst = KNFSTNoveltyDetector(kernel_width=0.5, threshold=0.15)
        kpca = KPCANoveltyDetector(kernel_width=0.4)
        one_class_svm = OneClassSVMNoveltyDetector(kernel_width=1.2)
        multiclass_svm = MultiClassSVMNoveltyDetector(kernel_width=2.0, random_state=args.seed)
    else:
        X_train, y_train, X_test, y_test = circles_split(rng)
        kernel = {"kernel": "poly", "degree": 4}
        knfst = KNFSTNoveltyDetector(**kernel, threshold=0.05)
        kpca = KPCANoveltyDetector(**kernel)
        one_class_svm = OneClassSVMNoveltyDetector(kernel_width=0.5)
        multiclass_svm = MultiClassSVMNoveltyDetector(kernel_width=3.0, random_state=args.seed)

    settings = {"n_neighbors": 3, "min_neighbors": 2, "threshold": 1.2}
    detectors = (
        ("KNN", KNNNoveltyDetector(**settings)),
        ("LMNN", LMNNNoveltyDetector(**settings)),
        ("KLMNN", KLMNNNoveltyDetector(**settings, **kernel)),
        ("KNFST", knfst),
        ("KPCA", kpca),
        ("OSVM", one_class_svm),
        ("MCSVM", multiclass_svm),
    )
    print(f"{args.dataset} | seed {args.seed} | {len(y_train)} train | {len(y_test)} test")
    if args.dataset == "iris":
        print(f"Held-out class {args.held_out_class}")
    print("Novelty-positive metrics and confusion matrix in [[TN, FP], [FN, TP]] order")
    for name, model in detectors:
        predictions = model.fit(X_train, y_train).predict(X_test)
        f1, mcc, afr, matrix = novelty_metrics(y_test, predictions)
        print(f"{name:<5} F1={f1:.3f}  MCC={mcc:.3f}  AFR={afr:.3f}  {matrix}")


if __name__ == "__main__":
    main()
