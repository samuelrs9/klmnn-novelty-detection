"""Summarize calibration and test scores, including the K/kappa grid."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from models import KNNNoveltyDetector


KNN_METHODS = ("knn", "lmnn", "klmnn")
METRICS = ("tpr", "tnr", "fpr", "fnr", "afr", "f1", "f1_inlier", "mcc")
_MEASUREMENTS = (*METRICS, "fit_seconds", "predict_seconds")


def ranking_mcc(value):
    return -np.inf if value is None else value


def summarize_results(rows):
    """Average the finite per-split metrics and timings for each method."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    summaries = []
    for method, group in grouped.items():
        summary = {"method": method, "splits": len(group)}
        for metric in _MEASUREMENTS:
            if metric not in group[0]:
                continue
            values = [row[metric] for row in group if np.isfinite(row[metric])]
            summary[f"mean_{metric}"] = float(np.mean(values)) if values else None
        summaries.append(summary)
    return summaries


def read_metric_rows(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for metric in _MEASUREMENTS:
            if metric in row:
                row[metric] = float(row[metric] or "nan")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_class_scores(directory, methods):
    """Pool predictions across splits and report scores for the trained class labels."""
    with np.load(directory / "evaluation_splits.npz") as splits, np.load(directory / "predictions.npz") as saved:
        indices = sorted(int(key.removeprefix("y_eval_")) for key in splits if key.startswith("y_eval_"))
        actual = np.concatenate([splits[f"y_eval_{i}"] for i in indices])
        labels = np.unique(actual[actual != -1])
        rows = []
        for method in methods:
            predicted = np.concatenate([saved[f"{method}_{i}"] for i in indices])
            report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
            for label in [*map(str, labels), "macro avg", "weighted avg"]:
                rows.append({"method": method, "class": label, **report[label]})
    write_csv(directory / "class_scores.csv", rows)


def knn_grid_results(calibration_rows):
    """Return the settings with the highest mean validation MCC for each K/kappa pair."""
    groups = {}
    for row in calibration_rows:
        if row["method"] in KNN_METHODS:
            groups.setdefault((row["method"], row["parameters"]), []).append(row)
    defaults = KNNNoveltyDetector()
    best = {}
    for index, ((method, parameters_json), rows) in enumerate(groups.items()):
        parameters = json.loads(parameters_json)
        k = parameters.get("n_neighbors", defaults.n_neighbors)
        kappa = parameters.get("min_neighbors", defaults.min_neighbors)
        key = method, k, kappa
        summary = summarize_results(rows)[0]
        _, record = best.get(key, (None, None))
        if record is None or ranking_mcc(summary["mean_mcc"]) > ranking_mcc(record["mean_mcc"]):
            best[key] = index, dict(summary, n_neighbors=k, min_neighbors=kappa, parameters=parameters_json)
    return [row for _, row in sorted(best.values())]


def save_knn_grid(directory, calibration_rows):
    """Write per-pair metrics and the overall best settings for each neighbor method."""
    rows = knn_grid_results(calibration_rows)
    if not rows:
        return False
    best = {}
    for row in rows:
        method = row["method"]
        if method not in best or ranking_mcc(row["mean_mcc"]) > ranking_mcc(best[method]["validation_mcc"]):
            best[method] = {"n_neighbors": row["n_neighbors"], "min_neighbors": row["min_neighbors"],
                            "parameters": json.loads(row["parameters"]), "validation_mcc": row["mean_mcc"]}
    write_csv(directory / "knn_grid_summary.csv", rows)
    (directory / "knn_best.json").write_text(json.dumps(best, indent=2) + "\n")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    try:
        saved = save_knn_grid(args.run_directory, read_metric_rows(args.run_directory / "calibration.csv"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not saved:
        parser.error("the calibration contains no KNN, LMNN, or KLMNN results")
    print(f"Saved K/kappa reports to {args.run_directory}")


if __name__ == "__main__":
    main()
