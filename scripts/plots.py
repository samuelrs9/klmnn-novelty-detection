"""Create PDF figures from Python experiment data and scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .manager import DETECTORS, load_splits
from .reporting import METRICS, read_metric_rows


_COLORS = {-1: "#aaaaaa", 1: "#356eb3", 2: "#ce5034", 3: "#1c8a6a"}
_PARAMETER_LABELS = {"n_neighbors": "K", "min_neighbors": "kappa"}


def plot_demo(rows, *, path=None):
    """Draw the training data and seven decision regions in one row per dataset."""
    views = {
        "lines": ("Horizontal lines", (-1.05, 1.05), (-0.5, 0.5)),
        "parabolas": ("Parabolas", (-1.05, 1.05), (-0.3, 1.28)),
        "circles": ("Concentric circles", (-0.85, 0.85), (-0.64, 0.64)),
    }
    methods = {"knn": "KNN", "lmnn": "LMNN", "klmnn": "KLMNN", "knfst": "KNFST",
               "osvm": "OSVM", "mcsvm": "MCSVM", "kpca": "KPCANOV"}
    known_color = "0.55"
    size = (15.5, 1.5 * len(rows) + 0.9)
    if path is None:
        from matplotlib import pyplot as plt

        fig = plt.figure(figsize=size)
    else:
        fig = Figure(figsize=size)
    axes = fig.subplots(len(rows), 1 + len(methods), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=1 - 0.36 / fig.get_figheight(),
                        bottom=0.5 / fig.get_figheight(), wspace=0.08, hspace=0.14)
    for ax, title in zip(axes[0], ("Training data", *methods.values())):
        ax.set_title(title, fontsize=11)

    for panels, (name, (data, masks)) in zip(axes, rows.items()):
        label, xlim, ylim = views[name]
        for ax in panels:
            ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
            if name == "circles":
                ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_color("0.72")
        training = panels[0]
        training.set_ylabel(label, fontsize=10)
        for cls, marker, color, size in ((1, "o", _COLORS[1], 10), (2, "s", _COLORS[2], 9),
                                         (3, "X", "#222222", 22)):
            training.scatter(*data.xtrain[data.ytrain == cls].T, color=color,
                             marker=marker, s=size, linewidths=0, label=f"Class {cls}")
        for ax, method in zip(panels[1:], methods):
            ax.scatter(*data.xtest[~masks[method]].T, marker="s", s=0.9,
                       color=known_color, linewidths=0, rasterized=True)

    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.extend([Patch(facecolor=known_color, label="Accepted as known"),
                    Patch(facecolor="white", edgecolor="0.65", label="Rejected as novel")])
    fig.legend(handles=handles, loc="lower center", ncols=len(handles), frameon=False)
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=200)


def decision_regions(output_dir, dataset, title, *, y_limits, equal_aspect=False):
    """Plot each detector's saved predictions on the independent test grid."""
    with np.load(output_dir / "predictions.npz") as saved:
        for key in saved.files:
            method = key.removesuffix("_0")
            fig = Figure(figsize=(6.4, 4.8), layout="constrained")
            axes = fig.subplots()
            prediction = saved[key]
            for label in np.unique(prediction):
                color = "#356eb3" if method == "kpca" and label > 0 else _COLORS[label]
                name = "Novelty" if label == -1 else "Known" if method == "kpca" else f"Class {label}"
                axes.scatter(*dataset.xtest[prediction == label].T, s=2, color=color,
                             label=name, linewidths=0, rasterized=True)
            axes.scatter(*dataset.xtrain.T, s=16, c=[_COLORS[label] for label in dataset.ytrain],
                         edgecolors="black", linewidths=0.4)
            axes.set(xlabel="x", ylabel="y", xlim=(-1, 1), ylim=y_limits, title=f"{title} · {method.upper()}")
            if equal_aspect:
                axes.set_aspect("equal")
            axes.legend(loc="best")
            fig.savefig(output_dir / f"decision_regions_{method}.pdf")


def plot_classes(path, X, y, *, features=(0, 1)):
    """Plot labeled samples in two or three chosen feature dimensions."""
    X, y = np.asarray(X), np.asarray(y)
    if (X.ndim != 2 or y.shape != (len(X),) or len(features) not in (2, 3)
            or len(set(features)) != len(features) or any(i < 0 or i >= X.shape[1] for i in features)):
        raise ValueError("provide labeled rows and two or three distinct zero-based feature indices")
    fig = Figure(figsize=(6.4, 4.8), layout="constrained")
    axes = fig.add_subplot(projection="3d" if len(features) == 3 else None)
    for label in np.unique(y):
        axes.scatter(*X[y == label][:, features].T, s=16, rasterized=True,
                     marker="*" if label == -1 else "o", color=_COLORS.get(label),
                     label="Novelty" if label == -1 else f"Class {label}")
    axes.set(xlabel=f"Feature {features[0]}", ylabel=f"Feature {features[1]}")
    if len(features) == 3:
        axes.set_zlabel(f"Feature {features[2]}")
    axes.legend(loc="best")
    fig.savefig(path)


def _calibration_points(method_rows, best, parameters, metric):
    fixed = {key: value for key, value in best.items() if key not in parameters}
    scores = {}
    for settings, row in method_rows:
        if {key: value for key, value in settings.items() if key not in parameters} != fixed:
            continue
        values = tuple(settings.get(key) for key in parameters)
        if all(isinstance(value, (float, int)) and not isinstance(value, bool) for value in values):
            scores.setdefault(values, []).append(row[metric])
    for values, repeated in scores.items():
        finite = np.asarray(repeated)[np.isfinite(repeated)]
        scores[values] = float(np.mean(finite)) if len(finite) else np.nan
    return scores


def calibration_plots(directory, rows, selected, *, metric="mcc", parameters=()):
    """Plot validation averages across a slice through each method's selected settings."""
    paths = []
    for method, record in selected.items():
        trials = [(json.loads(row["parameters"]), row) for row in rows if row["method"] == method]
        best = record["parameters"]
        axes_data = []
        parameter_groups = [parameters] if parameters else [(key,) for key in best]
        for keys in parameter_groups:
            points = _calibration_points(trials, best, keys, metric)
            if points:
                axes_data.append((keys, points))
        if not axes_data:
            if parameters:
                raise ValueError(f"no calibration points for {method} with {', '.join(parameters)}")
            continue
        if not parameters:
            varied = [(keys, points) for keys, points in axes_data if len(points) > 1]
            axes_data = varied or axes_data[:1]
        fig = Figure(figsize=(6.4, 2.8 * len(axes_data)), layout="constrained")
        fig.suptitle(f"{method.upper()} validation · mean {metric.upper()}")
        for axes, (keys, points) in zip(fig.subplots(len(axes_data), squeeze=False).flat, axes_data):
            labels = [_PARAMETER_LABELS.get(key, key.replace("_", " ")) for key in keys]
            if len(keys) == 1:
                values = sorted(points)
                axes.plot([value[0] for value in values], [points[value] for value in values], marker="o")
                if keys[0] in best:
                    axes.axvline(best[keys[0]], color="0.6", linestyle="--")
                axes.set(xlabel=labels[0], ylabel=metric.upper())
                axes.grid(alpha=0.2)
            else:
                x, y = [sorted({value[i] for value in points}) for i in (0, 1)]
                scores = [[points.get((vx, vy), np.nan) for vx in x] for vy in y]
                image = axes.pcolormesh(x, y, scores, shading="nearest")
                fig.colorbar(image, ax=axes, label=metric.upper())
                axes.set(xlabel=labels[0], ylabel=labels[1])
            if not np.isfinite(list(points.values())).any():
                axes.text(0.5, 0.5, "Metric undefined", ha="center", transform=axes.transAxes)
        path = directory / f"calibration_{method}_{metric}.pdf"
        fig.savefig(path)
        paths.append(path)
    return paths


def metric_boxplots(path, rows, methods, *, metrics=("mcc", "afr"), title):
    """Compare per-split scores for each method on the same study."""
    fig = Figure(figsize=(6.4, 2.8 * len(metrics)), layout="constrained")
    fig.suptitle(title)
    for axes, metric in zip(fig.subplots(len(metrics), squeeze=False).flat, metrics):
        groups = [[row[metric] for row in rows if row["method"] == method and np.isfinite(row[metric])]
                  for method in methods]
        positions = [i for i, group in enumerate(groups, start=1) if group]
        if positions:
            axes.boxplot([groups[i - 1] for i in positions], positions=positions, manage_ticks=False)
        else:
            axes.text(0.5, 0.5, "Metric undefined", ha="center", transform=axes.transAxes)
        axes.set_xticks(range(1, len(methods) + 1), [method.upper() for method in methods])
        axes.set(xlim=(0.5, len(methods) + 0.5), ylabel=metric.upper())
        axes.grid(axis="y", alpha=0.2)
    fig.savefig(path)


def scaling_report(path, rows, axis):
    """Plot test MCC, test prediction time, and hyperparameter calibration time."""
    panels = (("mean_mcc", "Test MCC"), ("mean_predict_seconds", "Test prediction time (s)"),
              ("calibration_seconds", "Calibration time (s)"))
    fig = Figure(figsize=(11, 3.5), layout="constrained")
    methods = dict.fromkeys(row["method"] for row in rows)
    for axes, (value, label) in zip(fig.subplots(1, 3), panels):
        for method in methods:
            points = sorted((row for row in rows if row["method"] == method), key=lambda row: row[axis])
            axes.plot([row[axis] for row in points], [row[value] for row in points],
                      marker="o", label=method.upper())
        axes.set(xlabel="Training sample count" if axis == "sample_count" else "Feature dimensions", ylabel=label)
        axes.grid(alpha=0.2)
    fig.axes[0].legend(loc="best", fontsize="small")
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("classes", "calibration", "boxplot"))
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output-dir", type=Path, help="defaults to the plots subdirectory")
    parser.add_argument("--source", choices=("calibration", "evaluation"),
                        help="which saved splits or scores to use for classes or box plots")
    parser.add_argument("--split", type=int, default=0, help="which zero-based split to plot for classes")
    parser.add_argument("--partition", choices=("train", "eval"), default="train")
    parser.add_argument("--features", type=int, nargs="+", default=(0, 1), help="zero-based feature indices")
    parser.add_argument("--method", choices=DETECTORS, action="append")
    parser.add_argument("--metric", choices=METRICS)
    parser.add_argument("--parameter", nargs="+", default=(), help="one or two calibration parameters")
    args = parser.parse_args()
    if len(args.parameter) > 2 or len(set(args.parameter)) != len(args.parameter):
        parser.error("--parameter takes one or two distinct names")
    directory = args.run_directory
    output = args.output_dir or directory / "plots"
    extension = "_splits.npz" if args.kind == "classes" else ".csv"
    source = args.source or ("evaluation" if (directory / f"evaluation{extension}").exists() else "calibration")
    try:
        output.mkdir(parents=True, exist_ok=True)
        if args.kind == "classes":
            split, = load_splits(directory / f"{source}_splits.npz", index=args.split)
            path = output / f"classes_{source}_{args.partition}_{args.split}.pdf"
            plot_classes(path, getattr(split, f"X_{args.partition}"), getattr(split, f"y_{args.partition}"),
                         features=args.features)
        elif args.kind == "calibration":
            selected = json.loads((directory / "selected.json").read_text())
            methods = dict.fromkeys(args.method or selected)
            paths = calibration_plots(output, read_metric_rows(directory / "calibration.csv"),
                                      {method: selected[method] for method in methods},
                                      metric=args.metric or "mcc", parameters=tuple(args.parameter))
            if not paths:
                raise ValueError("no numeric calibration parameters found")
        else:
            rows = read_metric_rows(directory / f"{source}.csv")
            if source == "calibration":
                selected = json.loads((directory / "selected.json").read_text())
                rows = [row for row in rows if json.loads(row["parameters"]) == selected[row["method"]]["parameters"]]
            available = dict.fromkeys(row["method"] for row in rows)
            methods = dict.fromkeys(args.method or available)
            if not methods or not methods.keys() <= available.keys():
                raise ValueError(f"no {source} scores for the requested methods")
            metrics = (args.metric,) if args.metric is not None else ("mcc", "afr")
            validation = source == "calibration" or rows[0].get("source") == "validation_replay"
            title = "Selected settings · validation scores" if validation else "Test scores"
            metric_boxplots(output / f"boxplot_{source}_{'_'.join(metrics)}.pdf",
                            rows, methods, metrics=metrics, title=title)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved plots to {output}")


if __name__ == "__main__":
    main()
