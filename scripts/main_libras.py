"""Libras class-holdout experiment from main_libras.m."""

from .datasets import Datasets
from .protocols import run_class_holdout


GRID = {
    "knn": {"threshold": (0.5, 1.5)},
    "lmnn": {"threshold": (0.5, 1.5)},
    "klmnn": {"kernel_width": (15, 20), "threshold": (0.5, 1.5)},
    "knfst": {"kernel_width": (0.2, 0.6), "threshold": (0.5, 0.8)},
    "kpca": {"kernel_width": (0.2, 1.2), "reduction_ratio": (0.8, 1.0)},
    "osvm": {"kernel_width": (0.4, 1.2)},
    "mcsvm": {"kernel_width": (0.9, 1.7), "threshold": (0.01, 0.8)},
}


def run(args, *, held_out_count=None):
    return run_class_holdout(args, Datasets.load_libras, GRID, extra_held_out=1, held_out_count=held_out_count)


if __name__ == "__main__":
    from .manager import main

    main("libras")
