"""Glass class-holdout experiment from main_glass.m."""

from .datasets import Datasets
from .protocols import run_class_holdout


GRID = {
    "knn": {"threshold": (0.1, 1.1)},
    "lmnn": {"threshold": (0.1, 1.5)},
    "klmnn": {"kernel_width": (0.5, 1.5), "threshold": (0.1, 1.5)},
    "knfst": {"kernel_width": (0.15, 0.25), "threshold": (0.22, 0.35)},
    "kpca": {"kernel_width": (0.01, 0.6), "reduction_ratio": (0.5, 1.0)},
    "osvm": {"kernel_width": (1.2, 1.5)},
    "mcsvm": {"kernel_width": (2.5, 4.0), "threshold": (0.6, 1.0)},
}


def run(args, *, held_out_count=None):
    return run_class_holdout(args, Datasets.load_glass, GRID, extra_held_out=1, held_out_count=held_out_count)


if __name__ == "__main__":
    from .manager import main

    main("glass")
