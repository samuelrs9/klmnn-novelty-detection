"""Body Poses class-holdout experiment from main_body.m."""

from .datasets import Datasets
from .protocols import run_class_holdout


GRID = {
    "knn": {"threshold": (0.1, 1.5)},
    "lmnn": {"threshold": (0.1, 1.5)},
    "klmnn": {"kernel_width": (0.6, 2), "threshold": (0.8, 3.7)},
    "knfst": {"kernel_width": (0.2, 3.5), "threshold": (0.1, 0.7)},
    "kpca": {"kernel_width": (0.01, 0.2), "reduction_ratio": (0.5, 1.0)},
    "osvm": {"kernel_width": (0.05, 1.5)},
    "mcsvm": {"kernel_width": (1, 4), "threshold": (0.5, 1.0)},
}


def run(args, *, held_out_count=None):
    return run_class_holdout(args, Datasets.load_body_poses, GRID, held_out_count=held_out_count)


if __name__ == "__main__":
    from .manager import main

    main("body")
