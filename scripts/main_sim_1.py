"""Horizontal-line novelty experiment from main_sim_1.m."""

import numpy as np

from .protocols import run_synthetic
from .synthetic_datasets import horizontal_lines


GRID = {
    "knn": {"threshold": (0.1, 1.5)},
    "lmnn": {"threshold": (0.1, 2.5)},
    "klmnn": {"kernel": "poly", "degree": (1, 5), "threshold": (0.1, 3.5)},
    "knfst": {"kernel": "poly", "degree": (1, 5), "threshold": (0.01, 0.2)},
    "kpca": {"kernel": "poly", "degree": (1, 10), "reduction_ratio": (0.1, 1.0)},
    "osvm": {"kernel_width": (1, 3)},
    "mcsvm": {"kernel_width": (5, 10), "threshold": (0.3, 1.0)},
}


def run(args):
    rng = np.random.default_rng(args.seed)
    data = horizontal_lines(rng)
    selected, _ = run_synthetic(args, data, GRID, rng)
    if args.plots:
        from .plots import decision_regions

        decision_regions(args.output_dir, data, "Horizontal lines", y_limits=(-0.5, 0.5))
    return selected


if __name__ == "__main__":
    from .manager import main

    main("lines")
