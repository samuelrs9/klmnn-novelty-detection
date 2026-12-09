"""Parabola novelty experiment from main_sim_2.m."""

import numpy as np

from .protocols import run_synthetic
from .synthetic_datasets import parabolas


GRID = {
    "knn": {"threshold": (0.01, 1.0)},
    "lmnn": {"threshold": (0.01, 1.0)},
    "klmnn": {"kernel": "poly", "degree": (1, 5), "threshold": (0.1, 3)},
    "knfst": {"kernel": "poly", "degree": (1, 5), "threshold": (0.001, 0.2)},
    "kpca": {"kernel": "poly", "degree": (5, 10), "reduction_ratio": (0.9, 1.0)},
    "osvm": {"kernel_width": (0.8, 2)},
    "mcsvm": {"kernel_width": (3, 6), "threshold": (0.3, 1.0)},
}


def run(args):
    rng = np.random.default_rng(args.seed)
    data = parabolas(rng)
    selected, _ = run_synthetic(args, data, GRID, rng)
    if args.plots:
        from .plots import decision_regions

        decision_regions(args.output_dir, data, "Parabolas", y_limits=(-0.3, 1.2))
    return selected


if __name__ == "__main__":
    from .manager import main

    main("parabolas")
