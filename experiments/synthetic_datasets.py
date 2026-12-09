"""Training pools and independent test sets from SyntheticDatasets.m."""

from dataclasses import dataclass

import numpy as np
from scipy.io import savemat
from scipy.special import expit


@dataclass(frozen=True)
class SyntheticDataset:
    X: np.ndarray
    y: np.ndarray
    xtest: np.ndarray
    ytest: np.ndarray

    @property
    def xtrain(self):
        return self.X[self.y != -1]

    @property
    def ytrain(self):
        return self.y[self.y != -1]

    def save_mat(self, path):
        savemat(path, {"X": self.X, "y": self.y, "xtrain": self.xtrain,
                       "ytrain": self.ytrain, "xtest": self.xtest, "ytest": self.ytest},
                oned_as="column")


def horizontal_lines(rng):
    return _curves(rng, parabolic=False)


def parabolas(rng):
    return _curves(rng, parabolic=True)


def _curves(rng, *, parabolic):
    dim = 200 if parabolic else 300
    offsets = np.linspace(-1, 1, dim)
    shift = 20 if parabolic else 15
    centers = offsets[dim // 2 + np.array([-shift, 0, shift])]
    half_step = (offsets[1] - offsets[0]) / 2
    extent = 0.3 if parabolic else 0.25
    curvature = 1 if parabolic else 0

    rows, labels = [], []
    for label, (center, count) in enumerate(zip(centers, (25, 50, 25)), 1):
        x = np.linspace(-1, 1, count)
        rows.append(np.column_stack([x, curvature * x**2 + center]))
        labels.append(np.full(count, label))
    x = rng.uniform(-1, 1, 200)
    offset = rng.uniform(-extent, extent, 200)
    outside = (np.abs(offset[:, None] - centers) > half_step).all(axis=1)
    rows.append(np.column_stack([x[outside], curvature * x[outside]**2 + offset[outside]]))
    labels.append(np.full(outside.sum(), -1))

    grid_x = np.linspace(-1, 1, 500 if parabolic else dim)
    if parabolic:
        grid_x = expit(1.1 * grid_x) - 0.5
        grid_x /= grid_x.max()
    grid_x, grid_y = np.meshgrid(grid_x, offsets)
    xtest = np.column_stack([grid_x.ravel(order="F"),
                            (grid_y + curvature * grid_x**2).ravel(order="F")])
    ytest = np.full(len(xtest), -1)
    for label, center in enumerate(centers, 1):
        ytest[np.abs(grid_y.ravel(order="F") - center) < half_step] = label
    return SyntheticDataset(np.concatenate(rows), np.concatenate(labels), xtest, ytest)


def concentric_circles(rng):
    """Build the 160-ring MATLAB test grid and a separate pool for calibration."""
    grid = np.linspace(0, 0.9, 160)
    known_rings = {70: 1, 80: 2, 90: 3}
    test_points, test_labels = [], []
    for ring, radius in enumerate(grid):
        count = 8 * (ring + 1)
        test_points.append(_ring(radius, count, rng.random()))
        test_labels.append(np.full(count, known_rings.get(ring, -1)))

    radii = grid[list(known_rings)]
    counts = (25, 50, 25)
    X = [_ring(radius, count, rng.random()) for radius, count in zip(radii, counts)]
    y = np.repeat([1, 2, 3], counts)
    radius = 0.2 + 0.5 * np.sqrt(rng.random(200))
    angles = rng.uniform(-np.pi, np.pi, 200)
    outside = (np.abs(radius[:, None] - radii) > (grid[1] - grid[0]) / 2).all(axis=1)
    outliers = radius[outside, None] * np.column_stack([np.cos(angles[outside]), np.sin(angles[outside])])
    return SyntheticDataset(np.vstack([*X, outliers]), np.concatenate([y, np.full(len(outliers), -1)]),
                            np.concatenate(test_points), np.concatenate(test_labels))


def _ring(radius, count, phase):
    angles = phase + 2 * np.pi * np.arange(count) / count
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def uniform_distributions(rng, num_points, num_test, num_dim, *, repetitions=5):
    """Generate four known uniform boxes and a separate central novelty box."""
    if num_points < 4 or num_test < 1 or num_dim < 2 or repetitions < 1:
        raise ValueError("use at least four training points, two dimensions, and one test point and repetition")
    centers = np.zeros((5, num_dim))
    centers[:, :2] = [[1, 0.5], [-0.5, 1], [-1, -0.5], [0.5, -1], [0, 0]]
    classes = [1, 2, 3, 4, -1]
    count = num_points // 4
    train = rng.uniform(-0.45, 0.45, (5, count, num_dim)) + centers[:, None, :]
    test = rng.uniform(-0.45, 0.45, (5, num_test, num_dim, repetitions)) + centers[:, None, :, None]
    return SyntheticDataset(train.reshape(-1, num_dim), np.repeat(classes, count),
                            test.reshape(-1, num_dim, repetitions), np.repeat(classes, num_test))
