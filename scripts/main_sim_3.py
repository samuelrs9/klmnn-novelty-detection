"""Generate the data for the Python concentric circles experiment."""

import numpy as np


def circles_split(rng):
    grid = np.linspace(0, 0.9, 160)
    radii = grid[[70, 80, 90]]

    def circles(counts):
        points, labels = [], []
        for label, (radius, count) in enumerate(zip(radii, counts), start=1):
            angles = rng.uniform(0, 2 * np.pi) + np.arange(count) * (2 * np.pi / count)
            points.append(radius * np.column_stack((np.cos(angles), np.sin(angles))))
            labels.extend([label] * count)
        return np.concatenate(points), np.asarray(labels)

    X_train, y_train = circles([25, 50, 25])
    X_known, y_known = circles([100, 100, 100])
    novel_radii = 0.2 + 0.5 * np.sqrt(rng.random(1200))
    outside = (np.abs(novel_radii[:, None] - radii) > (grid[1] - grid[0]) / 2).all(axis=1)
    angles = rng.uniform(0, 2 * np.pi, outside.sum())
    X_novel = novel_radii[outside, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    X_test = np.vstack((X_known, X_novel))
    y_test = np.concatenate((y_known, np.full(len(X_novel), -1)))
    return X_train, y_train, X_test, y_test
