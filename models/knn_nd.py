from dataclasses import dataclass
from numbers import Real
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from .utils import encode_labels, positive_integer, samples


class NoveltyNeighbors:
    """Estimate class radii and vote among neighbors inside their class radius."""

    def __init__(self, X, labels, n_neighbors, min_neighbors, threshold):
        self.n_neighbors = n_neighbors
        self.min_neighbors = min_neighbors
        self.labels = labels
        self.tree = cKDTree(X, copy_data=True)
        self.class_trees = [cKDTree(X[labels == c]) for c in range(labels.max() + 1)]

        statistics = []
        for tree in self.class_trees:
            # The zero-distance self match occupies one position even with duplicates.
            distances, _ = tree.query(tree.data, k=[n_neighbors + 1])
            kth = distances[:, 0]
            mean = kth.mean()
            std = kth.std(ddof=1)
            q1, q3 = np.percentile(kth, [25, 75], method="hazen")
            statistics.append((mean + std, mean, np.median(kth), std, q3 - q1, kth.max()))
        keys = ("unscaled_radius", "mean", "median", "std", "iqr", "max")
        self.radius_statistics = dict(zip(keys, np.asarray(statistics).T))
        self.radii = threshold * self.radius_statistics["unscaled_radius"]

    def novelty_mask(self, X, *, radii=None, min_neighbors=None):
        radii = self.radii if radii is None else radii
        min_neighbors = self.min_neighbors if min_neighbors is None else min_neighbors
        is_novel = np.ones(len(X), dtype=bool)
        for tree, radius in zip(self.class_trees, radii):
            remaining = np.flatnonzero(is_novel)
            if not remaining.size:
                break
            distances, _ = tree.query(X[remaining], k=[min_neighbors])
            is_novel[remaining] = distances[:, 0] >= radius
        return is_novel

    def vote(self, point, radii=None):
        """Use every valid neighbor in the final batch, as in the MATLAB detector."""
        radii = self.radii if radii is None else radii
        count = self.n_neighbors
        max_radius = radii.max()
        while True:
            distances, indices = self._query(point, count)
            labels = self.labels[indices]
            valid = labels[distances < radii[labels]]
            if len(valid) >= self.n_neighbors or distances[-1] > max_radius or count == self.tree.n:
                # Encoded classes are sorted, so argmax breaks a vote tie by class order.
                return np.bincount(valid).argmax()
            count = min(count * 2, self.tree.n)

    def _query(self, point, count):
        distances, indices = self.tree.query(point, k=min(count + 1, self.tree.n))
        if count < self.tree.n and distances[count - 1] == distances[count]:
            # Resolve a tie at the batch boundary by the original training row order.
            radius = np.nextafter(distances[count], np.inf)
            indices = np.asarray(self.tree.query_ball_point(point, radius))
            distances = np.linalg.norm(self.tree.data[indices] - point, axis=1)
            order = np.lexsort((indices, distances))
            indices = indices[order]
            distances = distances[order]
        return distances[:count], indices[:count]


class _Embedding(Protocol):
    def fit_transform(self, X, labels, *, progress=None): ...

    def transform(self, X): ...


@dataclass(frozen=True)
class _FittedDetector:
    n_features: int
    classes: np.ndarray
    novelty_label: object
    prediction_dtype: np.dtype
    embedding: _Embedding | None
    neighbors: NoveltyNeighbors


class KNNNoveltyDetector:
    """Detect novelties and classify accepted samples using Euclidean distances.

    ``n_neighbors`` is the detector's K, ``min_neighbors`` is kappa, and
    ``threshold`` is the multiplier tau applied to each estimated class radius.
    """

    def __init__(self, *, n_neighbors=5, min_neighbors=2, threshold=1.2, novelty_label=-1):
        self.n_neighbors = n_neighbors
        self.min_neighbors = min_neighbors
        self.threshold = threshold
        self.novelty_label = novelty_label
        self._fitted = None

    def fit(self, X, y, *, progress=None):
        """Fit using samples from known classes, with one label per row."""
        X = samples(X)
        classes, labels, counts, novelty, dtype = encode_labels(y, len(X), self.novelty_label)

        positive_integer(self.n_neighbors, "n_neighbors")
        positive_integer(self.min_neighbors, "min_neighbors")
        if self.min_neighbors > self.n_neighbors:
            raise ValueError("min_neighbors must be at most n_neighbors")
        if not isinstance(self.threshold, Real) or not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be a finite nonnegative number")

        if counts.min() <= self.n_neighbors:
            raise ValueError("each class needs at least n_neighbors + 1 training samples")

        embedding = self._new_embedding()
        embedded = X if embedding is None else embedding.fit_transform(X, labels, progress=progress)
        neighbors = NoveltyNeighbors(embedded, labels, self.n_neighbors, self.min_neighbors, self.threshold)
        self._fitted = _FittedDetector(X.shape[1], classes, novelty, dtype, embedding, neighbors)
        return self

    @property
    def classes_(self):
        return self._require_fitted().classes.copy()

    @property
    def class_radii_(self):
        """Fitted radii, in the order returned by ``classes_``."""
        return self._require_fitted().neighbors.radii.copy()

    @property
    def class_radius_statistics_(self):
        """Unscaled radii and neighbor distance statistics in ``classes_`` order."""
        statistics = self._require_fitted().neighbors.radius_statistics
        return {name: values.copy() for name, values in statistics.items()}

    def transform(self, X):
        """Return samples in the coordinate space used for neighbor queries."""
        return _transform_samples(X, self._require_fitted())

    def predict_novelty(self, X, *, threshold=None, min_neighbors=None):
        """Return a novelty mask, optionally varying rejection settings after fitting."""
        fitted = self._require_fitted()
        radii = self._prediction_radii(fitted, threshold)
        if min_neighbors is not None:
            positive_integer(min_neighbors, "min_neighbors")
            if min_neighbors > fitted.neighbors.n_neighbors:
                raise ValueError("min_neighbors must be at most n_neighbors")
        return fitted.neighbors.novelty_mask(_transform_samples(X, fitted), radii=radii,
                                            min_neighbors=min_neighbors)

    def predict(self, X, *, threshold=None):
        """Classify samples, optionally varying the rejection threshold after fitting."""
        fitted = self._require_fitted()
        embedded = _transform_samples(X, fitted)
        radii = self._prediction_radii(fitted, threshold)
        is_novel = fitted.neighbors.novelty_mask(embedded, radii=radii)
        predictions = np.full(len(embedded), fitted.novelty_label, dtype=fitted.prediction_dtype)
        for i in np.flatnonzero(~is_novel):
            predictions[i] = fitted.classes[fitted.neighbors.vote(embedded[i], radii)]
        return predictions

    @staticmethod
    def _prediction_radii(fitted, threshold):
        if threshold is None:
            return fitted.neighbors.radii
        if not isinstance(threshold, Real) or not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be a finite nonnegative number")
        return threshold * fitted.neighbors.radius_statistics["unscaled_radius"]

    def _new_embedding(self) -> _Embedding | None:
        return None

    def _require_fitted(self):
        if self._fitted is None:
            raise ValueError("fit the detector before using its fitted state")
        return self._fitted


def _transform_samples(X, fitted):
    X = samples(X)
    if X.shape[1] != fitted.n_features:
        raise ValueError(f"X must have {fitted.n_features} features")
    return X if fitted.embedding is None else fitted.embedding.transform(X)
