"""Multiclass kernel null-space novelty detection following Bodesheim et al."""

from numbers import Real

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist
from sklearn.base import BaseEstimator
from sklearn.preprocessing import KernelCenterer
from sklearn.utils.validation import check_is_fitted

from ..utils import encode_labels, positive_integer, samples


class KNFSTNoveltyDetector(BaseEstimator):
    """Reject samples far from every class centroid in the learned null space.

    The threshold is a multiplier of the smallest positive distance between
    projected centroids. The MATLAB Gaussian branch uses Euclidean distance
    in the exponent, giving a Laplacian kernel.
    """

    def __init__(self, *, kernel="gaussian", kernel_width=1.0, degree=2,
                 threshold=1.2, novelty_label=-1):
        self.kernel = kernel
        self.kernel_width = kernel_width
        self.degree = degree
        self.threshold = threshold
        self.novelty_label = novelty_label

    def fit(self, X, y):
        X = samples(X).copy()
        classes, labels, _, novelty, dtype = encode_labels(y, len(X), self.novelty_label)
        if len(classes) < 2:
            raise ValueError("KNFST requires at least two training classes")
        if not isinstance(self.threshold, Real) or not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be a finite nonnegative number")
        if self.kernel == "poly":
            positive_integer(self.degree, "degree")
            parameter = self.degree
        elif self.kernel == "gaussian":
            if not isinstance(self.kernel_width, Real) or not 0 < self.kernel_width < np.inf:
                raise ValueError("kernel_width must be a finite positive number")
            parameter = float(self.kernel_width)
        else:
            raise ValueError("kernel must be 'gaussian' or 'poly'")

        gram = _kernel_matrix(X, X, self.kernel, parameter)
        eigenvalues, vectors = eigh(KernelCenterer().fit_transform(gram))
        positive = eigenvalues > 1e-12
        if not positive.any():
            raise ValueError("KNFST requires a training kernel with positive centered eigenvalues")
        roots = np.sqrt(eigenvalues[positive])
        basis = vectors[:, positive]
        features = basis * roots

        # In the kernel feature basis, directions with zero within-class scatter
        # map the samples from each known class to a single target point.
        means = np.stack([features[labels == i].mean(axis=0) for i in range(len(classes))])
        residuals = features - means[labels]
        eigenvalues, directions = eigh(residuals.T @ residuals)
        tolerance = len(eigenvalues) * np.finfo(float).eps * np.max(np.abs(eigenvalues))
        in_null_space = eigenvalues <= tolerance
        if not in_null_space.any():
            in_null_space[0] = True
        projection = (basis / roots) @ directions[:, in_null_space]
        projection -= projection.mean(axis=0)

        projected = gram @ projection
        centroids = np.stack([projected[labels == i].mean(axis=0) for i in range(len(classes))])
        separation = pdist(centroids)
        positive_separation = separation[separation > 0]
        if not len(positive_separation):
            raise ValueError("KNFST could not separate the projected class centroids")

        self.X_ = X
        self.classes_ = classes
        self.projection_ = projection
        self.centroids_ = centroids
        self.centroid_separation_ = float(positive_separation.min())
        self.threshold_ = self.threshold * self.centroid_separation_
        self._kernel = self.kernel
        self._kernel_parameter = parameter
        self._novelty_label = novelty
        self._prediction_dtype = dtype
        return self

    def transform(self, X):
        """Project samples into the learned kernel null space."""
        check_is_fitted(self, "projection_")
        X = samples(X)
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError(f"X must have {self.X_.shape[1]} features")
        return _kernel_matrix(X, self.X_, self._kernel, self._kernel_parameter) @ self.projection_

    def class_distances(self, X):
        """Return distances to the projected class centroids in classes_ order."""
        projected = self.transform(X)
        return cdist(projected, self.centroids_)

    def score_samples(self, X):
        """Return the distance to the nearest centroid. Larger means more novel."""
        return self.class_distances(X).min(axis=1)

    def predict_novelty(self, X):
        return self.score_samples(X) >= self.threshold_

    def predict(self, X):
        distances = self.class_distances(X)
        closest = distances.argmin(axis=1)
        predictions = self.classes_[closest].astype(self._prediction_dtype)
        predictions[distances.min(axis=1) >= self.threshold_] = self._novelty_label
        return predictions


def _kernel_matrix(X, Y, kernel, parameter):
    if kernel == "poly":
        return (X @ Y.T + 0.5) ** parameter
    return np.exp(-0.5 * (cdist(X, Y) / parameter) / parameter)
