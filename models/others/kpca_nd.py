"""Kernel PCA novelty detection using Hoffmann's feature-space residual."""

from numbers import Real

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator
from sklearn.preprocessing import KernelCenterer
from sklearn.utils.validation import check_is_fitted

from ..utils import positive_integer, samples


class KPCANoveltyDetector(BaseEstimator):
    """Detect novelty by reconstruction error in centered kernel feature space.

    The retained components are the leading ones whose cumulative eigenvalue
    fraction stays within reduction_ratio. The largest training residual is
    the rejection threshold. Predictions are +1 for known and -1 for novel.
    """

    def __init__(self, *, kernel="gaussian", kernel_width=1.0, degree=2,
                 reduction_ratio=0.9):
        self.kernel = kernel
        self.kernel_width = kernel_width
        self.degree = degree
        self.reduction_ratio = reduction_ratio

    def fit(self, X, y=None):
        """Fit on known samples. The reconstruction model uses only X."""
        X = samples(X).copy()
        if not len(X):
            raise ValueError("KPCA requires nonempty training data")
        if not isinstance(self.reduction_ratio, Real) or not 0 < self.reduction_ratio <= 1:
            raise ValueError("reduction_ratio must be in (0, 1]")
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
        centerer = KernelCenterer().fit(gram)
        centered = centerer.transform(gram)
        eigenvalues, vectors = eigh(centered)
        eigenvalues = eigenvalues[::-1]
        if self.kernel == "gaussian":
            tolerance = 1e-6
        else:
            tolerance = len(X) * np.finfo(float).eps * max(eigenvalues[0], 0)
        keep = eigenvalues > tolerance
        if self.reduction_ratio < 1:
            total = np.maximum(eigenvalues, 0).sum()
            keep &= np.cumsum(eigenvalues) <= self.reduction_ratio * total
        retained = eigenvalues[keep]
        dual = vectors[:, ::-1][:, keep] / np.sqrt(retained)
        diagonal = _kernel_diagonal(X, self.kernel, parameter)
        errors = _reconstruction_error(gram, centered, dual, diagonal, centerer.K_fit_all_)

        self.X_ = X
        self.eigenvalues_ = retained
        self.threshold_ = float(errors.max())
        # The same point can have slightly different residuals in a batch and
        # alone. Use the training kernel scale to tolerate that round-off.
        self._error_tolerance = (
            8 * np.finfo(float).eps * max(X.shape) * np.abs(diagonal).max()
        )
        self._centerer = centerer
        self._dual = dual
        self._kernel = self.kernel
        self._kernel_parameter = parameter
        return self

    def score_samples(self, X):
        """Return squared reconstruction residuals. Larger means more novel."""
        check_is_fitted(self, "threshold_")
        X = samples(X)
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError(f"X must have {self.X_.shape[1]} features")
        if not len(X):
            return np.empty(0)
        gram = _kernel_matrix(X, self.X_, self._kernel, self._kernel_parameter)
        diagonal = _kernel_diagonal(X, self._kernel, self._kernel_parameter)
        return _reconstruction_error(
            gram, self._centerer.transform(gram), self._dual, diagonal, self._centerer.K_fit_all_
        )

    def predict_novelty(self, X, *, threshold=None):
        scores = self.score_samples(X)
        cutoff = self.threshold_ if threshold is None else threshold
        return scores > cutoff + self._error_tolerance

    def predict(self, X):
        return np.where(self.predict_novelty(X), -1, 1)


def _kernel_matrix(X, Y, kernel, parameter):
    if kernel == "poly":
        return (X @ Y.T + 1.0) ** parameter
    distances = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-0.5 * (distances / parameter) / parameter)


def _kernel_diagonal(X, kernel, parameter):
    if kernel == "poly":
        return (np.einsum("ij,ij->i", X, X) + 1.0) ** parameter
    return np.ones(len(X))


def _reconstruction_error(gram, centered, dual, diagonal, grand_mean):
    centered_diagonal = diagonal - 2 * gram.mean(axis=1) + grand_mean
    projection = centered @ dual
    return np.maximum(centered_diagonal - np.einsum("ij,ij->i", projection, projection), 0)
