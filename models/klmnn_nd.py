from numbers import Real

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

from .utils import positive_integer
from .lmnn_nd import CenterScale, LMNNNoveltyDetector


class KLMNNNoveltyDetector(LMNNNoveltyDetector):
    """Apply Gaussian or polynomial kernel PCA before linear metric learning."""

    def __init__(self, *, n_neighbors=5, min_neighbors=2, threshold=1.2, novelty_label=-1,
                 lmnn_neighbors=3, max_iter=500, kernel="gaussian", kernel_width=1.0,
                 degree=2, reduction_ratio=1.0):
        super().__init__(n_neighbors=n_neighbors, min_neighbors=min_neighbors,
                         threshold=threshold, novelty_label=novelty_label,
                         lmnn_neighbors=lmnn_neighbors, max_iter=max_iter)
        self.kernel = kernel
        self.kernel_width = kernel_width
        self.degree = degree
        self.reduction_ratio = reduction_ratio

    def projection_diagnostics(self):
        """Return the fitted KPCA basis, scaling, LMNN transform, and class radii."""
        fitted = self._require_fitted()
        embedding = fitted.embedding
        projection, metric = embedding.projection, embedding.metric
        diagnostics = {
            "kernel": projection.kernel,
            "kernel_width": projection.width,
            "degree": projection.degree,
            "reduction_ratio": projection.reduction_ratio,
            "input_mean": embedding.input_scaler.mean_,
            "input_scale": embedding.input_scaler.scale_,
            "kernel_training_features": projection.X_,
            "kernel_column_mean": projection.column_mean_,
            "kernel_grand_mean": projection.grand_mean_,
            "kernel_eigenvalues": projection.eigenvalues_,
            "kernel_dual": projection.dual_,
            "projected_mean": metric.input_scaler.mean_,
            "projected_scale": metric.input_scaler.scale_,
            "lmnn_transform": metric.components_,
            "classes": fitted.classes,
            "class_radii": fitted.neighbors.radii,
            **fitted.neighbors.radius_statistics,
        }
        return {name: np.array(value, copy=True) for name, value in diagnostics.items()}

    def _new_embedding(self):
        metric = super()._new_embedding()
        return _KernelMetricEmbedding(self._kernel_projection(), metric)

    def _kernel_projection(self):
        if self.kernel == "gaussian":
            if (not isinstance(self.kernel_width, Real) or not np.isfinite(self.kernel_width)
                    or self.kernel_width <= 0):
                raise ValueError("kernel_width must be a finite positive number")
            if not isinstance(self.reduction_ratio, Real) or not 0 < self.reduction_ratio <= 1:
                raise ValueError("reduction_ratio must be in (0, 1]")
        elif self.kernel == "poly":
            positive_integer(self.degree, "degree")
        else:
            raise ValueError("kernel must be 'gaussian' or 'poly'")
        return KernelProjection(self.kernel, self.kernel_width, self.degree, self.reduction_ratio)


class _KernelMetricEmbedding:
    def __init__(self, projection, metric):
        self.input_scaler = CenterScale()
        self.projection = projection
        self.metric = metric

    def fit_transform(self, X, labels, *, progress=None):
        X = self.input_scaler.fit_transform(X)
        if progress is not None:
            progress("Computing the kernel PCA projection")
        return self.metric.fit_transform(self.projection.fit_transform(X), labels, progress=progress)

    def transform(self, X):
        X = self.input_scaler.transform(X)
        return self.metric.transform(self.projection.transform(X))


class KernelProjection:
    def __init__(self, kernel, width, degree, reduction_ratio):
        self.kernel = kernel
        self.width = width
        self.degree = degree
        self.reduction_ratio = reduction_ratio

    def fit_transform(self, X):
        self.X_ = X
        gram = self._kernel_matrix(X)
        self.column_mean_ = gram.mean(axis=0)
        self.grand_mean_ = self.column_mean_.mean()
        centered = self._center(gram)
        eigenvalues, vectors = eigh(centered / len(X))
        eigenvalues = eigenvalues[::-1]
        vectors = vectors[:, ::-1]

        keep = eigenvalues > 1e-6
        if self.kernel == "gaussian" and self.reduction_ratio < 1:
            keep &= np.cumsum(eigenvalues) <= self.reduction_ratio * eigenvalues.sum()
        if not keep.any():
            raise ValueError("kernel PCA retained no components; check the kernel parameters")
        self.eigenvalues_ = eigenvalues[keep]
        self.dual_ = vectors[:, keep] / np.sqrt(len(X) * self.eigenvalues_)
        return centered @ self.dual_

    def transform(self, X):
        return self._center(self._kernel_matrix(X)) @ self.dual_

    def _kernel_matrix(self, X):
        if self.kernel == "poly":
            return (X @ self.X_.T + 0.5) ** self.degree
        return np.exp(-cdist(X, self.X_, metric="sqeuclidean") / self.width**2)

    def _center(self, gram):
        return gram - self.column_mean_ - gram.mean(axis=1, keepdims=True) + self.grand_mean_
