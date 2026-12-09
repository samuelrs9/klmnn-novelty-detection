import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .utils import positive_integer
from .knn_nd import KNNNoveltyDetector


class LMNNNoveltyDetector(KNNNoveltyDetector):
    """Detect novelties using a linear LMNN embedding learned from known classes."""

    def __init__(self, *, n_neighbors=5, min_neighbors=2, threshold=1.2, novelty_label=-1,
                 lmnn_neighbors=3, max_iter=500):
        super().__init__(n_neighbors=n_neighbors, min_neighbors=min_neighbors,
                         threshold=threshold, novelty_label=novelty_label)
        self.lmnn_neighbors = lmnn_neighbors
        self.max_iter = max_iter

    def _new_embedding(self):
        positive_integer(self.lmnn_neighbors, "lmnn_neighbors")
        positive_integer(self.max_iter, "max_iter")
        return MetricEmbedding(self.lmnn_neighbors, self.max_iter)


class CenterScale:
    """Center each feature and divide all features by one training maximum."""

    def fit_transform(self, X):
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        self.scale_ = centered.max()
        if self.scale_ <= 0:
            raise ValueError("metric learning requires variation in the training data")
        return centered / self.scale_

    def transform(self, X):
        return (X - self.mean_) / self.scale_


class MetricEmbedding:
    def __init__(self, n_neighbors, max_iter):
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.input_scaler = CenterScale()

    def fit_transform(self, X, labels, *, progress=None):
        X = self.input_scaler.fit_transform(X)
        self.components_ = fit_lmnn(X, labels, self.n_neighbors, self.max_iter, progress=progress)
        return X @ self.components_.T

    def transform(self, X):
        return self.input_scaler.transform(X) @ self.components_.T


def fit_lmnn(X, labels, n_neighbors, max_iter, *, progress=None):
    """Fit a full-dimensional transform with the squared-hinge LMNN objective."""
    class_sizes = np.bincount(labels)
    if len(class_sizes) < 2:
        raise ValueError("LMNN requires at least two training classes")
    n_neighbors = min(n_neighbors, class_sizes.min() - 1)
    targets = np.empty((len(X), n_neighbors), dtype=np.intp)
    for c in range(len(class_sizes)):
        indices = np.flatnonzero(labels == c)
        distances = cdist(X[indices], X[indices], metric="sqeuclidean")
        np.fill_diagonal(distances, np.inf)
        targets[indices] = indices[np.argsort(distances, axis=1, kind="stable")[:, :n_neighbors]]

    initial = svd(X - X.mean(axis=0), full_matrices=len(X) < X.shape[1])[2]
    iteration = 0

    def report_iteration(intermediate_result):
        nonlocal iteration
        iteration += 1
        if iteration == 1 or iteration % 10 == 0:
            progress(f"LMNN iteration {iteration} · loss {intermediate_result.fun:.6g}")

    if progress is not None:
        progress(f"Optimizing LMNN with {n_neighbors} target neighbors per point")
    result = minimize(
        lmnn_loss_gradient,
        initial.ravel(),
        args=(X, labels, targets),
        method="L-BFGS-B",
        jac=True,
        callback=report_iteration if progress is not None else None,
        options={"maxiter": max_iter, "maxfun": max_iter, "gtol": 1e-5, "ftol": 1e-9},
    )
    if not np.isfinite(result.fun) or (not result.success and result.status != 1):
        raise RuntimeError(f"LMNN optimization failed ({result.message})")
    if progress is not None:
        progress(f"LMNN finished after {result.nit} iterations · loss {result.fun:.6g}")
    return result.x.reshape(initial.shape)


def lmnn_loss_gradient(flat_transform, X, labels, targets):
    """Return pull cost plus squared margin violations and its gradient."""
    transform = flat_transform.reshape(-1, X.shape[1])
    Z = X @ transform.T
    target_offsets = Z[:, None, :] - Z[targets]
    target_distances = np.einsum("ijk,ijk->ij", target_offsets, target_offsets)
    loss = target_distances.sum()
    gradient = np.zeros_like(Z)
    target_weights = np.empty_like(target_distances)

    # Each block compares anchors to the full training set without storing all pairs.
    block_size = max(1, (2**20) // len(X))
    for start in range(0, len(X), block_size):
        rows = slice(start, start + block_size)
        block = Z[rows]
        different_class = labels[rows, None] != labels
        margin = 1 - cdist(block, Z, metric="sqeuclidean")
        impostor_weights = np.zeros_like(margin)
        for neighbor in range(targets.shape[1]):
            violations = np.maximum(margin + target_distances[rows, neighbor, None], 0)
            violations *= different_class
            loss += np.vdot(violations, violations)
            target_weights[rows, neighbor] = violations.sum(axis=1)
            impostor_weights += violations

        gradient[rows] -= 4 * (impostor_weights.sum(axis=1)[:, None] * block - impostor_weights @ Z)
        gradient -= 4 * (impostor_weights.sum(axis=0)[:, None] * Z - impostor_weights.T @ block)

    for neighbor in range(targets.shape[1]):
        contributions = (2 + 4 * target_weights[:, neighbor, None]) * target_offsets[:, neighbor]
        gradient += contributions
        np.add.at(gradient, targets[:, neighbor], -contributions)

    return loss, (gradient.T @ X).ravel()
