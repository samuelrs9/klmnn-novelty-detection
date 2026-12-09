import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import check_grad

from models import KLMNNNoveltyDetector, KNNNoveltyDetector, LMNNNoveltyDetector
from models.klmnn_nd import KernelProjection
from models.knn_nd import NoveltyNeighbors
from models.lmnn_nd import lmnn_loss_gradient


class NoveltyDetectorTests(unittest.TestCase):
    def test_class_radii_and_strict_boundary_with_duplicate_samples(self):
        X = [[0], [0], [3], [10], [11], [12]]
        y = [2, 2, 2, 8, 8, 8]
        model = KNNNoveltyDetector(n_neighbors=1, min_neighbors=1, threshold=1).fit(X, y)
        radius = 1 + np.sqrt(3)
        assert_allclose(model.class_radii_, [radius, 1])
        queries = [[0], [-radius], [10], [13]]
        assert_array_equal(model.predict_novelty(queries), [False, True, False, True])
        assert_array_equal(model.predict(queries), [2, -1, 8, -1])

    def test_expanded_vote_counts_all_valid_neighbors_from_final_batch(self):
        X = np.array([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6],
                      [5], [6], [7], [8], [9], [10]])
        labels = np.array([0, 0, 2, 1, 1, 1, 0, 0, 1, 2, 2, 2])
        neighbors = NoveltyNeighbors(X, labels, n_neighbors=3, min_neighbors=1, threshold=1)
        neighbors.radii[:] = [1, 1, 0.25]
        self.assertEqual(neighbors.vote(np.array([0])), 1)

    def test_vote_breaks_equal_class_counts_using_sorted_labels(self):
        model = KNNNoveltyDetector(n_neighbors=2, min_neighbors=1, threshold=2)
        X = [[-1], [-4], [-5], [1], [4], [5]]
        model.fit(X, [22, 22, 22, 11, 11, 11])
        assert_array_equal(model.predict([[0]]), [11])

    def test_prediction_threshold_applies_to_rejection_and_class_vote(self):
        model = KNNNoveltyDetector(n_neighbors=1, min_neighbors=1, threshold=0.3)
        model.fit([[0], [1], [10], [11]], [1, 1, 2, 2])
        queries = [[0.6], [9.4], [5]]
        assert_array_equal(model.predict(queries, threshold=0.8), [1, 2, -1])
        assert_array_equal(model.predict(queries), [-1, -1, -1])

    def test_label_mapping_and_small_classes(self):
        model = KNNNoveltyDetector(n_neighbors=1, min_neighbors=1)
        model.fit([[0], [1], [10], [11]], ["a", "a", "b", "b"])
        assert_array_equal(model.predict([[0], [10], [20]]), np.array(["a", "b", -1], dtype=object))
        with self.assertRaisesRegex(ValueError, "n_neighbors \\+ 1"):
            model.fit([[0], [1]], [1, 2])
        with self.assertRaisesRegex(ValueError, "reserved"):
            model.fit([[0], [1]], [-1, -1])
        assert_array_equal(model.predict([[10]]), ["b"])

    def test_metric_estimators_transform_and_predict(self):
        X = np.array([[0, 0], [0, 0.1], [0.1, 0], [0.1, 0.1],
                      [5, 5], [5, 5.1], [5.1, 5], [5.1, 5.1]])
        y = [1, 1, 1, 1, 4, 4, 4, 4]
        models = (LMNNNoveltyDetector(n_neighbors=2),
                  KLMNNNoveltyDetector(n_neighbors=2, kernel="poly"),
                  KLMNNNoveltyDetector(n_neighbors=2, kernel_width=2))
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.fit(X, y)
                assert_allclose(model.transform(X[:2]), model.transform(X)[:2], atol=1e-12)
                assert_array_equal(model.predict([X[0], X[-1], [2.5, 2.5]]), [1, 4, -1])
                self.assertEqual(model.predict(np.empty((0, 2))).size, 0)


class EmbeddingTests(unittest.TestCase):
    def test_gaussian_kernel_projection_matches_centered_gram(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        projection = KernelProjection("gaussian", 2.0, 2, 1.0)
        Z = projection.fit_transform(X)
        p, q = np.exp(-0.25), np.exp(-0.5)
        gram = np.array([[1, p, p, q], [p, 1, q, p], [p, q, 1, p], [q, p, p, 1]])
        assert_allclose(Z @ Z.T, gram - gram.mean(), atol=1e-12)
        assert_allclose(projection.transform(X), Z, atol=1e-12)

    def test_lmnn_gradient_matches_finite_differences(self):
        X = np.array([[0, 0], [0, 0.1], [0.1, 0.3], [0.2, 0.4], [0.3, 0], [0.3, 0.1]])
        labels = np.array([0, 0, 1, 1, 2, 2])
        targets = np.array([[1], [0], [3], [2], [5], [4]])
        transform = np.array([1, -0.2, 0.7, 2])

        def loss(flat):
            return lmnn_loss_gradient(flat, X, labels, targets)[0]

        def gradient(flat):
            return lmnn_loss_gradient(flat, X, labels, targets)[1]

        self.assertLess(check_grad(loss, gradient, transform), 2e-6)
