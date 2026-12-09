import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import OneClassSVM

from models.others import (
    KNFSTNoveltyDetector,
    KPCANoveltyDetector,
    MultiClassSVMNoveltyDetector,
    OneClassSVMNoveltyDetector,
)


class KernelNoveltyTests(unittest.TestCase):
    def test_knfst_collapses_each_class_and_preserves_labels(self):
        X = [[-2, -0.1], [-2, 0.1], [2, -0.1], [2, 0.1]]
        model = KNFSTNoveltyDetector(kernel="poly", degree=1, threshold=0.2)
        model.fit(X, ["left", "left", "right", "right"])

        assert_allclose(model.score_samples(X), 0, atol=1e-12)
        assert_allclose(model.threshold_, 0.8)
        queries = [[-2, 0], [2, 0], [0, 0]]
        assert_array_equal(model.predict(queries), np.array(["left", "right", -1], dtype=object))
        assert_array_equal(model.predict_novelty(queries), [False, False, True])
        self.assertEqual(len(model.predict(np.empty((0, 2)))), 0)

    def test_knfst_gaussian_branch_uses_unsquared_distance(self):
        model = KNFSTNoveltyDetector(kernel_width=1, threshold=0).fit([[0], [3]], [2, 7])
        expected = np.sqrt(2 - 2 * np.exp(-1.5))
        assert_allclose(model.centroid_separation_, expected)
        assert_array_equal(model.predict([[0], [3]]), [-1, -1])

    def test_kpca_residual_and_maximum_training_threshold(self):
        X = [[-2, 0], [2, 0], [0, -1], [0, 1]]
        model = KPCANoveltyDetector(kernel="poly", degree=1, reduction_ratio=0.85).fit(X)

        assert_allclose(model.eigenvalues_, [8])
        assert_allclose(model.threshold_, 1)
        queries = [[0, 1], [0, 2], [2, 0]]
        assert_allclose(model.score_samples(queries), [1, 4, 0], atol=1e-12)
        assert_array_equal(model.predict(queries), [1, -1, 1])

    def test_kpca_gaussian_residual_with_no_retained_components(self):
        model = KPCANoveltyDetector(kernel_width=1, reduction_ratio=0.9).fit([[-1], [1]])
        self.assertEqual(len(model.eigenvalues_), 0)
        assert_allclose(model.threshold_, (1 - np.exp(-2)) / 2)
        assert_array_equal(model.predict([[1], [10]]), [1, -1])

    def test_kpca_roundoff_at_threshold_is_independent_of_query_batch(self):
        X = np.random.default_rng(7).normal(size=(12, 3))
        model = KPCANoveltyDetector(kernel="poly", reduction_ratio=1).fit(X)
        assert_array_equal(model.predict(X), np.ones(len(X)))
        single_predictions = np.concatenate([model.predict([row]) for row in X])
        assert_array_equal(single_predictions, np.ones(len(X)))


class SVMNoveltyTests(unittest.TestCase):
    def test_one_class_svm_matches_two_scikit_learn_models(self):
        X = np.array([[-2.2], [-2], [-1.8], [1.8], [2], [2.2]])
        queries = np.array([[-2], [2], [20]])
        model = OneClassSVMNoveltyDetector(kernel_width=0.5).fit(X, [4, 4, 4, 9, 9, 9])
        expected = np.column_stack([
            OneClassSVM(gamma=0.25, nu=0.5).fit(group).decision_function(queries)
            for group in (X[:3], X[3:])
        ])
        assert_allclose(model.class_scores(queries), expected)
        assert_array_equal(model.predict(queries), [4, 9, -1])

    def test_multiclass_svm_uses_step_posteriors_when_separable(self):
        X = [[-2.1], [-2], [-1.9], [1.9], [2], [2.1]]
        model = MultiClassSVMNoveltyDetector(kernel_width=0.5, threshold=0.9)
        model.fit(X, [4, 4, 4, 9, 9, 9])
        queries = [[-2], [2], [0]]
        assert_array_equal(model.class_scores(queries), [[1, 0], [0, 1], [0.5, 0.5]])
        assert_array_equal(model.predict(queries), [4, 9, -1])

    def test_multiclass_svm_calibrates_overlapping_class_scores(self):
        X = np.tile([[-1], [0], [1]], (3, 1))
        model = MultiClassSVMNoveltyDetector(threshold=0.8)
        model.fit(X, np.repeat([2, 5, 8], 3))
        self.assertTrue(all(isinstance(item, CalibratedClassifierCV) for item in model.models_))
        scores = model.class_scores(X[:3])
        self.assertEqual(scores.shape, (3, 3))
        self.assertTrue(np.all((0 <= scores) & (scores <= 1)))
        assert_array_equal(model.predict(X[:3]), [-1, -1, -1])
