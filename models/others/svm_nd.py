"""Per-class SVM novelty detectors built on scikit-learn."""

from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import SVC, OneClassSVM
from sklearn.utils.validation import check_is_fitted

from ..utils import encode_labels, positive_integer, samples


class _SVMNoveltyDetector(BaseEstimator):
    def _set_fitted(self, models, classes, novelty, dtype, n_features, threshold):
        self.models_ = models
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.threshold_ = threshold
        self._novelty_label = novelty
        self._prediction_dtype = dtype

    def class_scores(self, X):
        """Return one column per known class in classes_ order."""
        check_is_fitted(self, "models_")
        X = samples(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} features")
        if not len(X):
            return np.empty((0, len(self.classes_)))
        return np.column_stack([self._score(model, X) for model in self.models_])

    def score_samples(self, X):
        """Return the highest class score. Smaller means more novel."""
        return self.class_scores(X).max(axis=1)

    def predict_novelty(self, X):
        return self.score_samples(X) < self.threshold_

    def predict(self, X):
        scores = self.class_scores(X)
        winners = scores.argmax(axis=1)
        predictions = self.classes_[winners].astype(self._prediction_dtype)
        predictions[scores.max(axis=1) < self.threshold_] = self._novelty_label
        return predictions


class OneClassSVMNoveltyDetector(_SVMNoveltyDetector):
    """Fit one OneClassSVM per known class and reject a negative best score."""

    def __init__(self, *, kernel="gaussian", kernel_width=1.0, degree=2,
                 nu=0.5, novelty_label=-1):
        self.kernel = kernel
        self.kernel_width = kernel_width
        self.degree = degree
        self.nu = nu
        self.novelty_label = novelty_label

    def fit(self, X, y, *, progress=None):
        X = samples(X)
        classes, labels, _, novelty, dtype = encode_labels(y, len(X), self.novelty_label)
        options = _svm_kernel(self.kernel, self.kernel_width, self.degree)
        models = []
        for i in range(len(classes)):
            if progress is not None:
                progress(f"Fitting one-class SVM {i + 1} of {len(classes)}")
            models.append(OneClassSVM(nu=self.nu, **options).fit(X[labels == i]))
        self._set_fitted(models, classes, novelty, dtype, X.shape[1], threshold=0)
        return self

    @staticmethod
    def _score(model, X):
        return model.decision_function(X)


class MultiClassSVMNoveltyDetector(_SVMNoveltyDetector):
    """Reject when every independent one-vs-rest class probability is too low."""

    def __init__(self, *, kernel="gaussian", kernel_width=1.0, degree=2,
                 threshold=0.6, C=1.0, calibration_cv=10, random_state=0,
                 novelty_label=-1):
        self.kernel = kernel
        self.kernel_width = kernel_width
        self.degree = degree
        self.threshold = threshold
        self.C = C
        self.calibration_cv = calibration_cv
        self.random_state = random_state
        self.novelty_label = novelty_label

    def fit(self, X, y, *, progress=None):
        X = samples(X)
        classes, labels, counts, novelty, dtype = encode_labels(y, len(X), self.novelty_label)
        if len(classes) < 2 or counts.min() < 2:
            raise ValueError("multiclass SVM calibration requires at least two samples in each of two or more classes")
        if not isinstance(self.threshold, Real) or not 0 <= self.threshold < np.inf:
            raise ValueError("threshold must be a finite nonnegative number")
        positive_integer(self.calibration_cv, "calibration_cv")
        if self.calibration_cv < 2:
            raise ValueError("calibration_cv must be at least 2")
        options = _svm_kernel(self.kernel, self.kernel_width, self.degree)
        cv = StratifiedKFold(
            n_splits=min(self.calibration_cv, int(counts.min())), shuffle=True,
            random_state=self.random_state,
        )
        models = []
        for i in range(len(classes)):
            if progress is not None:
                progress(f"Fitting and calibrating SVM {i + 1} of {len(classes)}")
            models.append(_calibrate(SVC(C=self.C, **options), X, labels == i, cv))
        self._set_fitted(models, classes, novelty, dtype, X.shape[1], threshold=self.threshold)
        return self

    @staticmethod
    def _score(model, X):
        return model.predict_proba(X)[:, 1]


def _svm_kernel(kernel, width, degree):
    if kernel == "poly":
        positive_integer(degree, "degree")
        return {"kernel": "poly", "degree": degree, "gamma": 1.0, "coef0": 1.0}
    if kernel == "gaussian":
        if not isinstance(width, Real) or not 0 < width < np.inf:
            raise ValueError("kernel_width must be a finite positive number")
        # The MATLAB wrapper passes 1/(2*width**2) as KernelScale, which
        # divides the features before evaluating exp(-squared_distance).
        with np.errstate(over="ignore", under="ignore"):
            gamma = (2 * np.float64(width) ** 2) ** 2
        if not 0 < gamma < np.inf:
            raise ValueError("kernel_width produces an unrepresentable RBF gamma")
        return {"kernel": "rbf", "gamma": float(gamma)}
    raise ValueError("kernel must be 'gaussian' or 'poly'")


def _calibrate(estimator, X, positive, cv):
    # Reuse the same folds when the scores overlap and need sigmoid calibration.
    splits = list(cv.split(X, positive))
    scores = cross_val_predict(estimator, X, positive, cv=splits, method="decision_function")
    lower, upper = scores[~positive].max(), scores[positive].min()
    if lower < upper:
        return _StepPosterior(estimator.fit(X, positive), lower, upper, positive.mean())
    return CalibratedClassifierCV(estimator, method="sigmoid", cv=splits, ensemble=False).fit(X, positive)


class _StepPosterior:
    """Posterior for separable out-of-fold scores, as in fitSVMPosterior."""

    def __init__(self, estimator, lower, upper, prior):
        self.estimator = estimator
        self.lower = lower
        self.upper = upper
        self.prior = prior

    def predict_proba(self, X):
        scores = self.estimator.decision_function(X)
        positive = np.select([scores <= self.lower, scores >= self.upper], [0.0, 1.0], default=self.prior)
        return np.column_stack((1 - positive, positive))
