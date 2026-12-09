"""Confusion matrices and one-vs-rest statistics from MetricsReport.m."""

import numpy as np


class MetricsReport:
    """Calculate class-wise metrics with ground truth on rows and predictions on columns."""

    def __init__(self, labels, confusion_matrix):
        self.labels = tuple(labels)
        self.confusion_matrix = confusion_matrix
        self.tp = np.diag(confusion_matrix).astype(float)
        self.fp = confusion_matrix.sum(axis=0) - self.tp
        self.fn = confusion_matrix.sum(axis=1) - self.tp
        self.tn = confusion_matrix.sum() - self.tp - self.fp - self.fn

        self.tpr = _divide(self.tp, self.tp + self.fn)
        self.tnr = _divide(self.tn, self.tn + self.fp)
        self.ppv = _divide(self.tp, self.tp + self.fp)
        self.npv = _divide(self.tn, self.tn + self.fn)
        self.fpr = _divide(self.fp, self.fp + self.tn)
        self.fnr = _divide(self.fn, self.tp + self.fn)
        self.fdr = _divide(self.fp, self.tp + self.fp)
        self.afr = (self.fpr + self.fnr) / 2
        self.acc = _divide(self.tp + self.tn, confusion_matrix.sum())
        self.mc = self.tpr * (1 - self.fpr)
        self.f1 = _divide(2 * self.tp, 2 * self.tp + self.fp + self.fn)
        denominator = np.sqrt((self.tp + self.fp) * (self.tp + self.fn)
                              * (self.tn + self.fp) * (self.tn + self.fn))
        self.mcc = _divide(self.tp * self.tn - self.fp * self.fn, denominator)

    @classmethod
    def from_confusion_matrix(cls, matrix, labels=None):
        matrix = np.asarray(matrix)
        if (matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all() or (matrix < 0).any()
                or np.any(matrix != np.floor(matrix))):
            raise ValueError("confusion matrix must be square with nonnegative integer counts")
        labels = tuple(range(len(matrix))) if labels is None else tuple(labels)
        if len(labels) != len(matrix) or len(set(labels)) != len(labels):
            raise ValueError("provide one distinct label per row of the confusion matrix")
        return cls(labels, matrix.astype(np.int64))

    @classmethod
    def from_labels(cls, actual, predictions, labels=None):
        actual = np.asarray(actual, dtype=object)
        predictions = np.asarray(predictions, dtype=object)
        if actual.ndim != 1 or actual.shape != predictions.shape:
            raise ValueError("actual and predictions must be label vectors with the same shape")
        if labels is None:
            observed = dict.fromkeys([*actual, *predictions])
            try:
                labels = sorted(observed)
            except TypeError:
                labels = observed
        labels = tuple(labels)
        index = {label: i for i, label in enumerate(labels)}
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        try:
            rows = [index[label] for label in actual]
            columns = [index[label] for label in predictions]
        except KeyError as error:
            raise ValueError(f"confusion labels omit observed class {error.args[0]!r}") from error
        np.add.at(matrix, (rows, columns), 1)
        return cls.from_confusion_matrix(matrix, labels)

    @classmethod
    def for_novelty(cls, actual, is_novel, novelty_label=-1):
        """Return a two-class report ordered as known, novel."""
        return cls.from_labels(np.asarray(actual, dtype=object) == novelty_label,
                               is_novel, labels=(False, True))


def _divide(numerator, denominator):
    """Preserve undefined rates as NaN so callers can report them explicitly."""
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator != 0)
