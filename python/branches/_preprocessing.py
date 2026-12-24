"""
QuantileBinarizer: the binarization of numerical features, which Branches does not handle natively yet. Used by
BranchesClassifier, and as a scikit-learn transformer on its own.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _quantile_thresholds(column, n_quantiles):
    """The thresholds of a numerical column: its distinct quantiles 1/n, ..., (n-1)/n, below its maximum (a threshold
    at the maximum would give a constant indicator)."""
    thresholds = np.unique(np.quantile(column, np.arange(1, n_quantiles) / n_quantiles))
    return thresholds[thresholds < column.max()]


class QuantileBinarizer(TransformerMixin, BaseEstimator):
    """
    Binarizes numerical features with their quantiles, as done for Branches in the benchmarks.

    A feature with at most two distinct values becomes one indicator (the feature equals its largest value). Any other
    feature becomes one indicator x > t for every distinct threshold t among its quantiles 1/n_quantiles, ...,
    (n_quantiles - 1)/n_quantiles, computed on the training data (thresholds equal to the maximum are dropped).

    Parameters
    ----------
    n_quantiles : int, default=16
        Number of quantiles per feature: at most n_quantiles - 1 thresholds each.

    Attributes
    ----------
    thresholds_ : list of ndarray
        For each feature, its thresholds; for a feature with at most two distinct values, an array holding its
        largest value, the indicator being x == value.
    binary_ : ndarray of bool
        Whether each feature has at most two distinct values.
    """

    def __init__(self, n_quantiles=16):
        self.n_quantiles = n_quantiles

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=np.float64)
        if self.n_quantiles < 2:
            raise ValueError('n_quantiles must be at least 2.')
        self.thresholds_, binary = [], []
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            binary.append(len(values) <= 2)
            self.thresholds_.append(values[-1:] if len(values) <= 2 else _quantile_thresholds(X[:, j], self.n_quantiles))
        self.binary_ = np.array(binary)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        columns = []
        for j, (t, b) in enumerate(zip(self.thresholds_, self.binary_)):
            columns.append((X[:, j:j + 1] == t[None, :]) if b else (X[:, j:j + 1] > t[None, :]))
        return np.hstack(columns).astype(np.int8) if columns else np.zeros((X.shape[0], 0), dtype=np.int8)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = []   # The indicators are int8.
        return tags

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        names = input_features if input_features is not None else getattr(self, 'feature_names_in_', ['x%d' % j for j in range(self.n_features_in_)])
        out = []
        for name, t, b in zip(names, self.thresholds_, self.binary_):
            out.extend(('%s == %g' % (name, v) if b else '%s > %g' % (name, v)) for v in t)
        return np.array(out, dtype=object)
