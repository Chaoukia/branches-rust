"""Tests of the Python package: the optima found, the scikit-learn interface, the encoding of the features."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.utils.estimator_checks import parametrize_with_checks

from branches import Branches, BranchesClassifier, QuantileBinarizer

DATA = Path(__file__).resolve().parent.parent / 'data' / 'preprocessed'


def load(name):
    data = np.genfromtxt(DATA / (name + '.txt'), delimiter=' ', dtype=int)
    return data[:, :-1], data[:, -1]


def low_level(name, encoding, lambd, max_depth=np.inf, **options):
    """Objective and proof of the low-level interface on a dataset of data/preprocessed."""
    X, y = load(name)
    alg = Branches(np.column_stack([X, y]), encoding, max_depth)
    alg.solve(lambd, n=None, print_iter=2**62, time_limit=60, **options)
    _, splits = alg.infer()
    accuracy = float(np.mean(alg.predict(X) == y))
    return accuracy - lambd * splits, bool(alg.lattice.root.complete)


@pytest.mark.parametrize('key', ['examples', 'literals'])
@pytest.mark.parametrize('child_rule', ['gap', 'examples', 'upper', 'lower', 'lowest_lower'])
def test_low_level_monk1(key, child_rule):
    objective, proven = low_level('monk1', 'binary', 0.01, key=key, child_rule=child_rule)
    assert proven and objective == pytest.approx(0.94)


def test_low_level_forced_switch():
    # A memory limit of 50 MB forces the switch to depth-first search: the optimum is still proven.
    objective, proven = low_level('tictactoe', 'binary', 0.001, max_depth=5, memory_limit=0.05, switch_margin=0.02, threads=2)
    assert proven and objective == pytest.approx(0.912194, abs=1e-6)


def test_classifier_binary_features():
    X, y = load('monk1')
    clf = BranchesClassifier(lambd=0.01).fit(X, y)
    assert clf.encoding_ == 'binary' and clf.status_ == 'complete' and clf.proven_optimal_
    assert clf.objective_ == pytest.approx(0.94)
    assert clf.objective_ == pytest.approx(clf.score(X, y) - 0.01 * clf.n_splits_)


@pytest.mark.parametrize('categorical, encoding, objective', [('onehot', 'binary', 0.94), ('ordinal', 'ordinal', 0.9)])
def test_classifier_categorical_features(categorical, encoding, objective):
    X, y = load('monk1-o')
    clf = BranchesClassifier(lambd=0.01, categorical=categorical).fit(X, y)
    assert clf.encoding_ == encoding and clf.proven_optimal_
    assert clf.objective_ == pytest.approx(objective)


def test_classifier_matches_low_level_multiclass():
    X, y = load('zoo')
    clf = BranchesClassifier(lambd=0.005, max_depth=4).fit(X, y)
    objective, proven = low_level('zoo', 'multi', 0.005, max_depth=4)
    assert clf.encoding_ == 'multi' and clf.proven_optimal_ and proven
    assert clf.objective_ == pytest.approx(objective)


def test_string_features_and_labels():
    rows = [line.strip().split(',') for line in open(DATA.parent / 'car.data') if line.strip()]
    X = np.array([r[:-1] for r in rows], dtype=object)
    y = np.array([r[-1] for r in rows])
    clf = BranchesClassifier(lambd=0.01, max_depth=3).fit(X, y)
    assert clf.proven_optimal_ and set(clf.predict(X)) <= set(y)
    assert clf.score(X, y) - 0.01 * clf.n_splits_ == pytest.approx(clf.objective_)
    X_unseen = X[:5].copy()
    X_unseen[:, 0] = 'unseen'   # A category not seen in training.
    assert len(clf.predict(X_unseen)) == 5
    assert 'class:' in clf.export_text()


def test_numerical_features_are_binarized_with_a_warning():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    with pytest.warns(UserWarning, match='quantile discretizer'):
        clf = BranchesClassifier(lambd=0.005, max_depth=3).fit(X, y)
    assert clf.proven_optimal_ and clf.score(X, y) > 0.8
    binarized = QuantileBinarizer(16).fit(X)
    assert binarized.transform(X).shape[1] == len(clf.encoded_features_) == 45   # 15 thresholds per feature.


def test_no_warning_without_numerical_features():
    X, y = load('monk1')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        BranchesClassifier(lambd=0.01).fit(X, y)


def test_single_class():
    X, _ = load('monk1')
    clf = BranchesClassifier().fit(X, np.zeros(len(X), dtype=int))
    assert clf.n_splits_ == 0 and np.all(clf.predict(X) == 0)


def test_scikit_learn_tools():
    X, y = load('monk1')
    clf = clone(BranchesClassifier(lambd=0.01, max_depth=3))
    search = GridSearchCV(clf, {'lambd': [0.005, 0.02]}, cv=2).fit(X, y)
    assert search.best_params_['lambd'] in (0.005, 0.02)


@parametrize_with_checks([BranchesClassifier(lambd=0.01, max_depth=3, time_limit=10), QuantileBinarizer()])
def test_scikit_learn_checks(estimator, check):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # Numerical features in the checks' data are binarized with a warning.
        check(estimator)
