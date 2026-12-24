"""
BranchesClassifier, the scikit-learn interface of Branches.

BranchesClassifier encodes the features for the search, runs it (class Branches of the low-level interface) and keeps
the Decision Tree it returns:

- binary features (at most two distinct values) are used as they are;
- categorical features (non-numeric values, or integers with at most `max_categories` distinct values, unless
  `categorical_features` says otherwise) are one-hot encoded, and the search uses binary splits (hybrid Branches), or,
  with categorical='ordinal', kept as categories for multiway splits (the classic search of Branches);
- numerical features are not handled natively by Branches yet: they are binarized with a quantile discretizer
  (QuantileBinarizer), with a warning.
"""

import io
import warnings
from contextlib import nullcontext, redirect_stdout

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._preprocessing import _quantile_thresholds
from ._search import Branches


def _fmt(v):
    """A category or threshold as text: integers without a decimal point."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return '%g' % v if isinstance(v, (float, np.floating)) else str(v)


class BranchesClassifier(ClassifierMixin, BaseEstimator):
    """
    Optimal sparse decision tree found by Branches: the tree maximising accuracy - lambd * (number of splits) on the
    training data, with a depth limit, proven optimal unless a time limit stops the search first.

    Parameters
    ----------
    lambd : float, default=0.01
        Penalty per split, in ]0, 1[.
    max_depth : int or None, default=None
        Maximum depth of the tree (leaves at depth at most max_depth); None for no limit.
    time_limit : float, default=300
        Time limit of the search, in seconds. A search stopped by it returns the best tree found.
    memory_limit : float or None, default=None
        Memory limit in GB. With binary splits and dfs_switch, the search switches to depth-first search at
        memory_limit - switch_margin; otherwise it stops at the limit and returns the best tree found.
    threads : int, default=0
        Threads of the depth-first search after the switch (binary splits), or of the batch search (multiway splits);
        0 for as many as cores.
    categorical : {'onehot', 'ordinal'}, default='onehot'
        'onehot': categorical features are one-hot encoded and the search uses binary splits (hybrid Branches).
        'ordinal': they are kept as categories and the search uses multiway splits (the classic search).
    categorical_features : array-like of int or bool, 'auto', or None, default='auto'
        Which features are categorical: indices, or a boolean mask; 'auto' takes the non-numeric features and the
        integer features with at most max_categories distinct values; None for none. The other features with more
        than two distinct values are numerical.
    max_categories : int, default=10
        See categorical_features='auto'.
    n_quantiles : int, default=16
        Numerical features are binarized with their quantiles (QuantileBinarizer(n_quantiles)), with a warning:
        Branches does not handle them natively yet.
    key, child_rule, dfs_switch, switch_margin, memo, greedy
        Options of the search with binary splits; see Branches.solve.
    verbose : bool, default=False
        Print the progress of the search.

    Attributes
    ----------
    classes_ : ndarray
        The class labels.
    status_ : str
        How the search ended: 'complete' (the tree is proven optimal), 'timeout', 'memory', 'incomplete' or
        'interrupted'.
    proven_optimal_ : bool
        Whether the search proved the optimality of the tree.
    objective_ : float
        Training accuracy - lambd * splits of the tree.
    n_splits_, n_leaves_, depth_ : int
        Size of the tree.
    n_iterations_ : int
        Iterations of the search.
    encoded_features_ : list of str
        Descriptions of the features given to the search (after encoding), indexed as in the tree.
    """

    def __init__(self, lambd=0.01, max_depth=None, time_limit=300, memory_limit=None, threads=0, categorical='onehot', categorical_features='auto',
                 max_categories=10, n_quantiles=16, key='examples', child_rule='gap', dfs_switch=True, switch_margin=2, memo=1, greedy=True, verbose=False):
        self.lambd = lambd
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.memory_limit = memory_limit
        self.threads = threads
        self.categorical = categorical
        self.categorical_features = categorical_features
        self.max_categories = max_categories
        self.n_quantiles = n_quantiles
        self.key = key
        self.child_rule = child_rule
        self.dfs_switch = dfs_switch
        self.switch_margin = switch_margin
        self.memo = memo
        self.greedy = greedy
        self.verbose = verbose

    # Encoding of the features.

    @staticmethod
    def _columns(X, numeric=None):
        """The features as columns: floats for the numeric ones, strings for the others (categories). With `numeric`
        None, a feature is numeric if all its values convert to floats."""
        columns, kinds = [], []
        for j in range(X.shape[1]):
            if numeric is None or numeric[j]:
                try:
                    col = X[:, j].astype(np.float64)
                    if not np.all(np.isfinite(col)):
                        raise ValueError('Input contains NaN or infinity (feature %d).' % j)
                    columns.append(col)
                    kinds.append(True)
                    continue
                except (TypeError, ValueError) as e:
                    if numeric is not None or 'NaN' in str(e):
                        raise
            columns.append(X[:, j].astype(str))
            kinds.append(False)
        return columns, kinds

    def _kinds(self, columns, numeric):
        """The kind of each feature: 'binary', 'categorical' or 'numerical'."""
        n = len(columns)
        if isinstance(self.categorical_features, str):
            if self.categorical_features != 'auto':
                raise ValueError("categorical_features must be 'auto', None, indices or a boolean mask.")
            categorical = np.array([not numeric[j] or (bool(np.all(columns[j] == np.round(columns[j]))) and len(np.unique(columns[j])) <= self.max_categories)
                                    for j in range(n)], dtype=bool)
        elif self.categorical_features is None:
            categorical = np.zeros(n, dtype=bool)
        else:
            mask = np.asarray(self.categorical_features)
            if mask.dtype == bool:
                if mask.shape != (n,):
                    raise ValueError('categorical_features as a boolean mask must have one value per feature.')
                categorical = mask.copy()
            else:
                categorical = np.zeros(n, dtype=bool)
                categorical[mask.astype(int)] = True
        kinds = []
        for j in range(n):
            if not numeric[j] and not categorical[j]:
                raise ValueError('Feature %d is not numeric: declare it categorical.' % j)
            if len(np.unique(columns[j])) <= 2:
                kinds.append('binary')
            else:
                kinds.append('categorical' if categorical[j] else 'numerical')
        return kinds

    def _encode(self, X):
        """The encoded data for the search: binary columns ('onehot') or category codes ('ordinal')."""
        features, _ = self._columns(X, self._numeric_)
        columns = []
        for col, kind, values in zip(features, self._kinds_, self._values_):
            if kind == 'binary':
                columns.append((col == values[-1]).astype(np.int64)[:, None])
            elif kind == 'numerical':
                columns.append((col[:, None] > values[None, :]).astype(np.int64))
            elif self.categorical == 'onehot':
                columns.append((col[:, None] == values[None, :]).astype(np.int64))
            else:   # Category codes 0..k-1; an unseen category gets -1, which belongs to no child.
                codes = np.full(len(col), -1, dtype=np.int64)
                for c, v in enumerate(values):
                    codes[col == v] = c
                columns.append(codes[:, None])
        return np.hstack(columns) if columns else np.zeros((X.shape[0], 0), dtype=np.int64)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True   # Non-numeric features are categorical.
        tags.input_tags.categorical = True
        return tags

    def _feature_names(self):
        return list(getattr(self, 'feature_names_in_', ['x%d' % j for j in range(self.n_features_in_)]))

    # Fitting and prediction.

    def fit(self, X, y):
        if self.categorical not in ('onehot', 'ordinal'):
            raise ValueError("categorical must be 'onehot' or 'ordinal'.")
        if not 0 < self.lambd < 1:
            raise ValueError('lambd must be in ]0, 1[.')
        X, y = validate_data(self, X, y, dtype=None)
        check_classification_targets(y)
        self._label_encoder = LabelEncoder().fit(y)
        self.classes_ = self._label_encoder.classes_
        codes = self._label_encoder.transform(y).astype(np.int64)

        features, self._numeric_ = self._columns(X)
        self._kinds_ = self._kinds(features, self._numeric_)
        names = self._feature_names()
        self._values_, self.encoded_features_, self._source_ = [], [], []   # _source_: the feature of each encoded feature.
        numerical = []
        for j, kind in enumerate(self._kinds_):
            if kind == 'numerical':
                values = _quantile_thresholds(features[j], self.n_quantiles)
                self.encoded_features_.extend('%s > %s' % (names[j], _fmt(t)) for t in values)
                self._source_.extend([j] * len(values))
                numerical.append(names[j])
            else:
                values = np.unique(features[j])
                if kind == 'binary':
                    self.encoded_features_.append('%s == %s' % (names[j], _fmt(values[-1])))
                    self._source_.append(j)
                elif self.categorical == 'onehot':
                    self.encoded_features_.extend('%s == %s' % (names[j], _fmt(v)) for v in values)
                    self._source_.extend([j] * len(values))
                else:
                    if len(values) > 64:
                        raise ValueError('Feature %s has %d categories: at most 64 are supported with categorical=\'ordinal\'.' % (names[j], len(values)))
                    self.encoded_features_.append(names[j])
                    self._source_.append(j)
            self._values_.append(values)
        if numerical:
            listed = ', '.join(map(str, numerical[:5])) + (', ...' if len(numerical) > 5 else '')
            warnings.warn('Branches does not handle numerical features natively yet: %d feature%s (%s) %s binarized with a quantile discretizer '
                          '(QuantileBinarizer, %d quantiles per feature). Pass binary or categorical features, or set categorical_features, to avoid this.'
                          % (len(numerical), 's' if len(numerical) > 1 else '', listed, 'were' if len(numerical) > 1 else 'was', self.n_quantiles),
                          UserWarning, stacklevel=2)

        Xe = self._encode(X)
        if self.categorical == 'ordinal' and any(k == 'categorical' for k in self._kinds_):
            encoding = 'ordinal'
        else:
            encoding = 'binary' if len(self.classes_) == 2 else 'multi'
        self.encoding_ = encoding
        if len(self.classes_) == 1 or Xe.shape[1] == 0:
            self._set_leaf(codes)
            return self

        data = np.column_stack([Xe, codes])
        alg = Branches(data, encoding, np.inf if self.max_depth is None else self.max_depth)
        out = None if self.verbose else io.StringIO()
        with redirect_stdout(out) if out is not None else nullcontext():
            n_iterations = alg.solve(self.lambd, n=None, print_iter=10000 if self.verbose else 2**62, time_limit=self.time_limit, memory_limit=self.memory_limit,
                                     threads=self.threads, key=self.key, child_rule=self.child_rule, dfs_switch=self.dfs_switch, switch_margin=self.switch_margin,
                                     memo=self.memo, greedy=self.greedy)
        self.status_ = alg.status
        self.proven_optimal_ = bool(alg.lattice.root.complete)
        self.n_iterations_ = int(n_iterations)
        self._set_tree(alg.search.tree())
        alg.reinitialise()   # Releases the search graph; the tree is kept above.
        self.objective_ = float(np.mean(self._predict_codes(Xe) == codes) - self.lambd * self.n_splits_)
        return self

    def _set_leaf(self, codes):
        self._set_tree([(-1, [], int(np.bincount(codes).argmax()), 0)])
        self.status_, self.proven_optimal_, self.n_iterations_ = 'complete', True, 0
        self.objective_ = float(np.mean(codes == self.tree_value_[0]))

    def _set_tree(self, nodes):
        """Keeps the tree as arrays: feature (-1 for a leaf), children (padded with -1), predicted class code, depth."""
        width = max([len(c) for _, c, _, _ in nodes] + [1])
        self.tree_feature_ = np.array([a for a, _, _, _ in nodes], dtype=np.int64)
        self.tree_children_ = np.full((len(nodes), width), -1, dtype=np.int64)
        for i, (_, children, _, _) in enumerate(nodes):
            self.tree_children_[i, :len(children)] = children
        self.tree_value_ = np.array([p for _, _, p, _ in nodes], dtype=np.int64)
        leaves = self.tree_feature_ < 0
        self.n_leaves_ = int(leaves.sum())
        self.n_splits_ = int(len(nodes) - self.n_leaves_)
        self.depth_ = int(max(d for (_, _, _, d), leaf in zip(nodes, leaves) if leaf))

    def _predict_codes(self, Xe):
        n = Xe.shape[0]
        node = np.zeros(n, dtype=np.int64)
        active = self.tree_feature_[node] >= 0
        while active.any():
            rows = np.nonzero(active)[0]
            f = self.tree_feature_[node[rows]]
            v = Xe[rows, f]
            if self.encoding_ != 'ordinal':
                v = (v == 1).astype(np.int64)   # As the search: value 1 to the right child, any other to the left.
            ok = (v >= 0) & (v < self.tree_children_.shape[1])
            nxt = np.full(len(rows), -1, dtype=np.int64)
            nxt[ok] = self.tree_children_[node[rows[ok]], v[ok]]
            moved = nxt >= 0   # A category not seen in training stops at the current node.
            node[rows[moved]] = nxt[moved]
            active[rows[~moved]] = False
            active[rows[moved]] = self.tree_feature_[nxt[moved]] >= 0
        return self.tree_value_[node]

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=None, reset=False)
        return self.classes_[self._predict_codes(self._encode(X))]

    def _conditions(self, f, names, ascii):
        """The labels of the edges of a split on encoded feature f, in the order of the children: one per category for a
        multiway split; for a binary split, the left child (the test is false) then the right one (it is true)."""
        j = self._source_[f]
        name, kind, values = names[j], self._kinds_[j], self._values_[j]
        ne, le = ('!=', '<=') if ascii else ('≠', '≤')
        if self.encoding_ == 'ordinal' and kind == 'categorical':
            return ['%s = %s' % (name, _fmt(v)) for v in values]
        if kind == 'binary':
            v = _fmt(values[-1])
            return ['%s %s %s' % (name, ne, v), '%s = %s' % (name, v)]
        v = _fmt(values[f - self._source_.index(j)])   # Position of f among the encoded features of feature j.
        if kind == 'numerical':
            return ['%s %s %s' % (name, le, v), '%s > %s' % (name, v)]
        return ['%s %s %s' % (name, ne, v), '%s = %s' % (name, v)]   # A category of a one-hot encoded feature.

    def _names(self, feature_names):
        if feature_names is None:
            return self._feature_names()
        if len(feature_names) != self.n_features_in_:
            raise ValueError('feature_names must have one name per feature (%d).' % self.n_features_in_)
        return [str(n) for n in feature_names]

    def plot_tree(self, show_classes=True, feature_names=None):
        """
        The tree as an nltk Tree (needs the optional dependencies nltk and svgling: pip install branches-tree[plot]),
        displayed by Jupyter or drawn with svgling.draw_tree(tree). Each edge is labelled with its condition on the
        original features (e.g. 'safety = high' and 'safety ≠ high', 'x0 > 0.5' and 'x0 ≤ 0.5'), each leaf with its
        class if show_classes. feature_names replaces the names of the features (one per feature).
        """
        check_is_fitted(self)
        from ._search import _plotting
        Tree, _ = _plotting()
        names = self._names(feature_names)

        def subtree(i):
            f = self.tree_feature_[i]
            if f < 0:
                return ['y = %s' % self.classes_[self.tree_value_[i]]] if show_classes else []
            children = [c for c in self.tree_children_[i] if c >= 0]
            return [Tree(label, subtree(c)) for label, c in zip(self._conditions(f, names, ascii=False), children)]

        return Tree('', subtree(0))

    def export_text(self, feature_names=None):
        """
        The tree as text, following scikit-learn's convention for printing decision trees (that of its function
        sklearn.tree.export_text): depth first, one line per edge with its condition on the original features
        ('|--- x0 <= 0.5', '|--- safety = high'), the subtree below it, and one line per leaf with its class
        ('|--- class: 1'). A binary split lists its left child (the test is false) first, as scikit-learn does; a
        multiway split has one edge per category. feature_names replaces the names of the features (one per feature).
        """
        check_is_fitted(self)
        names = self._names(feature_names)
        lines = []

        def visit(i, depth):
            indent = '|   ' * depth + '|--- '
            f = self.tree_feature_[i]
            if f < 0:
                lines.append('%sclass: %s' % (indent, self.classes_[self.tree_value_[i]]))
                return
            children = [c for c in self.tree_children_[i] if c >= 0]
            for label, c in zip(self._conditions(f, names, ascii=True), children):
                lines.append(indent + label)
                visit(c, depth + 1)

        visit(0, 0)
        return '\n'.join(lines)
