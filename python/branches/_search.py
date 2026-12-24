"""
The low-level interface of Branches: the class Branches, on integer data whose last column is the class.

The search runs in Rust (the extension module branches._core, built from rust/): this module only prepares the data,
reports the progress of the search and retrieves, predicts with and plots the Decision Tree it returns. Plotting needs
the optional dependencies nltk and svgling (pip install branches-tree[plot]).
"""

import warnings
import numpy as np
from collections import deque
from time import time
from ._memory import memory_report, memory_summary
from . import _core


def _plotting():
    """The plotting modules (nltk's Tree, svgling), which are optional dependencies."""
    try:
        import svgling
        from nltk import Tree
    except ImportError as e:
        raise ImportError('Plotting Decision Trees needs nltk and svgling: pip install branches-tree[plot]') from e
    return Tree, svgling


class Node:
    """
    Description
    -----------------------
    A node of the Decision Tree retrieved from the search graph.

    Attributes
    -----------------------
    attribute_opt : Int, the splitting attribute, None for a leaf.
    children      : Tuple of Nodes, the children indexed by the value of the splitting attribute, empty for a leaf.
    pred          : Int, the predicted class.
    depth         : Int, the depth of the node.
    """

    __slots__ = ('attribute_opt', 'children', 'pred', 'depth')

    def __init__(self, attribute_opt, pred, depth):
        self.attribute_opt = attribute_opt
        self.children = ()
        self.pred = pred
        self.depth = depth


class Root:
    """The root of the search graph, as seen from Python: whether the search is complete."""

    def __init__(self, search):
        self._search = search

    @property
    def complete(self):
        return self._search.root_complete()


class Lattice:
    """
    Description
    -----------------------
    The Decision Tree of the search graph: retrieval of its leaves, prediction and plotting.
    """

    def __init__(self, search, encoding, categories, n_attributes):
        """
        Attributes & Parameters
        -----------------------
        search       : branches._core.Search, the search graph.
        encoding     : String in {'ordinal', 'binary', 'multi'}.
        categories   : List of Ints, the number of categories of each attribute (2 for the binary encodings).
        n_attributes : Int, the number of attributes.
        """

        self.search = search
        self.encoding = encoding
        self.attributes_categories = dict(enumerate(categories))
        self.root = Root(search)
        offsets = np.cumsum([0] + list(categories)).tolist()
        self.literal_of_bit = [(attribute, value) for attribute in range(n_attributes) for value in range(categories[attribute])]
        assert len(self.literal_of_bit) == offsets[-1]
        self._tree = None

    def tree(self):
        """
        Description
        --------------
        The root of the Decision Tree, retrieved from the search graph once per search.

        Returns
        --------------
        Node, the root of the Decision Tree.
        """

        if self._tree is None:
            tree = self.search.tree()
            nodes = [Node(None if attribute < 0 else attribute, pred, depth) for attribute, _, pred, depth in tree]
            for node, (_, children, _, _) in zip(nodes, tree):
                node.children = tuple(nodes[c] for c in children)
            self._tree = nodes[0]

        return self._tree

    def infer(self):
        """
        Description
        --------------
        Retrieve the terminal branches of the optimal DT.

        Returns
        --------------
        branches : List, the leaves of the optimal DT.
        splits   : Int, the number of splits in the optimal DT.
        """

        branches = []
        splits = 0
        queue = deque([self.tree()])
        while queue:
            node = queue.popleft()
            if node.attribute_opt is None:
                branches.append(node)
            else:
                splits += 1
                queue.extend(node.children)

        return branches, splits

    def predict(self, X):
        """
        Description
        --------------
        Predict the class of example X.

        Parameters
        --------------
        X : 1D np.array, the example we want to classify.

        Returns
        --------------
        Int, the predicted class of X.
        """

        node = self.tree()
        while node.attribute_opt is not None:
            category = X[node.attribute_opt]
            if 0 <= category < len(node.children):
                node = node.children[category]
            else:
                warnings.warn("The input " + str(X) + " could not be properly sorted into a leaf because the value " + str(category) + " of feature "
                              + str(node.attribute_opt) + " was not observed during training.")
                return node.pred

        return node.pred

    def build_string_node(self, node, show_classes):
        """
        Description
        --------------
        Build string representation (with parentheses) of the optimal subtree rooted at node.
        """

        if node.attribute_opt is None:
            return ('Y=' + str(node.pred) + ' ') if show_classes else ''

        string = ''
        for category, child in enumerate(node.children):
            string += '(X_' + str(node.attribute_opt) + '=' + str(category) + ' ' + self.build_string_node(child, show_classes) + ') '

        return string

    def build_string_node_compact(self, node, show_classes):
        """
        Description
        --------------
        Build a compact string representation (with parentheses) of the optimal subtree rooted at node: the categories
        leading to identical subtrees are grouped.
        """

        if node.attribute_opt is None:
            return ('Y=' + str(node.pred) + ' ') if show_classes else ''

        dict_subtrees = {category: self.build_string_node_compact(child, show_classes) for category, child in enumerate(node.children)}
        string = ''
        while dict_subtrees:
            category = next(iter(dict_subtrees))
            subtree_category = dict_subtrees.pop(category)
            categories_string = str(category)
            for category_ in list(dict_subtrees):
                if dict_subtrees[category_] == subtree_category:
                    categories_string += ',' + str(category_)
                    dict_subtrees.pop(category_)

            string += '(X_' + str(node.attribute_opt) + '=' + '{' + categories_string + '} ' + subtree_category + ') '

        return string

    def build_string(self, show_classes=True, compact=False):
        if compact:
            return '( ' + self.build_string_node_compact(self.tree(), show_classes) + ')'

        return '( ' + self.build_string_node(self.tree(), show_classes) + ')'

    def plot_tree(self, show_classes=True, compact=False):
        """
        Returns
        --------------
        nltk tree object, visualize the optimal Decision Tree.
        """

        Tree, _ = _plotting()
        return Tree.fromstring(self.build_string(show_classes, compact))


class SearchGraphSize:
    """The size of the search graph, as len(alg.dict_branches) with the Python implementation."""

    def __init__(self, search):
        self._search = search

    def __len__(self):
        return self._search.n_branches()

    def clear(self):
        self._search.release()


class Branches:
    """
    Description
    -----------------------
    Class describing the Search algorithm.
    """

    def __init__(self, data, encoding='ordinal', max_depth=np.inf, bit_vectors='none'):
        """
        Description
        -----------------------
        Constructor of class Branches.

        Attributes & Parameters
        -----------------------
        data        : 2D np.array of ints, data matrix, the last column is the class vector.
        encoding    : String in {'ordinal', 'binary', 'multi'}.
                       - 'ordinal': For multiclass classification of ordinally encoded data.
                       - 'binary' : For binary classification of binary encoded data.
                       - 'multi'  : For multiclass classification of binary encoded data.
        max_depth   : Int, the maximum depth of the Decision Tree.
        bit_vectors : 'none', the only storage option of the bit vectors: the bit vector of a branch is recomputed from
                      its literals when the branch is expanded, which costs much less than the expansion itself.
        """

        if bit_vectors != 'none':
            raise ValueError("bit_vectors must be 'none': the Rust implementation recomputes the bit vectors of the branches, "
                             "which is cheaper than storing them.")
        if encoding not in ('ordinal', 'binary', 'multi'):
            raise ValueError("encoding must be 'ordinal' or 'binary' or 'multi'.")

        data = np.ascontiguousarray(data, dtype=np.int64)
        self.data = data
        self.n_total = data.shape[0]
        self.encoding = encoding
        self.max_depth = max_depth
        self.bit_vectors = bit_vectors
        n_attributes = data.shape[1] - 1
        if encoding == 'ordinal':
            categories = [len(set(data[:, j].tolist())) for j in range(n_attributes)]
        else:
            categories = [2] * n_attributes

        rust_max_depth = None if max_depth == np.inf else max(0, int(np.ceil(max_depth)))   # depth < max_depth.
        self.search = _core.Search(data.tobytes(), data.shape[0], data.shape[1], encoding, rust_max_depth)
        self.lattice = Lattice(self.search, encoding, categories, n_attributes)
        self.dict_branches = SearchGraphSize(self.search)

    def solve(self, lambd, n=1000, print_iter=100, time_limit=600, memory_limit=None, batch=0, threads=0, key='examples', child_rule='gap',
              dfs_switch=True, switch_margin=2, memo=1, greedy=True):
        """
        Description
        -----------------------
        Search for the optimal Decision Tree.

        Parameters
        -----------------------
        lambd        : Float in ]0, 1[, the complexity parameter.
        n            : Int, maximum number of iterations, None for no maximum (only the time and memory limits stop
                       the search).
        print_iter   : Int, number of iterations between two prints. Each print reports the memory used by the process
                       and the swap used by the system (see module memory_usage).
        time_limit   : Int, Time limit in number of seconds, checked at each print.
        memory_limit : Float or None, a number of GB. Binary splits: with dfs_switch, the search switches to depth-first
                       search once the memory of the process reaches memory_limit - switch_margin; without it, it stops
                       there, as at the time limit. Multiway splits: the search stops once the memory exceeds it.
        batch        : Int, multiway splits only: 0 for the serial search; k >= 1 for the batch search, whose iterations
                       (rounds) select up to k leaves of the best partial solution tree, expand them in parallel, and
                       backpropagate level by level; -1 for all the tips of the best partial solution tree.
        threads      : Int, 0 for as many as cores. Binary splits: the threads of the depth-first search after the switch.
                       Multiway splits: the threads of the batch search.
        key          : String, binary splits: how a branch is identified, 'examples' (a hash of its examples and depth:
                       paths reaching the same examples share the branch) or 'literals' (a hash of its path).
        child_rule   : String, binary splits: the child of the selected split the search goes into, 'gap' (the largest
                       gap between its bounds), 'examples' (the most examples), 'upper' (the largest upper bound),
                       'lower' (the largest lower bound) or 'lowest_lower' (the rule of the classic search).
        dfs_switch   : Bool, binary splits: switch to depth-first search at the tips of the best partial solution tree
                       when the memory reaches memory_limit - switch_margin, until the search completes or the time
                       limit (requires a memory limit).
        switch_margin: Float, binary splits: in GB, see dfs_switch.
        memo         : Float, binary splits: total size in GB of the memos of the depth-first search.
        greedy       : Bool, binary splits: if the search ends without proving optimality, complete each open tip of the
                       tree returned with a greedy subtree (never worse than the leaf).

        Returns
        -----------------------
        Int, the number of iterations.
        """

        def progress(i):
            print('Iteration %d | %s' % (i, memory_report()))

        memory_limit = None if memory_limit is None else int(memory_limit * 1024**3)
        if n is None:
            n = np.inf
        try:
            i, status = self.search.solve(float(lambd), int(min(n, 2**63 - 1)), int(print_iter), float(time_limit), memory_limit, progress, int(batch), int(threads),
                                          key, child_rule, bool(dfs_switch), int(switch_margin * 1024**3), int(memo * 1024**3), bool(greedy))
        finally:
            self.lattice._tree = None   # The search graph changed: retrieve the Decision Tree again.

        self.status = status
        if status == 'timeout':
            print('Time Out.')
            return i

        if status == 'memory':
            print('Memory limit reached.')
            return i

        if i < n:
            print('The search finished after %d iterations.' %i)
        else:
            print('The search is still incomplete.')

        return i

    def reinitialise(self):
        """
        Description
        --------------
        Release the search graph. The Decision Tree already retrieved remains available.
        """

        self.lattice.tree()
        self.search.release()

    def infer(self):
        """
        Description
        --------------
        Retrieve the terminal branches of the optimal DT.
        """

        return self.lattice.infer()

    def predict(self, X):
        """
        Description
        --------------
        Predict the classes of the examples in the data matrix X.

        Parameters
        --------------
        X : 2D np.array, its rows are the examples we want to classify.

        Returns
        --------------
        1D np.array, the predicted classes of the rows in data matrix X.
        """

        preds = np.empty(X.shape[0])
        for i in range(X.shape[0]):
            preds[i] = self.lattice.predict(X[i, :])

        return preds

    def plot_tree(self, show_classes=True, compact=False):
        """
        Description
        --------------
        Plot the optimal Decision Tree.

        Parameters
        --------------
        show_classes : Boolean, whether to show the predicted classes or not.
        compact      : Boolean, whether to collapse the DT or not (ordinal encoding only).

        Returns
        --------------
        nltk tree object, visualize the optimal Decision Tree.
        """

        return self.lattice.plot_tree(show_classes, compact and self.encoding == 'ordinal')

    def save_tree(self, show_classes=True, file_name='tree.svg'):
        """
        Description
        --------------
        Save the plot of the decision tree in ../trees/.
        """

        tree = self.lattice.plot_tree(show_classes)
        _, svgling = _plotting()
        svgling.draw_tree(tree).saveas("../trees/"+file_name, pretty=True)

def retrieve_depth(branches):
    d = 0
    for branch in branches:
        if branch.depth > d:
            d = branch.depth

    return d

def summary(data, lambd=0.01, n=None, print_iter=10000, time_limit=300, encoding='ordinal', max_depth=np.inf, show_classes=True, compact=True, bit_vectors='none', memory_limit=None):
    alg = Branches(data, encoding, max_depth, bit_vectors)
    start_time = time()
    iterations = alg.solve(lambd, n=n, print_iter=print_iter, time_limit=time_limit, memory_limit=memory_limit)
    print('Execution time        : %.4f' %(time() - start_time))
    print('Number of iterations  : %d' %iterations)
    print('Memory at the end     : %s' %memory_summary())
    branches, splits = alg.lattice.infer()
    print('Number of branches    :', len(branches))
    print('Number of splits      :', splits)
    d = retrieve_depth(branches)
    print('Depth                 :', d)
    acc = ((alg.predict(data[:, :-1]) == data[:, -1]).sum())/alg.n_total
    print('Accuracy :', acc)
    print('Regularised objective :', acc - lambd*splits)
    tree = alg.plot_tree(show_classes, compact)
    alg.reinitialise()
    return tree
