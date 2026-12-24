"""
Branches: optimal sparse decision trees with AO*.

- BranchesClassifier: the scikit-learn interface (fit, predict, score), which encodes the features for the search.
- QuantileBinarizer: the binarization of numerical features used by BranchesClassifier.
- Branches: the low-level interface, on integer data whose last column is the class.

The search is implemented in Rust (the extension module branches._core).
"""

from importlib.metadata import PackageNotFoundError, version

from ._search import Branches, retrieve_depth, summary
from ._classifier import BranchesClassifier
from ._preprocessing import QuantileBinarizer

try:
    __version__ = version('branches-tree')
except PackageNotFoundError:   # Not installed (e.g. run from the sources).
    __version__ = 'unknown'

__all__ = ['Branches', 'BranchesClassifier', 'QuantileBinarizer', 'retrieve_depth', 'summary', '__version__']
