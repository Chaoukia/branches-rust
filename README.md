# Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*

Source code for the Algorithm Branches described in [Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*](https://arxiv.org/abs/2406.02175).

## Installation

Branches is the Python package ```branches-tree``` (imported as ```branches```). Its search is implemented in Rust (in ```rust/```) and built into the package as the extension module ```branches._core```; the Python code (```python/branches/```) prepares the data, runs the search and retrieves, evaluates and plots the Decision Tree. Building it from the sources (installing from GitHub, or working on the repository) requires a Rust toolchain (Rust 1.80 or later), installed for example with [rustup](https://rustup.rs) or with Homebrew on macOS (```brew install rust```).

Branches is published on PyPI as ```branches-tree```, with prebuilt wheels for Linux, macOS and Windows (Python 3.12 or later, no Rust needed):
```
pip install branches-tree           # with pip
uv add branches-tree                # or with uv, in a uv project
```
To plot trees, install the optional dependencies nltk and svgling with ```pip install "branches-tree[plot]"``` or ```uv add "branches-tree[plot]"```.

To install the latest version from GitHub instead (this compiles the Rust extension, so it needs a Rust toolchain):
```
pip install git+https://github.com/Chaoukia/branches-rust.git
uv add git+https://github.com/Chaoukia/branches-rust.git
```

To work on the repository, dependencies are managed with [uv](https://docs.astral.sh/uv/) and declared in ```pyproject.toml```. The environment runs Python 3.14 (pinned in ```.python-version```); Python 3.12 or later is supported. After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), run the following from the root of the repository:
```
uv sync
```
This command installs Python 3.14 if it is missing, creates a virtual environment in ```.venv```, installs the exact package versions locked in ```uv.lock```, and builds and installs the package with its Rust extension (with [maturin](https://www.maturin.rs), in release mode). The development tools (Jupyter for the tutorial notebook, pytest, pandas, and nltk and svgling for plotting) are installed too; use ```uv sync --no-dev``` to skip them. After a change of the Rust sources, ```uv sync``` rebuilds the extension. The tests run with ```uv run pytest```.

Commands are then run inside this environment by prefixing them with ```uv run```, as in the examples below. Alternatively, activate the environment once with ```source .venv/bin/activate``` and use ```python``` directly.

To add or upgrade a dependency, use ```uv add <package>``` or ```uv lock --upgrade```, which update ```pyproject.toml``` and ```uv.lock```.

## Repository Structure
    .
    ├── data                         # Data used for benchmarking.
    │   └── preprocessed             # Text files containing the preprocessed data.
    │       └── preprocessing.py     # .py script preprocessing the data.
    ├── benchmarks                   # Validation and comparison of the implementations (see benchmarks/README.md).
    ├── results                      # Results of the experiments.
    │   ├── experiments.csv          # .csv file summarising the main experiments.
    │   ├── python_comparison.csv    # The Python implementation against the current one (see Performance).
    │   └── ...                      # Comparisons of earlier versions (classic search) and benchmarks.
    ├── python/branches              # The Python package (branches-tree).
    │   ├── __init__.py              # BranchesClassifier, QuantileBinarizer, Branches.
    │   ├── _classifier.py           # BranchesClassifier, the scikit-learn interface.
    │   ├── _preprocessing.py        # QuantileBinarizer, the binarization of numerical features.
    │   ├── _search.py               # Branches, the low-level interface: runs the search, retrieves, evaluates and plots the Decision Tree.
    │   └── _memory.py               # Memory used by the process and swap used, for progress reports.
    ├── rust                         # The search of Branches, in Rust (the extension module branches._core).
    │   ├── src
    │   │   ├── ordinal.rs           # Search for classification problems with ordinally encoded data.
    │   │   ├── binary.rs            # Search for classification problems with binary data (binary and multiclass).
    │   │   ├── graph.rs             # The branches, their evaluation and the memo.
    │   │   ├── data.rs              # The data, as packed bit vectors.
    │   │   ├── bits.rs              # Identifiers of the branches and bit vector operations.
    │   │   ├── arena.rs             # Storage of the branches.
    │   │   ├── heap.rs              # Queues of the branches.
    │   │   ├── engine.rs            # Main loop of the search, retrieval of the Decision Tree.
    │   │   ├── crew.rs              # Worker threads of the batch search.
    │   │   ├── memory.rs            # Memory used by the process, for the memory limit.
    │   │   ├── dfs.rs               # Depth-first search of the hybrid search, greedy completion.
    │   │   ├── python.rs            # The extension module branches._core.
    │   │   └── bin/branches.rs      # Command-line runner, without Python (benchmarking, profiling).
    │   └── Cargo.toml               # Rust package.
    ├── examples                     # Scripts and notebook using the package.
    │   ├── experiments.py           # Runs the main experiments.
    │   ├── train.py                 # Trains Branches from the command line.
    │   └── tutorial.ipynb           # Tutorial notebook (BranchesClassifier).
    ├── tests                        # Tests of the package (pytest).
    ├── trees                        # SVG files of optimal sparse decision trees.
    ├── pyproject.toml               # The package: metadata, dependencies, build with maturin.
    ├── uv.lock                      # Locked dependency versions (generated by uv).
    ├── .python-version              # Python version used by uv.
    ├── LICENSE
    └── README.md

## How the Python package calls the Rust search

The search runs entirely in Rust; Python prepares the data and reads the Decision Tree back. One Python module, ```_search.py```, imports the Rust code; everything else reaches it through the class ```Branches```:

    BranchesClassifier          python/branches/_classifier.py   encodes the features, then creates a Branches and calls solve
        │
        ▼
    Branches                    python/branches/_search.py       from . import _core; self.search = _core.Search(...)
        │
        ▼
    _core.Search                rust/src/python.rs               the extension module branches._core (compiled from rust/)
        │
        ▼
    the search                  rust/src/binary.rs, ordinal.rs, dfs.rs (through engine.rs)

- **The extension module** is built from ```rust/``` by maturin (when running ```uv sync``` or ```pip install .```), as configured in ```pyproject.toml``` (```manifest-path = "rust/Cargo.toml"```, ```module-name = "branches._core"```), and placed inside the package as ```python/branches/_core.abi3.so```. ```rust/src/python.rs``` defines it, with a single class, ```Search```: ```new``` (from the data), ```solve```, ```tree```, ```root_complete```, ```stats``` and ```release```.
- **```Branches```** (```_search.py```) passes the data to ```_core.Search``` as raw bytes when it is created. ```Branches.solve()``` then runs the whole search in Rust, and ```infer()```, ```predict()``` and ```plot_tree()``` read the tree back with ```search.tree()```.
- **```BranchesClassifier```** (```_classifier.py```) encodes the features (and the labels), creates a ```Branches```, calls its ```solve``` with the parameters of the estimator, keeps the tree it returns and releases the search graph.
- **```QuantileBinarizer```** (```_preprocessing.py```) does not use the Rust code: the binarization is done with numpy.

## Example of usage

```BranchesClassifier``` follows the scikit-learn interface (```fit```, ```predict```, ```score```, and it works with ```GridSearchCV```, pipelines and ```clone```). It encodes the features for the search: binary features are used as they are, categorical features (non-numeric, or integers with at most ```max_categories``` values, or those given by ```categorical_features```) are one-hot encoded for the hybrid search with binary splits (```categorical='ordinal'``` keeps them as categories for multiway splits), and numerical features are binarized with their quantiles (```QuantileBinarizer```, 16 per feature), with a warning: Branches does not handle numerical features natively yet.

```python
import numpy as np
from branches import BranchesClassifier

data = np.genfromtxt('data/preprocessed/monk1-o.txt', delimiter=' ', dtype=int)
X, y = data[:, :-1], data[:, -1]
clf = BranchesClassifier(lambd=0.01, max_depth=None, time_limit=300).fit(X, y)
print(clf.proven_optimal_, clf.objective_, clf.n_splits_, clf.score(X, y))   # True 0.94 6 1.0
print(clf.export_text())
clf.plot_tree()   # The tree as an nltk tree (pip install branches-tree[plot]), drawn by Jupyter or svgling.draw_tree.
```

After fitting, ```status_``` says how the search ended (```'complete'``` when the tree is proven optimal, ```'timeout'``` or ```'memory'``` otherwise), and ```encoded_features_``` describes the features given to the search, as numbered in the tree.

The tutorial notebook ```examples/tutorial.ipynb``` shows ```BranchesClassifier``` on MONK 1 (binary and multiway splits), Car Evaluation (string features, model selection with ```GridSearchCV```) and the breast cancer data of scikit-learn (numerical features), with the plots of the trees. Open it with:
```
uv run jupyter lab examples/tutorial.ipynb
```

## Training from the command line

The file ```examples/train.py``` allows training (fitting) Branches on data from the command line as per the example below.

```
cd examples
uv run python train.py --path ../data/preprocessed/monk1.txt --lambd 0.01 --encoding binary --path_tree ../trees/monk1-tree.svg
```

The script prints a summary that includes the objective, accuracy, number of splits and depth of the retrieved solution, along with the number of iterations and the runtime of Branches to terminate. The script also saves an SVG file of the solution in ```trees/monk1-tree.svg``` . The arguments are documented in ```examples/train.py```.

### Important note:

Script ```examples/train.py``` expects data that has been preprocessed in a specific manner:
- The data is a .txt file.
- The last column must be the predicted variable.
- The data has been encoded and includes integers only.
- The data is delimited with ' '.

## Preprocessing the data

```data/preprocessed/preprocessing.py``` preprocesses the raw data employed in our experiments (in ```data/```) and saves it in ```data/preprocessed/```. The preprocessed files are already included in the repository; to regenerate them, run:

```
cd data/preprocessed
uv run python preprocessing.py
```

## Reproducing the experiments

To run the main experiments, use:

```
cd examples
uv run python experiments.py
```

The results are summarised and saved in ```results/experiments.csv```, and the tree of each experiment is saved in ```trees/```; both overwrite the files included in the repository. Each search is stopped by the time limit of 5 minutes, and by nothing else: the number of iterations is not limited. Several experiments (krvskp, lymph, lymph-f) build large search graphs: set a memory limit below the RAM of the machine with ```--memory_limit``` (in GB), e.g. ```uv run python experiments.py --memory_limit 18```. With the binary encodings, the search then switches to depth-first search 2 GB below the limit instead of growing its graph further.

## Performance

The table compares the original Python implementation of Branches (branch ```main``` before the Rust port) with the current implementation (this package: the search in Rust, hybrid Branches with the binary encodings), on the experiments of ```examples/experiments.py``` where the Python implementation needs more than 10 seconds or reaches the memory limit. Both run each experiment as ```examples/experiments.py``` defines it (its lambda and encoding, no depth limit), with a time limit of 5 minutes and a memory limit of 18 GB, in their own Python process (Apple M4 Pro, 24 GB of RAM); the peak memory is the physical footprint of the process. A dagger (†) marks a run stopped by the memory limit, a double dagger (‡) one stopped by the time limit; their objective is that of the best tree found by then, and better objectives are in bold. The results are in ```results/python_comparison.csv```.

| Dataset | Runtime (Python) | Runtime (current) | Peak memory (Python) | Peak memory (current) | Objective (Python) | Objective (current) |
|---|---|---|---|---|---|---|
| tictactoe | 47.4 s | 6.2 s | 10.73 GB | 1.50 GB | 0.8507 | 0.8507 |
| careval | 19.3 s | 1.4 s | 3.64 GB | 0.33 GB | 0.8527 | 0.8527 |
| nursery | 13.3 s | 2.1 s | 2.97 GB | 0.42 GB | 0.8127 | 0.8127 |
| mushroom | 45.5 s | 0.53 s | 4.79 GB | 0.36 GB | 0.9552 | 0.9552 |
| mushroom-f | 171.3 s † | 4.1 s | 18.00 GB | 1.97 GB | 0.9452 † | 0.9452 |
| krvskp | 95.4 s † | 7.3 s | 18.00 GB | 1.96 GB | 0.9009 † | 0.9009 |
| lymph | 65.7 s † | 300.0 s ‡ | 18.00 GB | 16.50 GB | 0.8322 † | **0.8392** ‡ |
| lymph-f | 61.4 s † | 300.0 s ‡ | 18.00 GB | 16.73 GB | 0.8154 † | **0.8259** ‡ |
| balance | 75.9 s | 6.1 s | 11.48 GB | 0.70 GB | 0.7692 | 0.7692 |
| balance-f | 17.4 s | 0.79 s | 1.89 GB | 0.21 GB | 0.6732 | 0.6732 |

- **Same optimal trees.** On the 6 experiments both complete, the current implementation proves the same objective.
- **Faster and lighter.** It is 6 to 85 times faster (47.4 s against 6.2 s on tictactoe, 45.5 s against 0.53 s on mushroom) and needs 7 to 16 times less memory (10.73 GB against 1.50 GB on tictactoe).
- **Harder experiments.** It proves the optimality of the trees of mushroom-f and krvskp in a few seconds, where the Python implementation ran out of memory. On lymph and lymph-f, both stop at a limit; the current implementation, switching to depth-first search 2 GB below the memory limit, keeps searching until the time limit and finds better trees.
