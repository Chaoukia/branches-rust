# Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*

Source code for the Algorithm Branches described in [Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*](https://arxiv.org/abs/2406.02175).

## Installation

Branches is the Python package ```branches-tree``` (imported as ```branches```). Its search is implemented in Rust (in ```rust/```) and built into the package as the extension module ```branches._core```; the Python code (```python/branches/```) prepares the data, runs the search and retrieves, evaluates and plots the Decision Tree. Building it requires a Rust toolchain (Rust 1.80 or later), installed for example with [rustup](https://rustup.rs) or with Homebrew on macOS (```brew install rust```).

To install the package from the repository in any Python 3.12+ environment:
```
pip install .            # or: pip install ".[plot]" to plot trees (nltk, svgling)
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
    │   ├── rust_comparison.csv      # Comparison of the Python and Rust implementations.
    │   ├── batch_comparison.csv     # Comparison of the serial and batch searches.
    │   └── summary_comparison.csv   # Summary: Python implementation, serial and parallel Rust searches.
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

## Example of usage

### With scikit-learn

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

### Low-level interface

The [MONK's Problems](https://archive.ics.uci.edu/dataset/70/monk+s+problems) are standard datasets for benchmarking Optimal Decision Trees algorithms. We use the first of these problems to illustrate the low-level interface ```Branches```, which takes integer data whose last column is the class, with its encoding. The code below reads the data from ```../data```: run it from ```examples/```, for example in a notebook started with ```uv run jupyter lab```.

```python
import numpy as np
import svgling
from branches import *
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

# Reading the data
data = np.genfromtxt('../data/monks-1.train', delimiter=' ', dtype=int)
data = data[:, :-1] # Getting rid of the last column, it contains only ids.
data = data[:, ::-1] # Reorder the columns to put the predicted variable Y at the end.

# Ordinal Encoding of the data
encoder = OrdinalEncoder()
encoder.fit(data)
data = encoder.transform(data).astype(int)

# Running Branches
alg = Branches(data)
alg.solve(lambd=0.01)

# Printing the accuracy, number of branches and number of splits
branches, splits = alg.lattice.infer()
print('Number of branches :', len(branches))
print('Number of splits :', splits)
print('Accuracy :', ((alg.predict(data[:, :-1]) == data[:, -1]).sum())/alg.n_total)
```

The search finishes after 64 iterations and returns a tree with 27 branches (leaves), 10 splits and a training accuracy of 1.0.

Using the nltk and svgling packages, we can plot the optimal sparse Decision Tree via the code below. $\color{red}{\textsf{If you do not see the figures, it is due to a contrast issue and you should set a light theme for Github.}}$

```python
tree = alg.plot_tree(show_classes=False)
svgling.draw_tree(tree)
```

<img src="trees/monk1-o-no_classes.svg">

This figure does not include the predictions at the level of the leaves. To show these, set ```show_classes=True``` in the plot_tree method.

```python
tree = alg.plot_tree(show_classes=True)
svgling.draw_tree(tree)
```

<img src="trees/monk1-o.svg">

Some nodes exhibit the same subtrees, which makes this representation a little redundant. To compactify it, set ```compact=True``` in the plot_tree method.

```python
tree = alg.plot_tree(show_classes=True, compact=True)
svgling.draw_tree(tree)
```

<img src="trees/monk1-o-compact.svg">

In a notebook, ```svgling.draw_tree(tree)``` displays the tree. To save it as an SVG file instead, use ```svgling.draw_tree(tree).saveas('tree.svg', pretty=True)```.

### Monitoring memory

Every ```print_iter``` iterations, ```solve``` prints the memory used by the process and the swap used by the system, for example ```Iteration 20000 | Memory: 0.40 GB | Swap used: 0.00 GB```. When the memory approaches the RAM of the machine, macOS starts compressing memory and swapping, which slows the search down considerably, while Linux usually kills the process. Swap used growing during a run is the sign that the search has started swapping. On macOS the memory reported is the physical footprint of the process (as in Activity Monitor), on Linux its resident set size.

To avoid this, ```solve``` accepts a memory limit in GB: the search stops once the memory used by the process exceeds it (checked every 100 iterations), as at the time limit, and the best Decision Tree found so far is returned.

```python
alg.solve(lambd=0.01, n=None, print_iter=10000, time_limit=300, memory_limit=16)
```

The search can be interrupted with Ctrl-C (or the stop button of Jupyter); it can also be continued by calling ```solve``` again, for example after a time out.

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

The results are summarised and saved in ```results/experiments.csv```, and the tree of each experiment is saved in ```trees/```; both overwrite the files included in the repository. Each search is stopped by the time limit of 5 minutes, and by nothing else: the number of iterations is not limited. Several experiments (krvskp, lymph, lymph-f) build search graphs that exhaust the memory of any machine within a minute: set a memory limit below the RAM of the machine with ```--memory_limit``` (in GB), e.g. ```uv run python experiments.py --memory_limit 16```; the full run then takes a few minutes.

## Hybrid search (binary encodings)

On this branch, the search with the binary encodings (```'binary'``` and ```'multi'```, ```rust/src/binary.rs```) is a new search, *hybrid Branches*; the search with the ordinal encoding (multiway splits) is unchanged. The classic search described in the next sections is kept on the branch ```classic-branches```. The bounds are those of Branches: a branch is valued as the terminal action or as a split classifying all its examples correctly. What changes is how the AND/OR graph is explored (a branch is an OR node, which takes the terminal action or one of its splits; a split is an AND node, both of whose children must be solved):

- **Branches identified by their examples.** A branch is identified in the memo by a 128-bit hash of its set of examples and its depth ([XXH3-128](https://github.com/Cyan4973/xxHash), seeded with the depth, ```key='examples'```, the default), checked against its number of examples and of examples of its majority class on a match; no bit vector is stored. Two paths reaching the same examples share the branch, which the classic search, identifying branches by the literals of their path (```key='literals'```), did not.
- **Children created when first reached.** Expanding a branch evaluates all its splits from class counts, the bounds of each child following from its examples and majority count, but creates none of the children: a child is created only when the search goes into it. A branch with one level left is solved as soon as it is expanded, its children being leaves.
- **One tip per iteration, and the child chosen by its gap.** From the root, each iteration follows the split of highest upper bound of each incomplete branch, and goes into the incomplete child of that split with the largest gap between its upper and lower bounds (```child_rule='gap'```, the default): the child whose value can drop the most, which settles the split soonest. The classic search went into the child of lowest lower bound (```child_rule='lowest_lower'```); ```'examples'```, ```'upper'``` and ```'lower'``` are the other rules available.
- **A branch is complete as soon as its bounds meet:** its upper bound (the terminal action or its best split, by upper bounds) and its lower bound (the best tree found below it).
- **Depth-first search at the memory budget.** With a memory limit and ```dfs_switch=True``` (the default), once the memory reaches ```memory_limit - switch_margin``` GB the graph stops growing, and each round solves the tips of the best partial solution tree exactly by depth-first branch and bound (```rust/src/dfs.rs```), on ```threads``` threads, each with a memo (```memo``` GB in total, cleared when full), then marks them complete and updates the graph, until the root is complete or the time limit. Without the switch, the search stops at the memory limit.
- **The tree returned** is the best tree found (the best splits by lower bounds followed from the root), with each tip solved by the depth-first search replaced by its optimal subtree and, if the search did not complete and ```greedy=True``` (the default), each open tip by a greedy subtree (never worse than the leaf).

```python
alg = Branches(data, 'binary', max_depth=6)
alg.solve(lambd=0.001, n=None, time_limit=60, memory_limit=18, threads=4)   # key='examples', child_rule='gap', dfs_switch=True, switch_margin=2, memo=1, greedy=True
```

The new search proves the same optima as the classic one: on the 216 settings of the categorical datasets of ```examples/experiments.py``` (depths 4 to 6, lambda from 0.0005 to 0.05) that the classic search proves, it proves all of them with the same objective, with each child rule; and with a memory limit of 50 MB, which forces the switch on 70 of them, it still proves 213 within 30 seconds, without a wrong value. The experiments that led to it (the classic search expanding 2 to 3 times more branches because of its child rule, eagerly creating every child, and the example keys reducing the expansions 1.5 to 15 times) are on the branch ```benchmarking```, in ```benchmarks/hybrid```.

## Rust implementation

The search of Branches (selection, expansion, backpropagation, the memo of the branches) is implemented in Rust, in ```rust/```; Python only prepares the data, reports the progress, and retrieves, evaluates and plots the Decision Tree. The Rust implementation is a port of the Python one (branch ```main```), faithful down to the floating-point operations: the values are computed with the same operations in the same order, and ties are broken in the same way. It therefore explores exactly the same search graph: on 32 experiments (all the experiments of ```examples/experiments.py```, the largest ones capped in iterations), every branch of the final search graph has the same values, status, optimal attribute, children and prediction in both implementations (```benchmarks/identity.py```), and so does every Decision Tree.

Its efficiency comes from the following techniques, none of which changes the search:

- **Branches are plain structs.** A branch holds its identifier, two values (```value```, ```value_greedy```), its number of examples, the number of examples of its predicted class, the index of its expansion, its optimal attribute, its prediction and two flags: 40 bytes with up to 64 literals (attribute, value), 56 bytes with up to 192. No object header, no boxed floats, no dictionaries nor tuples: a Python branch took 650 to 750 bytes. Its depth, remaining attributes and value of the terminal action are not stored: they follow from its identifier and its counts.
- **The memo stores 4-byte indices.** The branches are stored in an arena, by value, in fixed-size chunks (growing the arena never copies them), and the memo is a [SwissTable](https://docs.rs/hashbrown) hash table of their indices, the identifiers being read from the arena. When the memo grows, it is rebuilt by reading the arena sequentially rather than in the random order of its buckets.
- **The queues are compact heaps.** Each split is a 24-byte entry (binary encodings) or a 32-byte one (ordinal encoding) holding the indices of its children. With the binary encodings, the sum of the values of the complete children is not stored but recomputed when needed: the value of a complete branch never changes, and a sum of at most two terms does not depend on the order of the additions.
- **Bit vectors are packed, 64 examples per word.** The bit vector of a branch is recomputed at its expansion, as the AND of the indicator vectors of its literals, and the class counts of each child are population counts of its AND with the indicator vector of each class: no copy of the data, no numpy call on small arrays. Storing the bit vectors (the former ```bit_vectors='packed'``` option) is no longer worthwhile: recomputing one costs a few word operations per literal, far less than the expansion, while storing it costs $n/8$ bytes per branch.
- **No Python during the search.** ```solve``` is a single call into Rust, which calls back into Python only to print the progress; the Decision Tree is retrieved once the search is over.
- **A memory limit that stops the search gracefully.** ```solve(memory_limit=...)``` stops the search, as the time limit does, once the memory of the process exceeds the limit, checked every 100 iterations, and returns the best Decision Tree found so far. The check anticipates the growth of the memo, the only sudden jump of the memory (its old and new tables coexist during the growth): the search stops before the jump would exceed the limit rather than after.

### Comparison with the Python implementation

On all the experiments of ```examples/experiments.py``` (time limit of 5 minutes, memory limit of 18 GB), the serial Rust search returns the same Decision Trees as the Python implementation after the same number of iterations on every experiment that both complete, 25 times faster and with 6 times less memory on average, and it completes mushroom-f, which the Python implementation could not finish within 18 GB. See the [Summary](#summary) for the full comparison, which also includes the batch search; the runs of the Python implementation are in ```results/rust_comparison.csv```.

## Batch search and parallel expansion

On this branch, the batch search applies to the ordinal encoding only; the search with the binary encodings is the hybrid search above.

The serial search follows a single path from the root at each iteration and expands the branch it reaches (and, with the binary encodings, its sibling). The **batch search** widens this selection to the best partial solution tree: each iteration, or round, consists of three steps.

1. **Selection.** From the root, a depth-first descent follows the best split of each branch (the top of its queue) into *all* its incomplete children rather than only the most promising one, and stops at the leaves of the best partial solution tree: the tips (branches not expanded yet) and the children found complete. The descent visits the most promising child first, and stops once it has reached `batch` leaves (`batch=-1`: no limit, all the tips).
2. **Expansion.** The tips are expanded in parallel. Each expansion is planned by a thread against the search graph as it was at the start of the round, reading the memo only; the plans are then applied in a fixed order, which stores the new branches (once, if several tips created the same one), the queues and the updates of the expanded branches. The search therefore does not depend on the number of threads.
3. **Backpropagation.** The branches traversed by the selection are updated by decreasing depth, so that a branch is updated only once all its children of the round are: since a child is one level deeper than its parent, the levels act as synchronisation barriers.

With `batch=1`, the batch search is exactly the serial search (same search graph, branch by branch, on all the experiments). Larger batches expand the tips of the best partial solution tree before their siblings' values are backpropagated: this could waste expansions, but it does the opposite. The values of the parents decrease faster and prune the search space sooner, so the batch search needs fewer expansions and fewer branches than the serial search, while still returning an optimal Decision Tree.

```python
alg.solve(lambd=0.005, n=None, time_limit=300, memory_limit=16, batch=-1, threads=4)   # batch=0 (default): serial search
```

The threads are a small crew of workers spinning between rounds (```rust/src/crew.rs```): a round expands only about 4 tips, in a few microseconds each, so a thread pool whose threads sleep between jobs spends more time waking them than expanding (it made the search 2 to 5 times slower). On the machine below, 3 to 8 threads perform the same, and more threads are slower (the efficiency cores are slower, and the workers spin): ```threads=4``` is used.

### Comparison with the serial search

The serial search (```batch=0```) and the batch search with ```batch``` = 4, 16 and -1 (all the tips), on 4 threads, were run on all the experiments of ```examples/experiments.py``` with a time limit of 5 minutes, a memory limit of 18 GB and no limit on the number of iterations, with the command-line runner of ```rust/``` (no Python interpreter in the measured process; Apple M4 Pro, 24 GB of RAM). The peak memory is the peak physical footprint of the process. The results are in ```results/batch_comparison.csv```; they can be reproduced with ```benchmarks/batch_sweep.py``` and ```benchmarks/batch_compare.py``` (see ```benchmarks/README.md```). A dagger (†) marks a run stopped by the memory limit; objectives better than those of the serial search are in bold.

- **Validity.** On the 29 experiments that all strategies complete, every strategy returns the same objective as the serial search. The parallel batch search was also checked to explore exactly the same search graph whatever the number of threads.
- **Runtime.** The batch search is 2.3 times faster than the serial search (geometric mean over the 12 experiments of more than 0.05 s, from 0.94 to 8.7 times): 8.7 times on tictactoe (3.2 s to 0.37 s), 4.4 times on nursery, 3.3 times on careval, 2.3 times on balance. Most of the gain comes from batching itself, which reduces the expansions (by a third on average, by three quarters on tictactoe): the batch search on a single thread is already 1.55 times faster than the serial search, and the threads add 1.3 to 1.8 times. Their gain is limited by the narrow best partial solution trees (about 4 tips per round on average) and by the serial part of each round (selection, backpropagation and the application of the plans).
- **Memory.** The batch search builds fewer branches: its peak memory is 0.70 times that of the serial search (geometric mean over the 8 experiments that need at least 0.1 GB), down to 0.27 times on tictactoe (1.27 GB to 0.34 GB).
- **Little or no gain on mushroom and mushroom-f.** Their best partial solution tree has almost always a single tip: the batch search is then the serial search, plus the cost of its rounds (3 to 6%).
- **Experiments stopped by the memory limit.** On krvskp, lymph and lymph-f, every strategy reaches the memory limit with about the same number of branches (in 35 to 64 s). The batch search finds better Decision Trees on lymph (0.8392 against 0.8357) and lymph-f (0.8257 against 0.8189), and the same one on krvskp.
- **Batch size.** ```batch=16``` and ```batch=-1``` perform the same: the descent rarely reaches 16 leaves. ```batch=4``` is slightly slower (2.0 times faster than the serial search on average).

| Dataset | Runtime (serial) | Runtime (k=4) | Runtime (k=16) | Runtime (all tips) | Peak memory (serial) | Peak memory (k=4) | Peak memory (k=16) | Peak memory (all tips) | Objective (serial) | Objective (k=4) | Objective (k=16) | Objective (all tips) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| monk1-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9000 | 0.9000 | 0.9000 | 0.9000 |
| monk1 | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9400 | 0.9400 | 0.9400 | 0.9400 |
| monk1-l | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9300 | 0.9300 | 0.9300 | 0.9300 |
| monk1-f | 0.002 s | 0.001 s | 0.001 s | 0.001 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9830 | 0.9830 | 0.9830 | 0.9830 |
| monk2-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9550 | 0.9550 | 0.9550 | 0.9550 |
| monk2 | 0.063 s | 0.031 s | 0.025 s | 0.024 s | 0.04 GB | 0.03 GB | 0.03 GB | 0.03 GB | 0.9680 | 0.9680 | 0.9680 | 0.9680 |
| monk2-f | 0.020 s | 0.020 s | 0.017 s | 0.018 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9330 | 0.9330 | 0.9330 | 0.9330 |
| monk3-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9870 | 0.9870 | 0.9870 | 0.9870 |
| monk3 | 0.015 s | 0.011 s | 0.011 s | 0.011 s | 0.01 GB | 0.01 GB | 0.01 GB | 0.01 GB | 0.9850 | 0.9850 | 0.9850 | 0.9850 |
| monk3-f | 0.002 s | 0.002 s | 0.002 s | 0.002 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9830 | 0.9830 | 0.9830 | 0.9830 |
| tictactoe-o | 0.002 s | 0.002 s | 0.002 s | 0.002 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.7730 | 0.7730 | 0.7730 | 0.7730 |
| tictactoe | 3.2 s | 0.556 s | 0.364 s | 0.367 s | 1.27 GB | 0.42 GB | 0.34 GB | 0.34 GB | 0.8507 | 0.8507 | 0.8507 | 0.8507 |
| tictactoe-f | 0.107 s | 0.046 s | 0.038 s | 0.035 s | 0.06 GB | 0.04 GB | 0.04 GB | 0.04 GB | 0.8507 | 0.8507 | 0.8507 | 0.8507 |
| careval-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.8125 | 0.8125 | 0.8125 | 0.8125 |
| careval | 1.1 s | 0.413 s | 0.345 s | 0.343 s | 0.37 GB | 0.23 GB | 0.22 GB | 0.22 GB | 0.8527 | 0.8527 | 0.8527 | 0.8527 |
| careval-f | 0.132 s | 0.089 s | 0.076 s | 0.074 s | 0.04 GB | 0.04 GB | 0.04 GB | 0.04 GB | 0.7992 | 0.7992 | 0.7992 | 0.7992 |
| nursery-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.8221 | 0.8221 | 0.8221 | 0.8221 |
| nursery | 1.1 s | 0.263 s | 0.255 s | 0.260 s | 0.29 GB | 0.16 GB | 0.17 GB | 0.17 GB | 0.8127 | 0.8127 | 0.8127 | 0.8127 |
| nursery-f | 0.169 s | 0.056 s | 0.051 s | 0.052 s | 0.05 GB | 0.04 GB | 0.04 GB | 0.04 GB | 0.7726 | 0.7726 | 0.7726 | 0.7726 |
| mushroom-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9752 | 0.9752 | 0.9752 | 0.9752 |
| mushroom | 0.718 s | 0.754 s | 0.756 s | 0.763 s | 0.61 GB | 0.61 GB | 0.61 GB | 0.61 GB | 0.9552 | 0.9552 | 0.9552 | 0.9552 |
| mushroom-f | 7.8 s | 8.0 s | 8.0 s | 8.0 s | 3.62 GB | 3.62 GB | 3.62 GB | 3.62 GB | 0.9452 | 0.9452 | 0.9452 | 0.9452 |
| krvskp | 63.8 s † | 44.6 s † | 47.2 s † | 42.9 s † | 17.79 GB | 18.00 GB | 18.00 GB | 18.00 GB | 0.9009 † | 0.9009 † | 0.9009 † | 0.9009 † |
| zoo-o | 0.002 s | 0.002 s | 0.002 s | 0.002 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9930 | 0.9930 | 0.9930 | 0.9930 |
| zoo | 0.115 s | 0.091 s | 0.090 s | 0.091 s | 0.12 GB | 0.11 GB | 0.11 GB | 0.11 GB | 0.9920 | 0.9920 | 0.9920 | 0.9920 |
| zoo-f | 0.007 s | 0.007 s | 0.007 s | 0.007 s | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.9920 | 0.9920 | 0.9920 | 0.9920 |
| lymph-o | 0.032 s | 0.026 s | 0.027 s | 0.027 s | 0.03 GB | 0.04 GB | 0.04 GB | 0.04 GB | 0.8527 | 0.8527 | 0.8527 | 0.8527 |
| lymph | 39.2 s † | 35.4 s † | 34.5 s † | 43.5 s † | 16.69 GB | 17.49 GB | 17.57 GB | 17.29 GB | 0.8357 † | **0.8392** † | **0.8392** † | **0.8392** † |
| lymph-f | 50.4 s † | 42.8 s † | 45.2 s † | 43.4 s † | 16.76 GB | 16.96 GB | 17.22 GB | 17.04 GB | 0.8189 † | **0.8257** † | **0.8257** † | **0.8257** † |
| balance-o | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 0.01 GB | < 0.01 GB | < 0.01 GB | < 0.01 GB | 0.7132 | 0.7132 | 0.7132 | 0.7132 |
| balance | 5.5 s | 2.5 s | 2.4 s | 2.4 s | 1.25 GB | 0.84 GB | 0.88 GB | 0.88 GB | 0.7692 | 0.7692 | 0.7692 | 0.7692 |
| balance-f | 1.2 s | 0.987 s | 0.895 s | 0.877 s | 0.19 GB | 0.19 GB | 0.20 GB | 0.20 GB | 0.6732 | 0.6732 | 0.6732 | 0.6732 |

## Summary

The table below compares, on all the experiments of ```examples/experiments.py```, the Python implementation (branch ```main```), the serial Rust search (```batch=0```, the default) and the parallel Rust batch search with all the tips of the best partial solution tree (```batch=-1```, 4 threads). All three were run with ```benchmarks/compare_full.py```, each experiment in its own Python process, with a time limit of 5 minutes, a memory limit of 18 GB and no limit on the number of iterations (Apple M4 Pro, 24 GB of RAM); the peak memory is the physical footprint of the process, including about 0.18 GB for the Python interpreter and the imported packages. The results are in ```results/summary_comparison.csv```, and the table is produced by ```benchmarks/summary_table.py```. A dagger (†) marks a run stopped by the memory limit: its runtime is the time until it was stopped, which depends on how much the system compresses memory near the limit and varies from run to run, and its objective is that of the best Decision Tree found by then. Objectives better than those of the Python implementation are in bold.

- **Same solutions.** The 28 experiments that all three implementations complete have the same objective in all three; the serial Rust search explores exactly the same search graph as the Python implementation.
- **Runtime.** The serial Rust search is 25 times faster than the Python implementation (geometric mean over the 17 experiments of more than 0.05 s with Python, from 12 to 60 times), and the parallel batch search 44 times faster (from 18 to 131 times): for instance 47.4 s, 3.2 s and 0.36 s on tictactoe, 75.9 s, 5.4 s and 2.6 s on balance.
- **Memory.** On the 7 experiments where the Python implementation needs more than 1 GB, the serial Rust search needs 6.3 times less memory (from 4.8 to 8.1 times) and the parallel batch search 8.3 times less (from 5.0 to 20.8 times): for instance 10.73 GB, 1.45 GB and 0.52 GB on tictactoe.
- **Harder experiments.** Within 18 GB, the Python implementation could not finish 4 experiments. Both Rust searches solve mushroom-f in 8 s with 3.8 GB and prove the optimality of its Decision Tree. On krvskp, lymph and lymph-f, all three reach the memory limit; the Rust searches get there after many more iterations, and find better Decision Trees on lymph (0.8322, 0.8357 and 0.8392) and lymph-f (0.8154, 0.8189 and 0.8257).

| Dataset | Runtime (Python) | Runtime (Rust serial) | Runtime (Rust parallel) | Peak memory (Python) | Peak memory (Rust serial) | Peak memory (Rust parallel) | Objective (Python) | Objective (Rust serial) | Objective (Rust parallel) |
|---|---|---|---|---|---|---|---|---|---|
| monk1-o | 0.002 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.9000 | 0.9000 | 0.9000 |
| monk1 | 0.006 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.9400 | 0.9400 | 0.9400 |
| monk1-l | 0.003 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.9300 | 0.9300 | 0.9300 |
| monk1-f | 0.035 s | 0.002 s | 0.001 s | 0.18 GB | 0.18 GB | 0.18 GB | 0.9830 | 0.9830 | 0.9830 |
| monk2-o | 0.014 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.9550 | 0.9550 | 0.9550 |
| monk2 | 1.6 s | 0.063 s | 0.025 s | 0.51 GB | 0.21 GB | 0.20 GB | 0.9680 | 0.9680 | 0.9680 |
| monk2-f | 0.370 s | 0.020 s | 0.018 s | 0.22 GB | 0.18 GB | 0.18 GB | 0.9330 | 0.9330 | 0.9330 |
| monk3-o | 0.004 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.9870 | 0.9870 | 0.9870 |
| monk3 | 0.395 s | 0.014 s | 0.011 s | 0.29 GB | 0.19 GB | 0.18 GB | 0.9850 | 0.9850 | 0.9850 |
| monk3-f | 0.045 s | 0.002 s | 0.002 s | 0.19 GB | 0.18 GB | 0.18 GB | 0.9830 | 0.9830 | 0.9830 |
| tictactoe-o | 0.097 s | 0.002 s | 0.002 s | 0.18 GB | 0.18 GB | 0.18 GB | 0.7730 | 0.7730 | 0.7730 |
| tictactoe | 47.4 s | 3.2 s | 0.362 s | 10.73 GB | 1.45 GB | 0.52 GB | 0.8507 | 0.8507 | 0.8507 |
| tictactoe-f | 2.3 s | 0.097 s | 0.035 s | 0.72 GB | 0.23 GB | 0.21 GB | 0.8507 | 0.8507 | 0.8507 |
| careval-o | 0.012 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.8125 | 0.8125 | 0.8125 |
| careval | 19.3 s | 1.1 s | 0.353 s | 3.64 GB | 0.55 GB | 0.40 GB | 0.8527 | 0.8527 | 0.8527 |
| careval-f | 2.7 s | 0.122 s | 0.078 s | 0.58 GB | 0.22 GB | 0.22 GB | 0.7992 | 0.7992 | 0.7992 |
| nursery-o | 0.021 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.8221 | 0.8221 | 0.8221 |
| nursery | 13.3 s | 1.1 s | 0.260 s | 2.97 GB | 0.46 GB | 0.34 GB | 0.8127 | 0.8127 | 0.8127 |
| nursery-f | 2.2 s | 0.164 s | 0.052 s | 0.61 GB | 0.23 GB | 0.21 GB | 0.7726 | 0.7726 | 0.7726 |
| mushroom-o | 0.012 s | < 1 ms | < 1 ms | 0.19 GB | 0.19 GB | 0.19 GB | 0.9752 | 0.9752 | 0.9752 |
| mushroom | 45.5 s | 0.762 s | 0.752 s | 4.79 GB | 0.80 GB | 0.80 GB | 0.9552 | 0.9552 | 0.9552 |
| mushroom-f | 171.3 s † | 8.0 s | 7.9 s | 18.00 GB | 3.77 GB | 3.81 GB | 0.9452 † | 0.9452 | 0.9452 |
| krvskp | 95.4 s † | 131.4 s † | 58.1 s † | 18.00 GB | 17.93 GB | 18.00 GB | 0.9009 † | 0.9009 † | 0.9009 † |
| zoo-o | 0.104 s | 0.002 s | 0.002 s | 0.19 GB | 0.18 GB | 0.18 GB | 0.9930 | 0.9930 | 0.9930 |
| zoo | 3.7 s | 0.114 s | 0.100 s | 1.41 GB | 0.29 GB | 0.28 GB | 0.9920 | 0.9920 | 0.9920 |
| zoo-f | 0.215 s | 0.007 s | 0.007 s | 0.25 GB | 0.18 GB | 0.18 GB | 0.9920 | 0.9920 | 0.9920 |
| lymph-o | 1.7 s | 0.032 s | 0.030 s | 0.41 GB | 0.21 GB | 0.21 GB | 0.8527 | 0.8527 | 0.8527 |
| lymph | 65.7 s † | 44.3 s † | 36.0 s † | 18.00 GB | 15.97 GB | 17.17 GB | 0.8322 † | **0.8357** † | **0.8392** † |
| lymph-f | 61.4 s † | 60.6 s † | 57.4 s † | 18.00 GB | 16.07 GB | 17.01 GB | 0.8154 † | **0.8189** † | **0.8257** † |
| balance-o | 0.003 s | < 1 ms | < 1 ms | 0.18 GB | 0.18 GB | 0.18 GB | 0.7132 | 0.7132 | 0.7132 |
| balance | 75.9 s | 5.4 s | 2.6 s | 11.48 GB | 1.42 GB | 1.05 GB | 0.7692 | 0.7692 | 0.7692 |
| balance-f | 17.4 s | 1.1 s | 0.985 s | 1.89 GB | 0.37 GB | 0.38 GB | 0.6732 | 0.6732 | 0.6732 |
