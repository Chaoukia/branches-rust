"""
One run of an optimal decision tree baseline of the Literati paper, for literati_compare.py: prints a JSON line with the
result, in the format of branches_run.py and literati_run.py. Run it with the Python of the baselines' virtualenv
(benchmarks/output/baselines-venv, see benchmarks/README.md).

Methods (their objectives were checked against the proven optima of Branches, see benchmarks/README.md):
  streed   STreeD (van der Linden et al., NeurIPS 2023; package pystreed), task cost-complex-accuracy: accuracy minus
           cost_complexity per branching node, the objective of Branches (cost_complexity = lambd). Optimal for the
           given binary features; is_optimal reported by the solver.
  contree  ConTree (Brita et al., AAAI 2025; package pycontree): misclassification plus complexity_cost per branching
           node, the same objective (complexity_cost = lambd), on numerical features with all their thresholds. No
           optimality flag: a run is counted as proven when it ends before its time limit.
  dl85     DL8.5 (Aglin et al., AAAI 2020; package pydl8.5): misclassification under the depth limit only, as in the
           Literati paper (its custom error functions do not optimise a penalised objective, and the fast one crashes):
           one tree per depth, lambd is ignored. Proven unless timeout_.
  dpdt     DPDT (Kohler et al., KDD 2025; DPDTreeEstimator): dynamic programming over the CART thresholds of every node
           (cart_nodes_list, 16 thresholds per node as in the Literati paper), with a reward zeta <= 0 per test weighted
           by the share of examples reaching it, i.e. a penalty on the average number of tests per example, not per
           split. One fit returns a tree for every zeta of --zetas: the method's own front; lambd is ignored. No time
           limit of its own (literati_compare.py stops it); proven when it ends.

Other baselines, beyond those of the Literati paper:
  gosdt         GOSDT (Lin et al., ICML 2020; package gosdt 1.x, one worker): misclassification rate plus regularization
                per leaf, the objective of Branches up to a constant (leaves = splits + 1; regularization = lambd,
                allow_small_reg so that lambd < 1/n is accepted), on binary features. depth_budget counts the splits
                (a root alone has depth 0). Proven when the solver converges.
  gosdt-guess   GOSDT with the guesses of McTavish et al. (AAAI 2022), on numerical features: thresholds guessed by a
                boosted model (ThresholdGuessBinarizer, 40 stumps) and its predictions as reference labels (y_ref) for
                the lower bounds. Exact over the guessed thresholds only when y_ref changes no bound: a run that converges
                is counted complete, not proven optimal over all trees.
                When the boosted model misses a class (wilt), GOSDT refuses its labels: the
                guessed thresholds are used without them (record field reference_labels).
  licketysplit  LicketySPLIT (Babbar et al., ICML 2025; package licketysplit): the polynomial-time variant of SPLIT
                (lookahead 1), lambda_leaf = lambd per leaf, the GOSDT objective; near-optimal, not proven. No time
                limit of its own (literati_compare.py stops it); complete when it ends.
  split         SPLIT (Babbar et al., ICML 2025; package split of github.com/VarunBabbar/SPLIT-ICML): GOSDT optimal up
                to a lookahead depth (SPLIT_LOOKAHEAD), greedy below it, then each leaf of the lookahead tree refined by
                GOSDT; reg = lambd per leaf, the GOSDT objective. Near-optimal, not proven. Binary features, two classes
                only. Complete when it ends before its time limit.
  lds-dl85      LDS-DL8.5 (Kiossou et al., ECML PKDD 2022; package pytrees-rs): DL8.5 with limited discrepancy search,
                anytime and complete (DiscrepancyRule, budget + 1 per restart, features ranked by information gain):
                misclassification under the depth limit only, as dl85 and as in the Literati paper. A penalty through
                DL8.5's custom leaf error (misclassified examples plus lambd * n per leaf) does not give the optimum of
                Branches (monk1, depth 4: a full tree of 15 leaves where a tree of 7 leaves has the same accuracy):
                one tree per depth, lambd is ignored. Proven when status_ is optimal.
  ca-dl85       CA-DL8.5 (Kiossou and Schaus, IDA 2026; pytrees-rs), the complete anytime beam search with the Top-k
                rule and Luby steps (CA-DL8.5 with the discrepancy rule is lds-dl85); the same objective.
  blossom       Blossom (Demirovic, Hebrard and Jean, ICML 2023; command-line solver bin/blossom of
                benchmarks/output/blossom): anytime depth-first search, misclassification under the depth limit only
                (no penalty): one tree per depth, lambd is ignored. Binary features, two classes only.
  cart          CART (scikit-learn, Gini, grown to the depth limit), then pruned optimally for the objective of Branches
                (bottom-up: a node becomes a leaf when its errors / n are at most those of its subtrees plus lambd per
                split): the greedy reference. Not optimal; complete when it ends.

Usage: baselines-venv/bin/python benchmarks/baselines_run.py --method streed --path data.txt --lambd 0.005 --max_depth 4 --time_limit 60
"""
import os, json, time, argparse, resource, warnings, subprocess, tempfile, re
p = argparse.ArgumentParser()
p.add_argument('--method', required=True, choices=['streed', 'contree', 'dl85', 'dpdt', 'gosdt', 'gosdt-guess', 'licketysplit', 'split', 'lds-dl85',
                                                   'ca-dl85', 'blossom', 'cart'])
p.add_argument('--path', required=True, help='Data file: numbers separated by spaces, the class (an integer) in the last column.')
p.add_argument('--lambd', type=float, default=0.0, help='Penalty per split (per leaf for gosdt, gosdt-guess, licketysplit and split: the same optimum); ignored by dl85, lds-dl85, ca-dl85, dpdt and blossom.')
p.add_argument('--max_depth', type=int, required=True)
p.add_argument('--time_limit', type=float, default=300)
p.add_argument('--zetas', type=float, nargs='+', default=[0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
               help='dpdt: penalties per test (as positive numbers; zeta = -value).')
args = p.parse_args()
warnings.simplefilter('ignore')
import numpy as np

data = np.loadtxt(args.path)
X, y = data[:, :-1], data[:, -1].astype(int)
binary = bool(np.isin(X, (0, 1)).all())
D, lam = args.max_depth, args.lambd
BLOSSOM = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'blossom', 'bin', 'blossom')
LS_DEPTH_OFFSET = 0          # LicketySPLIT's depth_budget for a depth limit D: D + LS_DEPTH_OFFSET (checked on the trees).
SPLIT_DEPTH_OFFSET = 1       # SPLIT's full_depth_budget for a depth limit D: D + 1 (checked: D alone gives trees of depth D - 1).
SPLIT_LOOKAHEAD = 3          # SPLIT's lookahead_depth_budget, the package's default.


def dl85_leaves(t):
    return 1 if 'value' in t else dl85_leaves(t['left']) + dl85_leaves(t['right'])


trees = None   # dpdt: one tree per zeta.
extra = {}     # Fields of the record specific to a method (solver status).


def no_tree(**fields):
    """A run stopped before it found a tree: recorded as a timeout without a tree."""
    print(json.dumps(dict(completed=False, stopped_by_memory=False, runtime=time.time() - start, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
                          **fields)), flush=True)
    os._exit(0)


def gosdt_leaves(node):
    return 1 if not hasattr(node, 'feature') else gosdt_leaves(node.left_child) + gosdt_leaves(node.right_child)


def gosdt_fit(Xb, y_ref=None):
    """GOSDT on the binary features Xb: predictions, leaves, converged."""
    from gosdt import GOSDTClassifier
    clf = GOSDTClassifier(regularization=lam, allow_small_reg=True, depth_budget=D, time_limit=max(1, int(args.time_limit)), worker_limit=1, verbose=False)
    try:
        clf.fit(Xb, y, y_ref=y_ref)
    except RuntimeError as e:   # No tree within the time limit.
        no_tree(solver_status=str(e)[:200])
    status = str(clf.result_.status).split('.')[-1]
    extra['solver_status'] = status
    # The tree's own predict: the classifier's passes force_all_finite to check_array, removed in scikit-learn 1.8.
    return clf.trees_[0].predict(np.asarray(Xb, dtype=bool)), gosdt_leaves(clf.trees_[0].tree), status == 'CONVERGED'


start = time.time()
if args.method == 'streed':
    from pystreed import STreeDClassifier
    clf = STreeDClassifier(optimization_task='cost-complex-accuracy', cost_complexity=lam, max_depth=D, time_limit=args.time_limit)
    clf.fit(X.astype(int) if binary else X, y)
    runtime = time.time() - start
    pred, leaves, completed = clf.predict(X.astype(int) if binary else X), clf.get_n_leaves(), bool(clf.fit_result.is_optimal())   # A method of the solver result.
elif args.method == 'contree':
    from pycontree import ConTree
    clf = ConTree(max_depth=D, complexity_cost=lam, time_limit=args.time_limit)
    clf.fit(X, y)
    runtime = time.time() - start
    pred, leaves, completed = clf.predict(X), clf.get_num_leaf_nodes(), runtime < 0.99 * args.time_limit
elif args.method == 'dl85':
    from pydl85 import DL85Classifier
    assert binary, 'DL8.5 needs binary features.'
    clf = DL85Classifier(max_depth=D, time_limit=args.time_limit)
    clf.fit(X.astype(np.int32), y)
    runtime = time.time() - start
    pred, leaves, completed = clf.predict(X.astype(np.int32)), dl85_leaves(clf.tree_), not clf.timeout_
    lam = 0.0
elif args.method == 'dpdt':
    import dpdt.dpdt_classifier as dc
    zetas = np.array([-z for z in args.zetas], dtype=np.float64)
    real = dc.np.linspace
    dc.np.linspace = lambda *a, **k: zetas   # DPDTreeClassifier sets its zetas with np.linspace(-1, 0, max_nb_trees).
    try:
        clf = dc.DPDTreeClassifier(max_depth=D, max_nb_trees=len(zetas), cart_nodes_list=[17] * D, random_state=0)
        clf.fit(X, y)
    finally:
        dc.np.linspace = real
    runtime = time.time() - start
    trees = []
    for z in range(len(zetas)):
        acc = float((clf._predict_zeta(X, z)[0] == y).mean())   # Labels of the tree of zeta index z.
        n_leaves = int((clf.trees_[z]['feature'] == -1).sum())
        trees.append(dict(zeta=float(args.zetas[z]), accuracy=acc, leaves=n_leaves, splits=n_leaves - 1))
    best = max(trees, key=lambda t: (t['accuracy'], -t['leaves']))
    pred, leaves, completed = None, best['leaves'], True
    lam = 0.0
elif args.method == 'gosdt':
    assert binary, 'GOSDT needs binary features.'
    pred, leaves, completed = gosdt_fit(X.astype(bool))
    runtime = time.time() - start
elif args.method == 'gosdt-guess':
    import pandas as pd
    from gosdt import ThresholdGuessBinarizer
    from sklearn.ensemble import GradientBoostingClassifier
    enc = ThresholdGuessBinarizer(n_estimators=40, max_depth=1, random_state=2021)
    enc.set_output(transform='pandas')
    Xg = enc.fit_transform(pd.DataFrame(X, columns=['x%d' % j for j in range(X.shape[1])]), y)
    y_ref = GradientBoostingClassifier(n_estimators=40, max_depth=1, random_state=42).fit(Xg, y).predict(Xg)
    extra['guessed_features'] = int(Xg.shape[1])
    if set(np.unique(y_ref)) != set(np.unique(y)):   # GOSDT rejects reference labels missing a class (wilt: the boosted
        y_ref = None                                   # model predicts the majority class only): guessed thresholds only.
    extra['reference_labels'] = y_ref is not None
    pred, leaves, completed = gosdt_fit(Xg, y_ref=y_ref)
    runtime = time.time() - start
elif args.method == 'licketysplit':
    from licketysplit import LicketySPLITClassifier
    assert binary, 'LicketySPLIT needs binary features.'
    classes, yi = np.unique(y, return_inverse=True)   # Labels 0..C-1.
    clf = LicketySPLITClassifier(lambda_leaf=lam, depth_budget=D + LS_DEPTH_OFFSET, lookahead_k=1)
    clf.fit(X.astype(np.uint8), yi)
    runtime = time.time() - start
    paths = clf.leaf_paths()
    pred, leaves, completed = classes[clf.predict(X.astype(np.uint8))], len(paths), True
    extra['depth'] = max(map(len, paths))
elif args.method == 'split':
    import pandas as pd
    from split import SPLIT
    assert binary, 'SPLIT needs binary features.'
    classes, yi = np.unique(y, return_inverse=True)
    assert len(classes) == 2, 'SPLIT handles two classes only.'
    Xd = pd.DataFrame(X.astype(int), columns=['x%d' % j for j in range(X.shape[1])])
    clf = SPLIT(lookahead_depth_budget=SPLIT_LOOKAHEAD, reg=lam, full_depth_budget=D + SPLIT_DEPTH_OFFSET, time_limit=max(1, int(args.time_limit)),
                binarize=False, verbose=False)
    clf.fit(Xd, yi)
    runtime = time.time() - start
    tree = clf.tree if clf.tree is not None else clf.clf.trees_[0].tree   # No leaf refinement: the lookahead tree.

    def depth_of(node):
        return 0 if not hasattr(node, 'feature') else 1 + max(depth_of(node.left_child), depth_of(node.right_child))

    pred, leaves, completed = classes[np.asarray(clf.predict(Xd)).astype(int)], gosdt_leaves(tree), runtime < 0.99 * args.time_limit
    extra['depth'] = depth_of(tree)
elif args.method in ('lds-dl85', 'ca-dl85'):
    from pytrees import DL85Classifier
    from pytrees.rules import DiscrepancyRule, TopKRule
    assert binary, 'DL8.5 needs binary features.'
    rule = dict(discrepancy=DiscrepancyRule()) if args.method == 'lds-dl85' else dict(topk=TopKRule(step_strategy='luby'))
    clf = DL85Classifier(max_depth=D, max_time=args.time_limit, heuristic='information_gain', **rule)
    clf.fit(X, y)
    runtime = time.time() - start
    if clf.tree_ is None:
        no_tree(solver_status=clf.status_)
    extra['solver_status'] = clf.status_
    pred, leaves, completed = clf.predict(X), clf.tree_.n_leaves, clf.status_ == 'optimal'
    lam = 0.0
elif args.method == 'blossom':
    assert binary, 'Blossom needs binary features.'
    classes, yi = np.unique(y, return_inverse=True)
    assert len(classes) == 2, 'Blossom handles two classes only.'
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:   # Classes 0 and 1, in the last column.
        np.savetxt(f, np.column_stack([X.astype(int), yi]), fmt='%d')
    out = subprocess.run([BLOSSOM, f.name, '--max_depth', str(D), '--time', str(args.time_limit), '--print_sol'], capture_output=True, text=True).stdout
    os.unlink(f.name)
    runtime = time.time() - start
    best = [l for l in out.splitlines() if l.startswith('d accuracy=')]
    if not best:
        no_tree(solver_output=out[-500:])
    fields = dict(re.findall(r'(\w+)=\s*([\d.]+)', best[-1]))
    extra['blossom_size'] = int(fields['size'])
    completed = '[optimal]' in out
    accuracy = 1 - int(fields['error']) / len(y)   # Its printed accuracy has 4 digits.
    pred, leaves = None, (int(fields['size']) + 1) // 2   # Blossom's size counts every node, tests and leaves.
    lam = 0.0
elif args.method == 'cart':
    from sklearn.tree import DecisionTreeClassifier
    t = DecisionTreeClassifier(max_depth=D, random_state=0).fit(X, y).tree_
    n = len(y)
    counts = t.value[:, 0, :] * t.weighted_n_node_samples[:, None]   # Class counts of every node (value holds fractions).
    errors = np.rint(counts.sum(1) - counts.max(1))

    def prune(node):
        """Best subtree of `node` for errors / n + lambd * splits: (cost, misclassified, leaves); keeps the node's split
        only if it lowers the cost."""
        leaf = (errors[node] / n, errors[node], 1)
        l, r = t.children_left[node], t.children_right[node]
        if l == -1:
            return leaf
        a, b = prune(l), prune(r)
        split = (a[0] + b[0] + lam, a[1] + b[1], a[2] + b[2])
        return split if split[0] < leaf[0] - 1e-12 else leaf

    _, err, leaves = prune(0)
    runtime = time.time() - start
    pred, completed = None, True
    best = dict(accuracy=1 - err / n)

if args.method == 'blossom':
    pass   # accuracy from Blossom's own count of errors.
else:
    accuracy = float((pred == y).mean()) if pred is not None else best['accuracy']
splits = leaves - 1
print(json.dumps(dict(completed=bool(completed), stopped_by_memory=False, runtime=runtime, objective=accuracy - lam * splits, accuracy=accuracy,
                      splits=int(splits), leaves=int(leaves), trees=trees, **extra, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3)), flush=True)
os._exit(0)
