"""
One run of Literati (Upadhya and Cohen, "Literati: Towards Anytime Optimal Shape Generalized Trees via AO*", NeurIPS
2026; https://github.com/upadhyan/literati) on a data file of data/preprocessed, for literati_compare.py: prints the
progress of nothing (Literati is silent) and, at the end, a JSON line with the result, in the format of branches_run.py.

Run it with the Python of the virtualenv where Literati is installed (benchmarks/output/literati-venv, see
benchmarks/README.md). The objective is the one of Branches, accuracy - lambd * splits (Literati's penalty lambda_ is
also per internal node and per sample, so the two lambdas are the same number). Literati's memory guard stops the
search above --memory_limit_gb and returns the best tree found so far (the clone in benchmarks/output/literati is
patched to read the physical footprint on macOS); Literati disables its "CART completion" of states whenever a memory
limit is set, which is its default (memory_limit=0.999).
"""
import os, json, argparse, resource, warnings
from time import time
p = argparse.ArgumentParser()
p.add_argument('--path', required=True, help='Data file: numbers separated by spaces, the class (an integer) in the last column.')
p.add_argument('--lambd', type=float, required=True, help='Penalty per internal node (Literati: lambda_), 0 for none.')
p.add_argument('--max_depth', type=int, required=True)
p.add_argument('--max_order', type=int, default=1, help='Literati: shape complexity K (1: threshold splits).')
p.add_argument('--discretizer', default='multivariate', help='Literati: multivariate (CART-based, the paper) or univariate (per feature).')
p.add_argument('--n_candidates', type=int, default=16, help='Literati: candidate thresholds per node (B_d), at every depth.')
p.add_argument('--time_limit', type=float, default=300)
p.add_argument('--memory_limit_gb', type=float, required=True)
args = p.parse_args()
import numpy as np
from literati import LiteratiClassifier

data = np.loadtxt(args.path, dtype=np.float64)
X, y = np.ascontiguousarray(data[:, :-1]), data[:, -1].astype(int)
clf = LiteratiClassifier(max_depth=args.max_depth, lambda_=args.lambd, alpha_=0.0, max_order=args.max_order, time_limit=args.time_limit,
                         n_candidates_list=args.n_candidates, discretizer=args.discretizer, memory_limit=args.memory_limit_gb * 1024)
start = time()
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    clf.fit(X, y)
runtime = time() - start
acc = float((clf.predict(X) == y).mean())
nodes = clf.export_tree()
leaves = sum(1 for n in nodes if n['is_leaf'])
splits = len(nodes) - leaves
depth = max(n['depth'] for n in nodes)
print(json.dumps(dict(completed=bool(clf.is_solved()), stopped_by_memory=bool(clf.terminated_by_memory), iterations=clf.iterations_run(), runtime=runtime,
                      search_time=clf.total_time(), objective=acc - args.lambd * splits, accuracy=acc, splits=splits, leaves=leaves, depth=depth,
                      root_primal=clf.root_primal(), root_dual=clf.root_dual(), max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3)), flush=True)
os._exit(0)
