"""
One run of Branches (Rust implementation of src/) on a data file of data/preprocessed with a depth limit, for
literati_compare.py: prints the progress lines of solve() and, at the end, a JSON line with the result (the format
of literati_run.py). The search is stopped at the time limit or the memory limit, and the best tree found so far is
reported.
"""
import sys, os, json, argparse, resource
from time import time
p = argparse.ArgumentParser()
p.add_argument('--path', required=True, help='Data file: integers separated by spaces, the class in the last column.')
p.add_argument('--encoding', required=True, help="'ordinal' (multiway splits), 'binary' or 'multi' (one-hot data).")
p.add_argument('--lambd', type=float, required=True)
p.add_argument('--max_depth', type=int, default=0, help='Maximum depth of the tree (leaves at depth <= max_depth); 0 for none.')
p.add_argument('--batch', type=int, default=-1, help='Batch size of the batch search, -1 for all the tips, 0 for the serial search.')
p.add_argument('--threads', type=int, default=4)
p.add_argument('--time_limit', type=float, default=300)
p.add_argument('--memory_limit_gb', type=float, default=None)
args = p.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches

data = np.genfromtxt(args.path, delimiter=' ', dtype=int)
alg = Branches(data, args.encoding, args.max_depth if args.max_depth > 0 else np.inf)
start = time()
iterations = alg.solve(args.lambd, n=None, print_iter=10000, time_limit=args.time_limit, memory_limit=args.memory_limit_gb, batch=args.batch, threads=args.threads)
runtime = time() - start
branches, splits = alg.lattice.infer()
acc = float(((alg.predict(data[:, :-1]) == data[:, -1]).sum()) / alg.n_total)


def compact_leaves(root):
    """Leaves of the compact tree (plot_tree(compact=True)): at every split, the categories whose subtrees are identical,
    predictions included, are grouped into one child. Equal to the number of leaves for binary trees."""
    memo = {}

    def visit(node):
        # (signature of the subtree, leaves of its compact form)
        if id(node) in memo:
            return memo[id(node)]
        if node.attribute_opt is None:
            result = (('leaf', node.pred), 1)
        else:
            children = [visit(c) for c in node.children]
            distinct = {}
            for signature, leaves in children:
                distinct.setdefault(signature, leaves)
            result = (('split', node.attribute_opt, tuple(s for s, _ in children)), sum(distinct.values()))
        memo[id(node)] = result
        return result

    return visit(root)[1]

print(json.dumps(dict(completed=bool(alg.lattice.root.complete), stopped_by_memory=(alg.status == 'memory'), iterations=iterations, runtime=runtime,
                      objective=acc - args.lambd * splits, accuracy=acc, splits=splits, leaves=len(branches), leaves_compact=compact_leaves(alg.lattice.tree()),
                      depth=max(b.depth for b in branches),
                      nodes=len(alg.dict_branches), max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3)), flush=True)
os._exit(0)   # Skip the teardown of the search graph.
