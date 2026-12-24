"""
Run one experiment exactly as experiments.py does (no maximum number of iterations unless --n is given, time_limit=300), printing the
progress lines of solve() and, at the end, a JSON line with the result and the peak RSS of the process.

With --memory_limit_gb, the search is stopped once the physical footprint of the process exceeds the limit (checked
every 100 iterations, between two iterations, so that the search graph is intact), and the best Decision Tree found so
far is returned, as when the time limit is reached. This works with any implementation, original or current, by
wrapping the select() method of the lattice, called once at the start of every iteration; the Rust implementation
checks the limit itself, at the same iterations (solve's memory_limit).
"""
import sys, os, json, argparse, resource
from time import time
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--name', required=True)
p.add_argument('--n', type=int, default=None, help='Maximum number of iterations; none by default, as experiments.py.')
p.add_argument('--memory_limit_gb', type=float, default=None, help='Stop the search, as at the time limit, above this physical footprint.')
p.add_argument('--batch', type=int, default=None, help='Batch search (Rust implementation): batch size, -1 for all the tips.')
p.add_argument('--threads', type=int, default=0, help='Threads of the batch search (0: as many as cores).')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, args.src); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples'))
import numpy as np
from branches import Branches
from experiments import arguments
assert os.path.abspath(sys.modules['branches'].__file__).startswith(args.src)
a = arguments[args.name]
n = args.n if args.n is not None else 10**15   # No maximum in practice; an int, which the Python implementation also accepts.
data = np.genfromtxt('../data/preprocessed/' + args.name + '.txt', delimiter=' ', dtype=int)
alg = Branches(data, a['encoding'])


class MemoryLimit(Exception):
    pass


import ctypes, ctypes.util
libproc = ctypes.CDLL(ctypes.util.find_library('proc') or '/usr/lib/libproc.dylib') if sys.platform == 'darwin' else None
rusage = (ctypes.c_uint64 * 64)()


def footprint():
    """Physical footprint of this process (macOS), compressed memory included; None elsewhere."""
    if libproc is None or libproc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(rusage)) != 0:
        return None
    return rusage[2 + 7]    # rusage_info_v2.ri_phys_footprint


selects = [0]
rust = hasattr(alg, 'search')   # The Rust implementation checks the memory limit itself, every 100 iterations.
if args.memory_limit_gb and not rust:
    limit, select = args.memory_limit_gb * 1024**3, alg.lattice.select

    def select_checked():
        selects[0] += 1
        if selects[0] % 100 == 0 and footprint() > limit:
            raise MemoryLimit   # Before the iteration starts: the search graph is intact.
        return select()

    alg.lattice.select = select_checked

start = time()
stopped = False
try:
    if rust:
        batch = {} if args.batch is None else dict(batch=args.batch, threads=args.threads)
        iterations = alg.solve(a['lambd'], n=n, print_iter=a['print_iter'], time_limit=300, memory_limit=args.memory_limit_gb, **batch)
        stopped = (alg.status == 'memory')
    else:
        iterations = alg.solve(a['lambd'], n=n, print_iter=a['print_iter'], time_limit=300)   # Progress lines: 'Iteration N'.
except MemoryLimit:
    stopped, iterations = True, selects[0] - 1    # Iterations completed before the stop.
runtime = time() - start
branches, splits = alg.lattice.infer()
depth = max(b.depth for b in branches)
acc = float(((alg.predict(data[:, :-1]) == data[:, -1]).sum()) / alg.n_total)
print(json.dumps(dict(name=args.name, completed=bool(alg.lattice.root.complete), stopped_by_memory=stopped, iterations=iterations, n=args.n,
                      runtime=runtime, objective=acc - a['lambd'] * splits, accuracy=acc, splits=splits, leaves=len(branches),
                      depth=depth, nodes=len(alg.dict_branches), max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
                      footprint_gb=(footprint() or 0) / 1024**3)), flush=True)   # Footprint at the end: the search graph is still in memory.
os._exit(0)   # Skip the teardown of a search graph of up to tens of GB.
