"""
Comparison of Literati (Upadhya and Cohen, NeurIPS 2026) with Branches on the datasets of src/experiments.py, over a
grid of depth limits and penalties lambda, with the categorical features one-hot encoded as in the Literati paper
(files name.txt of data/preprocessed) and, for the multiway splits of Branches, ordinally encoded (name-o.txt).

Methods:
  branches-binary    Branches on one-hot data, batch search with all the tips, 4 threads.
  branches-multiway  Branches on ordinally encoded data (multiway splits), same search.
  branches-1thread   branches-binary on one thread (batch search with all the tips, the fastest search of Branches on
                     one thread): the setting of the baselines, which all run on one thread.
  literati           Literati as in the paper: CART-based (multivariate) discretization with B_d = 16 candidate
                     thresholds per node at every depth, threshold splits (K = 1), on one-hot data.
  literati-uni       Literati with its univariate discretizer: every one-hot feature is a candidate at every node (the
                     search space of branches-binary).
  literati-ord       Literati on ordinally encoded data with shape functions of complexity K = 3 (a split sends up to
                     two intervals of category codes to one side), univariate discretizer.
  literati-prequant  (--suite literati) Literati on the data binarised for Branches, univariate discretizer: the
                     search space of branches-binary.
  branches-adaptive  (--suite literati) The standalone experiment benchmarks/adaptive: the serial search of Branches
                     with Literati's adaptive discretization (16 CART thresholds per node), on the numerical features:
                     the search space of literati. Build it first: cargo build --release --manifest-path benchmarks/adaptive/Cargo.toml
  branches-hybrid    The standalone experiment benchmarks/hybrid: the batch search of branches-binary (4 threads) up to 2
                     GB below the memory limit, then depth-first search at the tips of its best partial solution tree,
                     the tips solved in parallel round after round until the root is complete (exact) or the time limit.
                     Build it first: cargo build --release --manifest-path benchmarks/hybrid/Cargo.toml
  branches-textbook  Textbook AO* (benchmarks/hybrid/src/textbook.rs) on one-hot or 16-quantile data, one thread: children
                     created when first reached, one tip per iteration, the child of a split with the largest gap
                     between its bounds. Same bounds as Branches; stopped at the memory limit.
  branches-textbook-hybrid  The textbook AO* with branches identified by a hash of their examples and depth, up to 2 GB
                     below the memory limit, then rounds of depth-first search at the tips of its best partial solution
                     tree on --threads threads (as branches-hybrid), until its root is complete or the time limit.
  branches-hybrid-core  Hybrid Branches as implemented in rust/ on the branch hybrid-branches (its command-line runner,
                     copied to benchmarks/output/branches-hybrid-core), default options: example keys, the gap rule,
                     the switch to depth-first search 2 GB below the limit on --threads threads, greedy completion.
  branches-dfs       Depth-first branch and bound with Branches' bound and example keys, one thread, a memo of 1 GB.
  branches-adaptive-textbook  (--suite literati) The same textbook AO* with the adaptive discretization of
                     branches-adaptive (benchmarks/adaptive/src/textbook.rs), one thread.
  branches-quantile  (--suite literati) The same search with the 16 quantiles of every feature over the examples of
                     each branch as its candidate splits (the paper's binarisation, made conditional on the branch).

Optimal baselines of the Literati paper (benchmarks/baselines_run.py, in the virtualenv of --baselines_python):
  streed             STreeD, accuracy minus lambda per split, on one-hot or 16-quantile binarised data.
  contree            ConTree, the same objective, on one-hot data; on the numerical features of the Literati datasets
                     without penalty (its penalty crashes there at depth 3 and more): one tree per depth.
  dl85               DL8.5, accuracy under the depth limit only (no penalty): one tree per depth, binary data.
  dpdt               DPDT, CART thresholds per node, a penalty per test weighted by the examples reaching it: one fit per
                     depth returns its own front (trees for a grid of penalties); numerical features on the Literati
                     datasets. It has no time limit: the run is stopped at the time limit plus a minute.
Other baselines (benchmarks/baselines_run.py, same virtualenv; see its docstring):
  gosdt              GOSDT, the same objective (penalty per leaf), on one-hot or 16-quantile binarised data.
  gosdt-guess        (--suite literati) GOSDT with threshold guessing and reference labels from a boosted model, on the
                     numerical features.
  licketysplit       LicketySPLIT (near-optimal, SPLIT with lookahead 1), the same objective, binary data.
  split              SPLIT (GOSDT up to a lookahead depth, greedy below, leaves refined by GOSDT), the same objective,
                     binary data, datasets with two classes only. Install it first (benchmarks/README.md).
  lds-dl85, ca-dl85  Anytime DL8.5 (limited discrepancy search; complete anytime beam search with the Top-k rule),
                     accuracy under the depth limit only: one tree per depth, binary data.
  blossom            Blossom, accuracy under the depth limit only: one tree per depth, binary data, datasets with two
                     classes only. Build it first (benchmarks/README.md).
  cart               CART grown to the depth limit and pruned optimally for the objective of Branches: one-hot data, the
                     numerical features on the Literati datasets.
Methods with one run per depth (dl85, lds-dl85, ca-dl85, dpdt, blossom, contree on the Literati datasets) are recorded
with lambda 0.

With --suite literati, the datasets are those of the Literati paper (benchmarks/literati_data.py, training split of
fold 0): Literati reads the numerical features (<name>.txt) and Branches their binarisation with 16 quantiles per
feature (<name>-q16.txt), as the paper did for Branches.

Every run is its own process, with a time limit, and a memory limit at which the search is stopped and the best tree
found so far is reported (both implementations check it themselves); the parent samples the physical footprint of the
process every second for its peak memory and kills a run exceeding the limit by 2 GB. One JSON line per run goes to
--out (records of a rerun of the same run replace nothing: use --resume to skip the runs already recorded). A progress
bar shows the runs done, the elapsed time and an ETA from the durations of the runs done (per method), or of a previous
run of the comparison with --eta_from.

Literati must be installed in its own virtualenv (--literati_python), see benchmarks/README.md.

Usage: uv run python benchmarks/literati_compare.py --out benchmarks/output/literati_compare.jsonl --limit_gb 18
           [--methods ...] [--lambdas 0 0.001 0.005 0.01] [--depths 3 4 5 6] [--resume] [--names ...]
"""
import os, sys, json, time, ctypes, ctypes.util, subprocess, argparse, tempfile
p = argparse.ArgumentParser()
p.add_argument('--out', required=True); p.add_argument('--limit_gb', type=float, default=18); p.add_argument('--time_limit', type=float, default=300)
p.add_argument('--methods', nargs='+', default=['branches-binary', 'branches-multiway', 'literati', 'literati-uni', 'literati-ord'])
p.add_argument('--lambdas', nargs='+', type=float, default=[0, 0.001, 0.005, 0.01])
p.add_argument('--depths', nargs='+', type=int, default=[3, 4, 5, 6], help='Depth limits; 0 for none (Branches only).')
p.add_argument('--threads', type=int, default=4, help='Threads of Branches (batch search) and of Literati (RAYON_NUM_THREADS).')
p.add_argument('--literati_python', default=None, help='Python of the Literati virtualenv (default: benchmarks/output/literati-venv/bin/python).')
p.add_argument('--baselines_python', default=None, help='Python of the baselines\' virtualenv (default: benchmarks/output/baselines-venv/bin/python).')
p.add_argument('--grace', type=float, default=60, help='Runs still alive this many seconds after the time limit are stopped (status timeout, no tree).')
p.add_argument('--resume', action='store_true', help='Skip the runs already recorded in --out.')
p.add_argument('--retry_errors', action='store_true', help='With --resume, rerun the runs whose last record is an error (the new record replaces it in the reports).')
p.add_argument('--eta_from', default=None)
p.add_argument('--names', nargs='+', default=None, help='Datasets (default: the 11 datasets of src/experiments.py, or those of benchmarks/literati_data.py).')
p.add_argument('--suite', default='ours', choices=['ours', 'literati'], help="Datasets: 'ours' (data/preprocessed) or 'literati' (benchmarks/output/literati_data).")
args = p.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(B)
sys.path.insert(0, os.path.join(R, 'src'))
from experiments import arguments

DATASETS = ['monk1', 'monk2', 'monk3', 'zoo', 'tictactoe', 'balance', 'careval', 'lymph', 'nursery', 'mushroom', 'krvskp']
METHODS = {'branches-binary': dict(data='onehot', runner='branches'),
           'branches-1thread': dict(data='onehot', runner='branches', threads=1),
           'branches-multiway': dict(data='ordinal', runner='branches'),
           'literati': dict(data='onehot', runner='literati', discretizer='multivariate', max_order=1),
           'literati-uni': dict(data='onehot', runner='literati', discretizer='univariate', max_order=1),
           'literati-ord': dict(data='ordinal', runner='literati', discretizer='univariate', max_order=3),
           'literati-prequant': dict(data='onehot', runner='literati', discretizer='univariate', max_order=1),
           'branches-adaptive': dict(data='raw', runner='adaptive', discretizer='cart'),
           'branches-quantile': dict(data='raw', runner='adaptive', discretizer='quantile'),
           'streed': dict(data='onehot', runner='baseline'),
           'contree': dict(data='onehot', runner='baseline', suite_data='raw'),
           'dl85': dict(data='onehot', runner='baseline'),
           'dpdt': dict(data='onehot', runner='baseline', suite_data='raw'),
           'gosdt': dict(data='onehot', runner='baseline'),
           'gosdt-guess': dict(data='onehot', runner='baseline', suite_data='raw', suites=('literati',)),
           'licketysplit': dict(data='onehot', runner='baseline'),
           'split': dict(data='onehot', runner='baseline', two_classes=True),
           'branches-hybrid': dict(data='onehot', runner='hybrid'),
           'branches-textbook': dict(data='onehot', runner='textbook'),
           'branches-textbook-hybrid': dict(data='onehot', runner='thybrid'),
           'branches-dfs': dict(data='onehot', runner='dfs'),
           'branches-hybrid-core': dict(data='onehot', runner='core'),
           'branches-adaptive-textbook': dict(data='raw', runner='adaptive', discretizer='cart', search='textbook', suites=('literati',)),
           'lds-dl85': dict(data='onehot', runner='baseline'),
           'ca-dl85': dict(data='onehot', runner='baseline'),
           'blossom': dict(data='onehot', runner='baseline', two_classes=True),
           'cart': dict(data='onehot', runner='baseline', suite_data='raw')}
ADAPTIVE = os.path.join(B, 'adaptive', 'target', 'release', 'adaptive')
HYBRID = os.path.join(B, 'hybrid', 'target', 'release', 'hybrid')
CORE = os.path.join(B, 'output', 'branches-hybrid-core')   # The command-line runner of rust/ on the branch hybrid-branches (copied).
LITERATI_DATA = os.path.join(B, 'output', 'literati_data')
STOP = os.path.join(B, 'output', 'STOP')   # While this file exists, no new run starts (the run in progress ends normally).
if args.suite == 'literati':
    stats = json.load(open(os.path.join(LITERATI_DATA, 'datasets.json')))
    DATASETS = sorted(stats, key=lambda n: stats[n]['samples'] * stats[n]['binarised_features'])
    if args.methods == p.get_default('methods'):
        args.methods = ['branches-binary', 'literati', 'literati-prequant']
literati_python = args.literati_python or os.path.join(B, 'output', 'literati-venv', 'bin', 'python')
if any(METHODS[m]['runner'] == 'literati' for m in args.methods) and not os.path.exists(literati_python):
    sys.exit('Literati is not installed: %s not found (see benchmarks/README.md).' % literati_python)
baselines_python = args.baselines_python or os.path.join(B, 'output', 'baselines-venv', 'bin', 'python')
if any(METHODS[m]['runner'] == 'baseline' for m in args.methods) and not os.path.exists(baselines_python):
    sys.exit('The baselines are not installed: %s not found (see benchmarks/README.md).' % baselines_python)
if 'blossom' in args.methods and not os.path.exists(os.path.join(B, 'output', 'blossom', 'bin', 'blossom')):
    sys.exit('Blossom is not built: benchmarks/output/blossom/bin/blossom not found (see benchmarks/README.md).')
if any(METHODS[m]['runner'] == 'adaptive' for m in args.methods) and not os.path.exists(ADAPTIVE):
    sys.exit('The adaptive search is not built: cargo build --release --manifest-path benchmarks/adaptive/Cargo.toml')
if any(METHODS[m]['runner'] in ('hybrid', 'textbook', 'thybrid', 'dfs') for m in args.methods) and not os.path.exists(HYBRID):
    sys.exit('The hybrid search is not built: cargo build --release --manifest-path benchmarks/hybrid/Cargo.toml')


def data_file(name, kind):
    """kind: 'onehot' (one-hot, or binarised, data), 'ordinal' (ordinally encoded), 'raw' (numerical features, Literati)."""
    if args.suite == 'literati':
        return os.path.join(LITERATI_DATA, name + ('-q16' if kind == 'onehot' else '') + '.txt')
    return os.path.join(R, 'data', 'preprocessed', name + ('-o' if kind == 'ordinal' else '') + '.txt')


def encoding(name):
    if args.suite == 'literati':
        return 'binary' if stats[name]['classes'] == 2 else 'multi'
    return arguments[name]['encoding']


def kind(method):
    """The data a method reads: METHODS[method]['data'], or its 'suite_data' on the Literati datasets."""
    m = METHODS[method]
    if args.suite == 'literati' and (method == 'literati' or 'suite_data' in m):
        return m.get('suite_data', 'raw')
    return m['data']


def per_depth(method):
    """Methods run once per depth, without lambda."""
    return method in ('dl85', 'lds-dl85', 'ca-dl85', 'dpdt', 'blossom') or (method == 'contree' and args.suite == 'literati')


def two_classes(name):
    return stats[name]['classes'] == 2 if args.suite == 'literati' else arguments[name]['encoding'] == 'binary'


todo = []
for name in (args.names or DATASETS):
    for depth in args.depths:
        for lambd in args.lambdas:
            for method in args.methods:
                m = METHODS[method]
                if not os.path.exists(data_file(name, kind(method))) or (depth == 0 and m['runner'] in ('literati', 'baseline')):
                    continue   # No ordinal encoding of krvskp; Literati and the baselines need a depth limit.
                if args.suite not in m.get('suites', (args.suite,)) or (m.get('two_classes') and not two_classes(name)):
                    continue   # gosdt-guess on the numerical features of the Literati datasets only; Blossom: two classes.
                run = (name, method, 0.0 if per_depth(method) else lambd, depth)
                if run not in todo:
                    todo.append(run)
key = lambda r: (r['name'], r['method'], r['lambd'], r['max_depth'])
if args.resume and os.path.exists(args.out):
    last = {key(r): r['status'] for r in map(json.loads, open(args.out))}
    done_runs = {k for k, status in last.items() if not (args.retry_errors and status == 'error')}
    todo = [t for t in todo if t not in done_runs]
previous = {}
if args.eta_from:
    for r in map(json.loads, open(args.eta_from)):
        previous[key(r)] = r['wall']

libproc = ctypes.CDLL(ctypes.util.find_library('proc') or '/usr/lib/libproc.dylib')


def footprint(pid):
    buf = (ctypes.c_uint64 * 64)()
    return int(buf[2 + 7]) if libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) == 0 else 0   # rusage_info_v2.ri_phys_footprint


def descendants(pid):
    """uv run spawns the python interpreter as a child process: the process and its descendants."""
    out = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True).stdout.split()
    return [pid] + [d for c in out for d in descendants(int(c))]


def command(name, method, lambd, depth):
    m = dict(METHODS[method], data=kind(method))
    if m['runner'] == 'baseline':
        return [baselines_python, '-u', os.path.join(B, 'baselines_run.py'), '--method', method, '--path', data_file(name, m['data']), '--lambd', str(lambd),
                '--max_depth', str(depth), '--time_limit', str(args.time_limit)]
    if m['runner'] == 'adaptive':
        return [ADAPTIVE, data_file(name, m['data']), str(lambd), str(depth), str(args.time_limit), str(args.limit_gb), '16', '100', m['discretizer']] + ([m['search']] if 'search' in m else [])   # print_iter 100: the time limit is checked at the progress reports.
    if m['runner'] == 'core':   # Hybrid Branches as implemented in rust/ (branch hybrid-branches), its default options.
        return [CORE, data_file(name, m['data']), encoding(name), str(lambd), '0', str(args.time_limit), '1000000000', str(args.limit_gb), '0', str(args.threads), str(depth),
                'examples', 'gap', '1', '2', '1', '1']
    if m['runner'] == 'thybrid':   # Textbook AO* with example keys up to 2 GB below the limit, then parallel DFS rounds at its tips.
        return [HYBRID, data_file(name, m['data']), encoding(name), str(lambd), str(depth), str(args.time_limit), str(args.limit_gb - 2), str(args.threads), '1', '0', '-1', '2', '0', '0', '0', '-inf', '1']
    if m['runner'] == 'dfs':   # Depth-first branch and bound with example keys, one thread, a memo of 1 GB.
        return [HYBRID, data_file(name, m['data']), encoding(name), str(lambd), str(depth), str(args.time_limit), '-1', '1', '1', '0', '-1', '0', '0', '0', '0', '-inf', '1']
    if m['runner'] == 'textbook':   # Textbook AO* of benchmarks/hybrid: 1 thread, serial, child of largest gap; stopped at the memory limit.
        return [HYBRID, data_file(name, m['data']), encoding(name), str(lambd), str(depth), str(args.time_limit), str(args.limit_gb), '1', '1', '0', '-1', '1', '0']
    if m['runner'] == 'hybrid':   # Switches to depth-first search 2 GB below the memory limit; a memo of 1 GB.
        return [HYBRID, data_file(name, m['data']), encoding(name), str(lambd), str(depth), str(args.time_limit), str(args.limit_gb - 2), str(args.threads), '1']
    if m['runner'] == 'branches':
        return ['uv', 'run', '--project', R, 'python', '-u', os.path.join(B, 'branches_run.py'), '--path', data_file(name, m['data']),
                '--encoding', 'ordinal' if m['data'] == 'ordinal' else encoding(name),
                '--lambd', str(lambd), '--max_depth', str(depth), '--batch', '-1', '--threads', str(m.get('threads', args.threads)), '--time_limit', str(args.time_limit),
                '--memory_limit_gb', str(args.limit_gb)]
    return [literati_python, '-u', os.path.join(B, 'literati_run.py'), '--path', data_file(name, m['data']), '--lambd', str(lambd), '--max_depth', str(depth),
            '--max_order', str(m['max_order']), '--discretizer', m['discretizer'], '--n_candidates', '16', '--time_limit', str(args.time_limit),
            '--memory_limit_gb', str(args.limit_gb)]


def fmt(seconds):
    h, rem = divmod(int(seconds), 3600); m, s = divmod(rem, 60)
    return ('%dh%02dm' % (h, m)) if h else ('%dm%02ds' % (m, s))


walls = {}   # method -> durations of the runs done, for the ETA.
t_start = time.time()


def progress(done, current):
    elapsed = time.time() - t_start
    means = {m: sum(w) / len(w) for m, w in walls.items()}
    overall = sum(map(sum, walls.values())) / max(1, sum(map(len, walls.values()))) if walls else args.time_limit / 4
    remaining = sum(previous.get(t, means.get(t[1], overall)) for t in todo[done:])
    width = 40; filled = int(width * done / max(1, len(todo)))
    sys.stdout.write('\r\033[K[%s%s] %3d/%d (%3.0f%%) | elapsed %s | ETA %s | %s' % ('#' * filled, '.' * (width - filled), done, len(todo),
                     100 * done / max(1, len(todo)), fmt(elapsed), fmt(remaining), current))
    sys.stdout.flush()


print('%d runs, %d datasets, depths %s, lambdas %s, methods %s; time limit %g s, memory limit %g GB (search stopped and best tree reported).\n'
      % (len(todo), len(args.names or DATASETS), args.depths, args.lambdas, args.methods, args.time_limit, args.limit_gb))
limit = (args.limit_gb + 2) * 1024**3
env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))
with open(args.out, 'a') as f:
    stopped = False
    for done, (name, method, lambd, depth) in enumerate(todo):
        if os.path.exists(STOP):   # Stop between two runs; --resume continues from the next one.
            stopped = True
            break
        progress(done, 'running: %s, %s, lambda %g, depth %d' % (name, method, lambd, depth))
        log_out, log_err = tempfile.TemporaryFile('w+'), tempfile.TemporaryFile('w+')   # Not pipes: a run printing more than 64 KB would block.
        proc = subprocess.Popen(command(name, method, lambd, depth), stdout=log_out, stderr=log_err, text=True, env=env)
        peak, killed, overtime, t0 = 0, False, False, time.time()
        while proc.poll() is None:
            fp = max(map(footprint, descendants(proc.pid)))
            peak = max(peak, fp)
            if fp > limit:
                subprocess.run(['pkill', '-9', '-P', str(proc.pid)]); proc.kill(); killed = True
            elif time.time() - t0 > args.time_limit + args.grace:   # A method without a time limit of its own (DPDT).
                subprocess.run(['pkill', '-9', '-P', str(proc.pid)]); proc.kill(); overtime = True
            time.sleep(1)
        log_out.seek(0); log_err.seek(0)
        out, err = log_out.read(), log_err.read()
        res = dict(name=name, method=method, lambd=lambd, max_depth=depth, peak_gb=peak / 1024**3, wall=time.time() - t0)
        if killed:
            res['status'] = 'killed'   # Memory limit exceeded by 2 GB.
        elif overtime:
            res['status'] = 'timeout'   # Stopped at the time limit plus the grace period, no tree.
        elif proc.returncode != 0:
            res.update(status='error', error=err[-1000:])
        else:
            res.update(json.loads(out.strip().splitlines()[-1]))
            res['status'] = 'memory' if res['stopped_by_memory'] else ('complete' if res['completed'] else 'timeout')
            res['peak_gb'] = max(res['peak_gb'], res['max_rss_gb'])   # Short runs end before the first sample.
        f.write(json.dumps(res) + '\n'); f.flush()
        walls.setdefault(method, []).append(res['wall'])
        sys.stdout.write('\r\033[K%-10s %-18s lambda %-6g depth %d  %-9s peak %6.2f GB  wall %5.0f s  objective %s  (acc %s, %s splits, depth %s)\n' % (
            name, method, lambd, depth, res['status'], res['peak_gb'], res['wall'], '%.4f' % res['objective'] if 'objective' in res else '-',
            '%.4f' % res['accuracy'] if 'accuracy' in res else '-', res.get('splits', '-'), res.get('depth', '-')))
    if stopped:
        print('\n\nStopped by %s after %d/%d runs, in %s. Remove it and rerun with --resume to continue. Results: %s'
              % (STOP, done, len(todo), fmt(time.time() - t_start), args.out))
    else:
        progress(len(todo), 'done')
        print('\n\nFinished in %s. Results: %s' % (fmt(time.time() - t_start), args.out))
