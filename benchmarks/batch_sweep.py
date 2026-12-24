"""
Batch search: sweep of the batch size k on the experiments of examples/experiments.py, with the command-line runner of
rust/ (no Python in the timed process).

For each experiment and each batch size (0: the serial search; -1: all the tips of the best partial solution tree),
records the iterations (rounds), the expansions, the estimated parallel rounds for 2, 4, 8 and 12 threads, the runtime,
the peak memory (macOS: peak physical footprint, from /usr/bin/time -l) and the solution. The batch search runs on
--threads threads. Shows a progress bar with an ETA (from the runtimes of the Rust runs of results/rust_comparison.csv).

By default, the experiments that the serial Rust search completes; --all for all the experiments.

Usage: uv run python benchmarks/batch_sweep.py --out benchmarks/output/batch_sweep.jsonl [--batches 0 1 2 4 ...] [--threads 4] [--all] [names...]

Measures the classic search of Branches (branch classic-branches): on this branch the search with the binary
encodings is hybrid Branches (README, "Hybrid search"), which has no batch search (batch applies to the ordinal
encoding only); the results in the README and in results/ were obtained with the classic search.
"""
import os, re, sys, json, time, argparse, subprocess
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('--out', required=True)
p.add_argument('--batches', type=int, nargs='+', default=[0, 1, 2, 4, 8, 16, 32, 64, 256])
p.add_argument('--memory_limit_gb', type=float, default=16); p.add_argument('--time_limit', type=float, default=300)
p.add_argument('--threads', type=int, default=1, help='Threads of the batch search (0: as many as cores).')
p.add_argument('--all', action='store_true', help='All the experiments, including those stopped by the limits.')
p.add_argument('names', nargs='*')
args = p.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(B)
sys.path.insert(0, os.path.join(R, 'examples'))
from experiments import arguments

BIN = os.path.join(R, 'rust', 'target', 'release', 'branches')
subprocess.run(['cargo', 'build', '--release', '--quiet', '--manifest-path', os.path.join(R, 'rust', 'Cargo.toml')], check=True)
# Experiments that complete within the limits by default: those that the Rust implementation completed.
reference = pd.read_csv(os.path.join(R, 'results', 'rust_comparison.csv'))
reference = reference[reference['Implementation'] == 'rust'].set_index('Experiment')
names = args.names or [n for n in arguments if args.all or reference.loc[n, 'Status'] == 'completed']
todo = [(name, k) for name in names for k in args.batches]
expected = {(name, k): reference.loc[name, 'Runtime'] + 0.05 for name, k in todo}   # Serial runtimes: for the batch search, an upper bound.
t_start = time.time()


def fmt(seconds):
    m, s_ = divmod(int(seconds), 60)
    return '%dm%02ds' % (m, s_)


def progress(done, current):
    elapsed = time.time() - t_start
    remaining = sum(expected[t] for t in todo[done:])
    width = 40; filled = int(width * done / len(todo))
    sys.stdout.write('\r\033[K[%s%s] %3d/%d (%3.0f%%) | elapsed %s | ETA %s | %s' % ('#' * filled, '.' * (width - filled), done, len(todo),
                     100 * done / len(todo), fmt(elapsed), fmt(remaining), current))
    sys.stdout.flush()


print('%d runs: %d experiments x batch sizes %s (%s threads), time limit %g s, memory limit %g GB.\n' % (
    len(todo), len(names), args.batches, args.threads or 'all', args.time_limit, args.memory_limit_gb))
with open(args.out, 'a') as f:
    for done, (name, k) in enumerate(todo):
        progress(done, 'running: %s, batch %d' % (name, k))
        a = arguments[name]
        cmd = [BIN, os.path.join(R, 'data', 'preprocessed', name + '.txt'), a['encoding'], str(a['lambd']), '0', str(args.time_limit),
               '10000', str(args.memory_limit_gb), str(k), str(args.threads)]
        if sys.platform == 'darwin':
            cmd = ['/usr/bin/time', '-l'] + cmd   # Reports the peak physical footprint.
        out = subprocess.run(cmd, capture_output=True, text=True)
        res = dict(name=name, **json.loads(out.stdout.strip().splitlines()[-1]))
        peak = re.search(r'(\d+)\s+peak memory footprint', out.stderr)
        res['peak_gb'] = int(peak.group(1)) / 1024**3 if peak else res['footprint_gb']
        f.write(json.dumps(res) + '\n'); f.flush()
        sys.stdout.write('\r\033[K%-12s batch %4d  %-10s rounds %9d  expansions %10d  runtime %7.2fs  peak %6.2f GB  objective %.4f\n' % (
            name, k, res['status'], res['iterations'], res['expansions'], res['runtime'], res['peak_gb'], res['objective']))
    progress(len(todo), 'done')
    print('\n\nFinished in %s. Results: %s' % (fmt(time.time() - t_start), args.out))
