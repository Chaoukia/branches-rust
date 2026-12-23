"""
Report of benchmarks/batch_sweep.py: validity of the batch search (same objective as the serial search) and, for each
batch size k, the work (expansions relative to the serial search), the rounds, and the estimated speedup of a parallel
batch search over the serial search: serial expansions / parallel expansion steps with P threads (all expansions
assumed to take the same time; selection, backpropagation and synchronisation ignored).

Usage: uv run python benchmarks/batch_report.py benchmarks/output/batch_sweep.jsonl [--min_expansions 10000]

Measures the classic search of Branches (branch classic-branches): on this branch the search with the binary
encodings is hybrid Branches (README, "Hybrid search"), which has no batch search (batch applies to the ordinal
encoding only); the results in the README and in results/ were obtained with the classic search.
"""
import sys, json, math, argparse
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--min_expansions', type=int, default=10000)
args = p.parse_args()
df = pd.DataFrame([json.loads(l) for l in open(args.results)])
serial = df[df.batch == 0].set_index('name')
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
THREADS = [2, 4, 8, 12]

bad = [(r['name'], r['batch']) for _, r in df.iterrows() if r['status'] != 'complete' or r['objective'] != serial.loc[r['name'], 'objective']]
print('VALIDITY: %d runs, %d with an objective different from the serial search or incomplete: %s\n' % (len(df), len(bad), bad))

big = [n for n in serial.index if serial.loc[n, 'expansions'] >= args.min_expansions]
print('Experiments with at least %d serial expansions (%d): %s\n' % (args.min_expansions, len(big), ', '.join(big)))
print('%5s | %10s %12s %13s | %s | %s' % ('k', 'work', 'rounds', 'exp./round', '   '.join('speedup P=%-2d' % t for t in THREADS), 'runtime 1 thread'))
for k in sorted(df.batch.unique()):
    if k == 0:
        continue
    d = df[(df.batch == k) & df.name.isin(big)].set_index('name')
    work = gm([d.loc[n, 'expansions'] / serial.loc[n, 'expansions'] for n in big])
    rounds = gm([d.loc[n, 'iterations'] / serial.loc[n, 'iterations'] for n in big])
    per_round = gm([d.loc[n, 'expansions'] / d.loc[n, 'iterations'] for n in big])
    speedups = [gm([serial.loc[n, 'expansions'] / d.loc[n, 'rounds_threads'][i] for n in big]) for i in range(len(THREADS))]
    runtime = gm([d.loc[n, 'runtime'] / serial.loc[n, 'runtime'] for n in big])
    print('%5d | %9.2fx %11.3fx %13.1f | %s | %15.2fx' % (k, work, rounds, per_round, '   '.join('%12.1fx' % s for s in speedups), runtime))
print('\n(geometric means over the experiments; work, rounds and runtime relative to the serial search)\n')

K = int(sys.argv[3]) if len(sys.argv) > 3 else 16
for k in (4, 16, 64):
    print('Per experiment, k = %d:' % k)
    print('%-12s %12s %12s %8s %10s %9s %9s %9s' % ('experiment', 'serial exp.', 'batch exp.', 'work', 'rounds', 'P=4', 'P=8', 'P=12'))
    for n in big:
        s, b = serial.loc[n], df[(df.batch == k) & (df.name == n)].iloc[0]
        print('%-12s %12d %12d %7.2fx %10d %8.1fx %8.1fx %8.1fx' % (n, s['expansions'], b['expansions'], b['expansions'] / s['expansions'], b['iterations'],
              s['expansions'] / b['rounds_threads'][1], s['expansions'] / b['rounds_threads'][2], s['expansions'] / b['rounds_threads'][3]))
    print()
