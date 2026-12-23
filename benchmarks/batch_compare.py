"""
Comparison of the batch search with the serial search on the full experiments, from benchmarks/batch_sweep.py run with
--all (e.g. --batches 0 4 16 -1 --threads 4 --memory_limit_gb 18): runtime, peak memory and solution per experiment
and batch size, and summary ratios against the serial search (batch 0).

With --markdown, prints a single Markdown table (runtime, peak memory and objective of each batch size) for the README;
with --csv, also saves the results (e.g. results/batch_comparison.csv).

Usage: uv run python benchmarks/batch_compare.py benchmarks/output/batch_full.jsonl [--markdown] [--csv results/batch_comparison.csv]

Measures the classic search of Branches (branch classic-branches): on this branch the search with the binary
encodings is hybrid Branches (README, "Hybrid search"), which has no batch search (batch applies to the ordinal
encoding only); the results in the README and in results/ were obtained with the classic search.
"""
import sys, json, math, argparse
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--markdown', action='store_true'); p.add_argument('--csv', default=None)
args = p.parse_args()
df = pd.DataFrame([json.loads(l) for l in open(args.results)])
batches = list(dict.fromkeys(df.batch))
names = list(dict.fromkeys(df.name))
by = {(r['name'], r['batch']): r for _, r in df.iterrows()}
label = lambda k: 'serial' if k == 0 else ('all tips' if k == -1 else 'k=%d' % k)
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
mark = lambda r: '' if r['status'] == 'complete' else (' †' if r['status'] == 'memory' else ' ‡')
runtime = lambda r: ('< 1 ms' if r['runtime'] < 0.001 else '%.3f s' % r['runtime'] if r['runtime'] < 1 else '%.1f s' % r['runtime']) + mark(r)
memory = lambda gb: '< 0.01 GB' if gb < 0.01 else '%.2f GB' % gb

# Validity: same objective as the serial search when both complete.
bad = [(n, k) for n in names for k in batches if by[(n, k)]['status'] == 'complete' == by[(n, 0)]['status']
       and by[(n, k)]['objective'] != by[(n, 0)]['objective']]
print('VALIDITY: %d runs; objectives different from the serial search when both complete: %s\n' % (len(df), bad or 'none'))

rows = []
for n in names:
    row = {'Dataset': n}
    for k in batches:
        row['Runtime (%s)' % label(k)] = runtime(by[(n, k)])
    for k in batches:
        row['Peak memory (%s)' % label(k)] = memory(by[(n, k)]['peak_gb'])
    for k in batches:
        r = by[(n, k)]
        better = k != 0 and r['objective'] > by[(n, 0)]['objective'] + 1e-12
        row['Objective (%s)' % label(k)] = ('**%.4f**' if better else '%.4f') % r['objective'] + mark(r)
    rows.append(row)
table = pd.DataFrame(rows)
if args.csv:
    out = pd.DataFrame([{'Experiment': r['name'], 'Strategy': label(r['batch']), 'Threads': 1 if r['batch'] == 0 else r['threads'],
                         'Status': {'complete': 'completed', 'memory': 'memory limit (18 GB)', 'timeout': 'time limit'}.get(r['status'], r['status']),
                         'Iterations': r['iterations'], 'Expansions': r['expansions'], 'Runtime': round(r['runtime'], 4),
                         'Peak memory (GB)': round(r['peak_gb'], 3), 'Objective': r['objective'], 'Accuracy': r['accuracy'],
                         'Splits': r['splits']} for _, r in df.iterrows()])
    out.to_csv(args.csv, index=False)
if args.markdown:
    print('| ' + ' | '.join(table.columns) + ' |\n|' + '---|' * len(table.columns))
    for _, r in table.iterrows():
        print('| ' + ' | '.join(map(str, r)) + ' |')
    print()
else:
    with pd.option_context('display.width', 250, 'display.max_columns', 50, 'display.max_rows', 100):
        print(table.to_string(index=False))
print('† stopped by the memory limit (runtime: time until the stop; objective: best tree found by then); ‡ time limit.\n')

complete = [n for n in names if all(by[(n, k)]['status'] == 'complete' for k in batches)]
timed = [n for n in complete if by[(n, 0)]['runtime'] >= 0.05]
heavy = [n for n in complete if by[(n, 0)]['peak_gb'] >= 0.5]
print('Experiments completed by all: %d; with a serial runtime >= 0.05 s: %d; with a serial peak memory >= 0.5 GB: %d (%s)' % (
    len(complete), len(timed), len(heavy), ', '.join(heavy)))
for k in batches:
    if k == 0:
        continue
    sp = [by[(n, 0)]['runtime'] / by[(n, k)]['runtime'] for n in timed]
    mem = [by[(n, k)]['peak_gb'] / by[(n, 0)]['peak_gb'] for n in heavy]
    total = sum(by[(n, 0)]['runtime'] for n in complete) / sum(by[(n, k)]['runtime'] for n in complete)
    print('  %-9s runtime: %.1fx faster (geometric mean, range %.2fx-%.1fx; total time %.1fx) | peak memory: %.2fx (range %.2fx-%.2fx)' % (
        label(k), gm(sp), min(sp), max(sp), total, gm(mem), min(mem), max(mem)))
stopped = [n for n in names if n not in complete]
if stopped:
    print('\nNot completed by all (iterations, time, peak memory, objective):')
    for n in stopped:
        print('  %-11s ' % n + ' | '.join('%s: %s %9d it. %6.1f s %5.2f GB %.4f' % (
            label(k), by[(n, k)]['status'][:8], by[(n, k)]['iterations'], by[(n, k)]['runtime'], by[(n, k)]['peak_gb'], by[(n, k)]['objective'])
            for k in batches))
