"""
Summary of the implementations on the full experiments of examples/experiments.py: the Python implementation (branch main),
the serial Rust search and the parallel batch search (all the tips, 4 threads), all measured with
benchmarks/compare_full.py (one Python process per run, 300 s time limit, 18 GB memory limit, no iteration limit).

Reads the Python runs from results/rust_comparison.csv and the Rust runs from the output of compare_full.py
(--skip_original, labels rust and rust-all-tips); writes results/summary_comparison.csv and prints the Markdown table of
the README and summary ratios.

Usage: uv run python benchmarks/summary_table.py benchmarks/output/summary.jsonl

Measures the classic search of Branches (branch classic-branches): on this branch the search with the binary
encodings is hybrid Branches (README, "Hybrid search"), which has no batch search and does not reproduce the search
graph of the Python implementation; the results in the README and in results/ were obtained with the classic search.
"""
import sys, json, math
import pandas as pd
python = pd.read_csv('results/rust_comparison.csv')
python = python[python['Implementation'] == 'python']
rows = [dict(Experiment=r['Experiment'], Implementation='Python', Status=r['Status'], Iterations=r['Iterations'], Runtime=r['Runtime'],
             Peak=r['Peak memory (GB)'], Objective=r['Objective']) for _, r in python.iterrows()]
status = lambda r: 'completed' if r['status'] == 'completed' else ('memory limit (18 GB)' if 'memory' in r['status'] else 'time limit')
names = {'rust': 'Rust serial', 'rust-all-tips': 'Rust parallel'}
for r in map(json.loads, open(sys.argv[1])):
    rows.append(dict(Experiment=r['name'], Implementation=names[r['version']], Status=status(r), Iterations=r['iterations'],
                     Runtime=round(r['runtime'], 4), Peak=round(r['peak_gb'], 3), Objective=r['objective']))
df = pd.DataFrame(rows).rename(columns={'Peak': 'Peak memory (GB)'})
df.to_csv('results/summary_comparison.csv', index=False)

impls = ['Python', 'Rust serial', 'Rust parallel']
by = {(r['Experiment'], r['Implementation']): r for _, r in df.iterrows()}
experiments = list(dict.fromkeys(df['Experiment']))
stopped = lambda r: r['Status'] != 'completed'
dagger = lambda r: ' †' if stopped(r) else ''
fmt_t = lambda r: ('< 1 ms' if r['Runtime'] < 0.001 else '%.3f s' % r['Runtime'] if r['Runtime'] < 1 else '%.1f s' % r['Runtime']) + dagger(r)
header = ['Dataset'] + ['%s (%s)' % (m, i) for m in ('Runtime', 'Peak memory', 'Objective') for i in impls]
print('| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header))
for e in experiments:
    rs = [by[(e, i)] for i in impls]
    best = max(r['Objective'] for r in rs)
    obj = [('**%.4f**' % r['Objective'] if r['Objective'] > rs[0]['Objective'] + 1e-12 else '%.4f' % r['Objective']) + dagger(r) for r in rs]
    print('| ' + ' | '.join([e] + [fmt_t(r) for r in rs] + ['%.2f GB' % r['Peak memory (GB)'] for r in rs] + obj) + ' |')

gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
both = [e for e in experiments if not any(stopped(by[(e, i)]) for i in impls)]
timed = [e for e in both if by[(e, 'Python')]['Runtime'] >= 0.05]
heavy = [e for e in both if by[(e, 'Python')]['Peak memory (GB)'] >= 1]
bad = [e for e in both if len({by[(e, i)]['Objective'] for i in impls}) > 1]
print('\nCompleted by all: %d (same objective: %s); runtime >= 0.05 s with Python: %d; peak memory >= 1 GB with Python: %d (%s)' % (
    len(both), 'all' if not bad else 'NOT %s' % bad, len(timed), len(heavy), ', '.join(heavy)))
for i in impls[1:]:
    sp = [by[(e, 'Python')]['Runtime'] / by[(e, i)]['Runtime'] for e in timed]
    mem = [by[(e, 'Python')]['Peak memory (GB)'] / by[(e, i)]['Peak memory (GB)'] for e in heavy]
    print('  %-13s %.0fx faster than Python (geometric mean, range %.1fx-%.0fx) | %.1fx less memory (range %.1fx-%.1fx)' % (
        i, gm(sp), min(sp), max(sp), gm(mem), min(mem), max(mem)))
sp = [by[(e, 'Rust serial')]['Runtime'] / by[(e, 'Rust parallel')]['Runtime'] for e in timed]
print('  Rust parallel vs Rust serial: %.1fx faster (geometric mean, range %.2fx-%.1fx)' % (gm(sp), min(sp), max(sp)))
print('\nNot completed by all:')
for e in experiments:
    if e not in both:
        print('  %-11s ' % e + ' | '.join('%s: %s, %d it., %.1f s, %.2f GB, %.4f' % (i, by[(e, i)]['Status'], by[(e, i)]['Iterations'], by[(e, i)]['Runtime'],
              by[(e, i)]['Peak memory (GB)'], by[(e, i)]['Objective']) for i in impls))
