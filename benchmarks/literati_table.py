"""
Tables of the comparison of Literati with Branches (benchmarks/literati_compare.py): for every dataset, depth limit and
lambda, one group of columns per method with the objective (accuracy - lambda * splits), the accuracy, the number of
splits, the wall time of the run and its peak memory; then a summary per method (runs, completed runs, best objectives,
mean wall time and peak memory). The methods on one-hot data come first, side by side, and the best of their
objectives is in bold; the methods on ordinally encoded data (multiway splits, whose objective charges one lambda per
multiway split and is not comparable) come last, with the best among them in bold. Marks: † stopped at the memory limit, ‡ time
limit, × killed or error. Wall times are sampled every second: a run shorter than a second shows as 1 s.

With --csv, also saves the records as a CSV (e.g. results/literati_comparison.csv).

Usage: uv run python benchmarks/literati_table.py benchmarks/output/literati_compare.jsonl [--csv results/literati_comparison.csv]
"""
import json, argparse
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--csv', default=None)
args = p.parse_args()
rows = [json.loads(l) for l in open(args.results)]
df = pd.DataFrame(rows).drop_duplicates(subset=['name', 'method', 'lambd', 'max_depth'], keep='last')
if args.csv:
    df.to_csv(args.csv, index=False)
ORDER = ['branches-binary', 'branches-adaptive', 'branches-quantile', 'literati', 'literati-uni', 'literati-prequant', 'branches-multiway', 'literati-ord']
ORDINAL = {'branches-multiway', 'literati-ord'}   # Objectives comparable within this group only.
methods = sorted(set(df.method), key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER)); names = list(dict.fromkeys(df.name))
group = lambda m: [x for x in methods if (x in ORDINAL) == (m in ORDINAL)]
records = df.to_dict('records')
by = {(r['name'], r['method'], r['lambd'], r['max_depth']): r for r in records}
mark = lambda r: {'complete': '', 'memory': ' †', 'timeout': ' ‡'}.get(r['status'], ' ×')
objective = lambda r: r['objective'] if 'objective' in r and r['objective'] == r['objective'] else None
memory = lambda gb: '< 0.01 GB' if gb < 0.01 else '%.2f GB' % gb
SUB = ['objective', 'accuracy', 'splits', 'time', 'memory']


def cells(r, best):
    if r is None:
        return [''] * len(SUB)
    o = objective(r)
    if o is None:
        return [mark(r).strip() or '×'] + [''] * (len(SUB) - 1)
    return [('**%.4f**' if best is not None and o >= best - 1e-9 else '%.4f') % o + mark(r), '%.4f' % r['accuracy'], '%d' % r['splits'], '%.0f s' % r['wall'], memory(r['peak_gb'])]


print('| Dataset | Depth | lambda | ' + ' | '.join('%s %s' % (m, s) if s == SUB[0] else s for m in methods for s in SUB) + ' |')
print('|---|---|---|' + '---|' * (len(methods) * len(SUB)))
for name in names:
    for depth in sorted(set(df[df.name == name].max_depth)):
        for lambd in sorted(set(df[df.name == name].lambd)):
            runs = {m: by.get((name, m, lambd, depth)) for m in methods}
            if all(r is None for r in runs.values()):
                continue
            best = {m: max([objective(runs[x]) for x in group(m) if runs[x] is not None and objective(runs[x]) is not None] or [float('inf')]) if len(group(m)) > 1 else None for m in methods}
            print('| %s | %s | %g | ' % (name, depth or 'none', lambd) + ' | '.join(c for m in methods for c in cells(runs[m], best[m])) + ' |')

print('\n**Summary per method**\n')
print('| Method | Runs | Completed | Best objective (within its group) | Strictly best | Mean wall time | Mean peak memory |'); print('|---|---|---|---|---|---|---|')
for m in methods:
    d = df[df.method == m]
    best = strict = 0
    for r in (r for r in records if r['method'] == m):
        runs = [x for x in (by.get((r['name'], mm, r['lambd'], r['max_depth'])) for mm in group(m)) if x is not None and objective(x) is not None]
        if objective(r) is None or not runs:
            continue
        top = max(map(objective, runs))
        best += objective(r) >= top - 1e-9
        strict += objective(r) >= top - 1e-9 and sum(objective(x) >= top - 1e-9 for x in runs) == 1
    print('| %s | %d | %d | %s | %s | %.1f s | %.2f GB |' % (m, len(d), (d.status == 'complete').sum(), best if len(group(m)) > 1 else '-', strict if len(group(m)) > 1 else '-', d.wall.mean(), d.peak_gb.mean()))
