"""
Accuracy/complexity fronts of the comparison with Literati (benchmarks/literati_compare.py run over a grid of lambdas):
for every dataset, one figure with a row per depth limit and three panels per row:

  - the front: training accuracy against the number of leaves of the tree of every lambda, the non-dominated trees of
    each method joined by a line; a filled marker is a proven optimum, a hollow one a run stopped at the time or
    memory limit (its tree is not on the method's true front);
  - the time of each lambda: the search's own runtime (solve() of Branches, fit() of Literati), excluding the start of
    the process and the loading of the data; the wall time of the run when the run was killed; runs under 1 ms are
    drawn at 1 ms;
  - the peak memory of each lambda.

The x-axis counts leaves rather than splits: a multiway split counts as one split but makes several leaves, and for
binary trees leaves = splits + 1. For multiway trees, the leaves are those of the compact tree (plot_tree(compact=True):
the categories of a split whose subtrees are identical are grouped into one child), taken from the records'
leaves_compact, or from <results>_compact.jsonl when the runs predate that field.

Also draws the same figures for Branches with binary splits against Literati alone (their trees are much smaller than
the multiway ones, which stretch the x-axis of the fronts), and an overview of their fronts on all the datasets, in
<out>/binary_vs_literati. A sweep of lambda reaches only the trees on the convex hull of a method's front (lambda
is the slope of the supporting line), for every method alike.

Where two methods return the same trees, their fronts coincide: the method drawn first has a wider line and larger
markers, so that it shows around the other.

Also writes a Markdown report: per dataset and depth, the time to produce the whole front (sum over the lambdas), the
proofs, the peak memory, the best accuracy; then, per lambda, the accuracy, leaves, time, memory and status of every
method. With --csv, saves the records.

Usage: uv run --with matplotlib python benchmarks/fronts_report.py benchmarks/output/fronts_ours.jsonl --out benchmarks/output/fronts_ours [--csv results/fronts_ours.csv]
"""
import os, json, argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import math

PLAIN = FuncFormatter(lambda v, _: '%g' % v)

p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--out', required=True); p.add_argument('--csv', default=None)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
df = pd.DataFrame([json.loads(l) for l in open(args.results)]).drop_duplicates(subset=['name', 'method', 'lambd', 'max_depth'], keep='last')
# Leaves of the compact tree, for the multiway runs (equal to the leaves for binary trees).
side = os.path.splitext(args.results)[0] + '_compact.jsonl'
if os.path.exists(side):
    compact = {(d['name'], d['method'], d['lambd'], d['max_depth']): d['leaves_compact'] for d in map(json.loads, open(side))}
    looked_up = [compact.get(k) for k in zip(df.name, df.method, df.lambd, df.max_depth)]
    df['leaves_compact'] = [c if c is not None else old for c, old in zip(looked_up, df.get('leaves_compact', pd.Series([None] * len(df), index=df.index)))]
if 'leaves_compact' in df:
    df['leaves'] = df['leaves_compact'].where(df['leaves_compact'].notna(), df['leaves'])
# Time of a run: the search's runtime when the run reported it, the wall time otherwise (killed runs).
df['time'] = df['runtime'].where(df['runtime'].notna(), df['wall']) if 'runtime' in df else df['wall']
df['time'] = df['time'].clip(lower=1e-3)
if args.csv:
    counts = [c for c in ('leaves', 'leaves_compact', 'splits', 'depth', 'iterations', 'nodes', 'expansions') if c in df]
    # With the compact leaves (column leaves) and the time used in the figures; counts as integers despite missing values.
    df.astype({c: 'Int64' for c in counts}).to_csv(args.csv, index=False)

# Fixed identity per method (categorical slots 1-3 of the reference palette, validated all-pairs; marker shapes as the
# secondary encoding). Branches-multiway and branches-adaptive never appear in the same figure: they share slot 3.
STYLE = {'branches-binary': ('#257de0', 'o', 'Branches, binary splits'),
         'literati': ('#f47230', 's', 'Literati'),
         'branches-multiway': ('#00b894', '^', 'Branches, multiway splits'),
         'branches-adaptive': ('#00b894', '^', 'Branches, adaptive discretization')}
TEXT, TEXT2, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
ORDER = ['branches-binary', 'literati', 'branches-multiway', 'branches-adaptive']
methods = [m for m in ORDER if m in set(df.method)]
# Drawn first, widest: the line width and marker size of each method by its position.
WIDTH = {m: w for m, w in zip(methods, (4.5, 2.0, 2.0))}
SIZE = {m: s for m, s in zip(methods, (95, 40, 40))}
names = list(dict.fromkeys(df.name))
ok = df[df.accuracy.notna()] if 'accuracy' in df else df.iloc[0:0]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
                     'axes.titlesize': 10, 'axes.titlecolor': TEXT, 'legend.frameon': False})


def front(d):
    """The non-dominated trees (fewer leaves, higher accuracy), by increasing leaves."""
    pts = d.sort_values(['leaves', 'accuracy'], ascending=[True, False])
    keep, best = [], -1.0
    for _, r in pts.iterrows():
        if r['accuracy'] > best + 1e-12:
            keep.append(r); best = r['accuracy']
    return pd.DataFrame(keep)


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def points(ax, d, m, x, y):
    color, marker, _ = STYLE[m]
    for complete, face in ((True, color), (False, SURFACE)):
        q = d[(d.status == 'complete') == complete]
        ax.scatter(q[x], q[y], s=SIZE[m], marker=marker, facecolors=face, edgecolors=color, linewidths=1.6, zorder=3 + methods.index(m))


def front_panel(ax, name, depth, subset):
    """The front of each method of `subset` on dataset `name` at depth `depth`."""
    for m in subset:
        d = ok[(ok.name == name) & (ok.max_depth == depth) & (ok.method == m)]
        if len(d):
            f = front(d)
            ax.plot(f.leaves, f.accuracy, color=STYLE[m][0], linewidth=WIDTH[m], solid_joinstyle='round', solid_capstyle='round', zorder=2)
            points(ax, d, m, 'leaves', 'accuracy')
    ax.set_xlabel('leaves'); ax.set_ylabel('training accuracy')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # Leaves are whole numbers.
    style_axes(ax)


def legend(fig, subset, top):
    label = lambda m: STYLE[m][2] + (' (compact)' if m == 'branches-multiway' else '')
    handles = [plt.Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], linewidth=WIDTH[m], markersize=7, label=label(m)) for m in subset]
    handles += [plt.Line2D([], [], color=TEXT2, marker='o', linestyle='', markersize=7, label='proven optimal'),
                plt.Line2D([], [], color=TEXT2, marker='o', markerfacecolor=SURFACE, linestyle='', markersize=7, label='stopped at a limit')]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.0), fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, top))


def log_axes(ax):
    """Plain numbers on a log axis; minor ticks labelled when it spans less than a decade, at 2 and 5 below two."""
    lo, hi = ax.get_ylim()
    span = hi / max(lo, 1e-12)
    ax.yaxis.set_major_formatter(PLAIN)
    two_five = FuncFormatter(lambda v, _: '%g' % v if round(v / 10 ** math.floor(math.log10(v)), 6) in (2, 5) else '')
    ax.yaxis.set_minor_formatter(PLAIN if span < 10 else two_five if span < 100 else FuncFormatter(lambda v, _: ''))
    ax.xaxis.set_major_formatter(PLAIN)


def dataset_figure(name, subset, path):
    """Figure of dataset `name` for the methods of `subset`: a row per depth, the front, the time and the memory of each
    lambda."""
    depths = sorted(set(df[df.name == name].max_depth))
    present = [m for m in subset if (df[df.name == name].method == m).any()]   # The legend of a figure names its own methods only.
    fig, axes = plt.subplots(len(depths), 3, figsize=(13, 3.4 * len(depths)), squeeze=False)
    for row, depth in enumerate(depths):
        ax_f, ax_t, ax_m = axes[row]
        front_panel(ax_f, name, depth, present)
        ax_f.set_title('%s, depth %d: front' % (name, depth), loc='left')
        for m in present:
            dall = df[(df.name == name) & (df.max_depth == depth) & (df.method == m)].sort_values('lambd')
            for ax, y in ((ax_t, 'time'), (ax_m, 'peak_gb')):
                ax.plot(dall.lambd, dall[y], color=STYLE[m][0], linewidth=WIDTH[m], zorder=2)
                points(ax, dall, m, 'lambd', y)
        ax_t.set_xscale('log'); ax_t.set_yscale('log'); ax_t.set_xlabel('lambda'); ax_t.set_ylabel('runtime (s)')
        ax_t.set_title('time per lambda', loc='left')
        ax_m.set_xscale('log'); ax_m.set_yscale('log'); ax_m.set_xlabel('lambda'); ax_m.set_ylabel('peak memory (GB)')
        ax_m.set_title('peak memory per lambda', loc='left')
        for ax in (ax_t, ax_m):
            style_axes(ax)
            log_axes(ax)
    legend(fig, present, 0.97 if len(depths) > 2 else 0.95)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# One figure per dataset with every method.
for name in names:
    dataset_figure(name, methods, os.path.join(args.out, name + '.png'))

# The same figures for Branches with binary splits against Literati only, without the third method, whose larger trees
# stretch the x-axis of the fronts, in <out>/binary_vs_literati; with an overview of the fronts of all the datasets.
pair = [m for m in ('branches-binary', 'literati') if m in methods]
if len(pair) == 2:
    pair_dir = os.path.join(args.out, 'binary_vs_literati')
    os.makedirs(pair_dir, exist_ok=True)
    all_depths = sorted(set(df.max_depth))
    overview, grid = plt.subplots(len(names), len(all_depths), figsize=(4.2 * len(all_depths), 3.0 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        dataset_figure(name, pair, os.path.join(pair_dir, name + '.png'))
        depths = sorted(set(df[df.name == name].max_depth))
        for depth in all_depths:
            ax = grid[i][all_depths.index(depth)]
            if depth in depths:
                front_panel(ax, name, depth, pair)
                ax.set_title('%s, depth %d' % (name, depth), loc='left')
            else:
                ax.set_visible(False)
    legend(overview, pair, 1 - 0.35 / (3.0 * len(names)))
    overview.savefig(os.path.join(pair_dir, 'overview.png'), dpi=110, facecolor=SURFACE)
    plt.close(overview)

# Report.
mark = lambda r: {'complete': '', 'memory': ' †', 'timeout': ' ‡'}.get(r['status'], ' ×')
lines = ['# Accuracy/complexity fronts\n', 'Source: `%s`. Multiway leaves: those of the compact tree. Marks: † memory limit, ‡ time limit, × error. Time: the search\'s own runtime (solve() of Branches, fit() of Literati), excluding the start of the process and the loading of the data; the wall time for killed runs. Peak memory is that of the whole process, Python interpreter included.\n' % args.results,
         '## Per front (sum over the lambdas)\n',
         '| Dataset | Depth | ' + ' | '.join('%s time | proofs | max memory | best accuracy' % m for m in methods) + ' |',
         '|---|---|' + '---|' * (4 * len(methods))]
for name in names:
    for depth in sorted(set(df[df.name == name].max_depth)):
        cells = []
        for m in methods:
            d = df[(df.name == name) & (df.max_depth == depth) & (df.method == m)]
            if len(d) == 0:
                cells += [''] * 4; continue
            acc = d.accuracy.max() if 'accuracy' in d and d.accuracy.notna().any() else float('nan')
            cells += [('%.1f s' % d.time.sum()) if d.time.sum() < 100 else ('%.0f s' % d.time.sum()), '%d/%d' % ((d.status == 'complete').sum(), len(d)), '%.2f GB' % d.peak_gb.max(),
                      '%.4f' % acc if acc == acc else '×']
        lines.append('| %s | %d | %s |' % (name, depth, ' | '.join(cells)))
lines += ['\n## Per lambda\n', '| Dataset | Depth | lambda | ' + ' | '.join('%s accuracy | leaves | time | memory' % m for m in methods) + ' |',
          '|---|---|---|' + '---|' * (4 * len(methods))]
by = {(r['name'], r['method'], r['lambd'], r['max_depth']): r for r in df.to_dict('records')}
for name in names:
    for depth in sorted(set(df[df.name == name].max_depth)):
        for lambd in sorted(set(df[(df.name == name) & (df.max_depth == depth)].lambd)):
            cells = []
            for m in methods:
                r = by.get((name, m, lambd, depth))
                if r is None:
                    cells += [''] * 4
                elif r.get('accuracy') != r.get('accuracy') or 'accuracy' not in r:
                    cells += ['×', '', '', '']
                else:
                    t = r['time']
                    cells += ['%.4f%s' % (r['accuracy'], mark(r)), '%d' % r['leaves'], ('%.3f s' % t) if t < 1 else ('%.1f s' % t), '%.2f GB' % r['peak_gb']]
            lines.append('| %s | %d | %g | %s |' % (name, depth, lambd, ' | '.join(cells)))
lines += ['\n## Totals per method\n', '| Method | Runs | Proven | Total time | Mean time per lambda | Mean peak memory |', '|---|---|---|---|---|---|']
for m in methods:
    d = df[df.method == m]
    lines.append('| %s | %d | %d | %.2f h | %.1f s | %.2f GB |' % (m, len(d), (d.status == 'complete').sum(), d.time.sum() / 3600, d.time.mean(), d.peak_gb.mean()))
open(os.path.join(args.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
print('%d figures and report.md in %s' % (len(names), args.out))
