"""
Accuracy/complexity fronts of the comparison with Literati (benchmarks/literati_compare.py run over a grid of lambdas):
for every dataset, one figure with a row per depth limit and three panels per row:

  - the front: training accuracy against the number of leaves of the tree of every lambda, the non-dominated trees of
    each method joined by a line; a filled marker is a proven optimum, a hollow one a run stopped at the time or
    memory limit (its tree is not on the method's true front);
  - the time of each lambda (not for DPDT, whose single fit per depth returns its whole front: its time and memory, not
    comparable with those of one lambda, are in the report): the search's own runtime (solve() of Branches, fit() of Literati), excluding the start of
    the process and the loading of the data; the wall time of the run when the run was killed; runs under 1 ms are
    drawn at 1 ms;
  - the peak memory of each lambda.

The x-axis counts leaves rather than splits: a multiway split counts as one split but makes several leaves, and for
binary trees leaves = splits + 1. For multiway trees, the leaves are those of the compact tree (plot_tree(compact=True):
the categories of a split whose subtrees are identical are grouped into one child), taken from the records'
leaves_compact, or from <results>_compact.jsonl when the runs predate that field.

The figures show every method that gives a front: Branches (binary splits, on 4 threads and on 1, hybrid, multiway
splits, adaptive discretization), Literati, STreeD, DPDT, GOSDT, GOSDT with guesses, LicketySPLIT, SPLIT and CART. DL8.5, LDS-DL8.5,
CA-DL8.5 and Blossom (one unpenalised tree per depth, far to the right of the fronts) are left out; they stay in the
report. With Branches with multiway splits among the results (the categorical datasets), the figures are drawn twice:
with it in <out>/with_multiway and without it in <out>/without_multiway, since its larger trees stretch the x-axis of
the fronts; otherwise in <out>. Each folder also holds an overview of the fronts of all the datasets.

A filled marker is a completed run: a proven optimum for the exact methods (Branches, Literati, STreeD, GOSDT), not
for GOSDT with guesses (optimal over the guessed thresholds at best), LicketySPLIT, SPLIT, CART and DPDT (heuristics). A sweep
of lambda reaches only the trees on the convex hull of a method's front (lambda is the slope of the supporting line),
for every method alike.

Where two methods return the same trees, their fronts coincide: the method drawn first has a wider line and larger
markers, so that it shows around the other.

Also writes a Markdown report: per dataset and depth, the time to produce the whole front (sum over the lambdas), the
proofs, the peak memory, the best accuracy; then, per lambda, the accuracy, leaves, time, memory and status of every
method. With --csv, saves the records.

Usage: uv run --with matplotlib python benchmarks/fronts_report.py benchmarks/output/fronts_categorical.jsonl --out benchmarks/output/fronts_categorical [--csv results/fronts_categorical.csv]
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

# Fixed identity per method: the eight categorical slots of the reference palette in their order, a marker shape per
# method as the secondary encoding, and a line style. Up to seventeen methods share a figure, so the variants take the hue
# of the method they vary, with a dashed or dash-dotted line and their own marker: Branches on 1 thread (a darker step
# of Branches' blue, drawn over its wider line), hybrid Branches (a lighter step), the textbook AO* (the hue of Branches or of
# the adaptive discretization, dotted), GOSDT with guesses (GOSDT's hue) and
# SPLIT (LicketySPLIT's). Branches-multiway and branches-adaptive never appear
# in the same results: they share slot 3. Slots 4 and 5 are below 3:1 contrast on white: report.md is the table view.
STYLE = {'branches-binary': ('#257de0', 'o', '-', 'Branches, binary splits'),
         'branches-1thread': ('#0d4a96', 'h', '--', 'Branches, binary splits, 1 thread'),
         'branches-hybrid': ('#6aaaf2', 'p', '-.', 'Branches, hybrid (DFS at the memory budget)'),
         'branches-textbook': ('#257de0', 'd', ':', 'Branches, textbook AO*'),
         'branches-textbook-hybrid': ('#0d4a96', '8', ':', 'Branches, textbook AO* + DFS (example keys)'),
         'branches-dfs': ('#6aaaf2', 'H', ':', 'Branches, DFS (example keys)'),
         'branches-hybrid-core': ('#0d4a96', '*', '-.', 'Hybrid Branches (rust/, hybrid-branches)'),
         'literati': ('#f47230', 's', '-', 'Literati'),
         'branches-multiway': ('#00b894', '^', '-', 'Branches, multiway splits'),
         'branches-adaptive': ('#00b894', '^', '-', 'Branches, adaptive discretization'),
         'branches-adaptive-textbook': ('#00b894', 'd', ':', 'Branches, adaptive, textbook AO*'),
         'streed': ('#f2a600', 'v', '-', 'STreeD'),
         'gosdt': ('#ee7fac', 'D', '-', 'GOSDT'),
         'gosdt-guess': ('#ee7fac', '*', '--', 'GOSDT with guesses'),
         'cart': ('#008a17', 'P', '-', 'CART, pruned (heuristic)'),
         'dpdt': ('#6a4ce2', 'X', '-', 'DPDT (own penalty)'),
         'licketysplit': ('#ec4647', '<', '-', 'LicketySPLIT (heuristic)'),
         'split': ('#ec4647', '>', '--', 'SPLIT (heuristic)')}
TEXT, TEXT2, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
ORDER = ['branches-binary', 'branches-1thread', 'branches-hybrid', 'branches-textbook', 'branches-textbook-hybrid', 'branches-dfs', 'branches-hybrid-core', 'literati', 'branches-multiway', 'branches-adaptive', 'branches-adaptive-textbook', 'streed', 'contree', 'dl85', 'dpdt', 'gosdt', 'gosdt-guess',
         'licketysplit', 'split', 'lds-dl85', 'ca-dl85', 'cart', 'blossom']
methods = [m for m in ORDER if m in set(df.method)]
# Drawn first, widest: the line width and marker size of each method by its position.
WIDTH = {m: 4.5 if i == 0 else 2.0 for i, m in enumerate(methods)}
SIZE = {m: 95 if i == 0 else 40 for i, m in enumerate(methods)}
# Methods run once per depth, without lambda (DL8.5, DPDT, ConTree on numerical data): no time or memory per lambda.
PER_DEPTH = {m for m in methods if (df[df.method == m].lambd == 0).all()}
# Methods in the figures: those that give a front (not DL8.5, LDS-DL8.5, CA-DL8.5 and Blossom, whose single unpenalised
# tree per depth stretches the x-axis: report only).
plotted = [m for m in methods if m in STYLE]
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
    color, marker = STYLE[m][:2]
    for complete, face in ((True, color), (False, SURFACE)):
        q = d[(d.status == 'complete') == complete]
        ax.scatter(q[x], q[y], s=SIZE[m], marker=marker, facecolors=face, edgecolors=color, linewidths=1.6, zorder=3 + methods.index(m))


def trees_of(d):
    """The trees of the runs `d`: DPDT returns one per penalty of its grid (column trees), the others one per run."""
    if 'trees' not in d or not d.trees.map(lambda t: isinstance(t, list)).any():
        return d
    rows = [dict(t, status=r['status']) for r in d.to_dict('records') for t in (r['trees'] if isinstance(r['trees'], list) else [])]
    return pd.DataFrame(rows) if rows else d


def front_panel(ax, name, depth, subset):
    """The front of each method of `subset` on dataset `name` at depth `depth`."""
    for m in subset:
        d = trees_of(ok[(ok.name == name) & (ok.max_depth == depth) & (ok.method == m)])
        if len(d):
            f = front(d)
            ax.plot(f.leaves, f.accuracy, color=STYLE[m][0], linestyle=STYLE[m][2], linewidth=WIDTH[m], solid_joinstyle='round', solid_capstyle='round', zorder=2)
            points(ax, d, m, 'leaves', 'accuracy')
    ax.set_xlabel('leaves'); ax.set_ylabel('training accuracy')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # Leaves are whole numbers.
    style_axes(ax)


def legend(fig, subset, top=None):
    """Legend above the panels: the methods, then the meaning of filled and hollow markers; on two rows past five
    entries, and on more if the figure is too narrow for them. The space it takes is reserved from the height of the
    figure."""
    label = lambda m: STYLE[m][3] + (' (compact)' if m == 'branches-multiway' else '')
    handles = [plt.Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], linestyle=STYLE[m][2], linewidth=WIDTH[m], markersize=7, label=label(m)) for m in subset]
    handles += [plt.Line2D([], [], color=TEXT2, marker='o', linestyle='', markersize=7, label='completed (proven optimal if exact)'),
                plt.Line2D([], [], color=TEXT2, marker='o', markerfacecolor=SURFACE, linestyle='', markersize=7, label='stopped at a limit')]
    rows = 1 if len(handles) <= 5 else 2
    ncol = min(math.ceil(len(handles) / rows), max(1, int(fig.get_size_inches()[0] // 2.5)))   # An entry takes about 2.5 inches.
    rows = math.ceil(len(handles) / ncol)
    fig.legend(handles=handles, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, 1.0), fontsize=9, labelcolor=TEXT)
    height = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.12 + 0.28 * rows) / height))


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
        for m in [m for m in present if m not in PER_DEPTH]:
            dall = df[(df.name == name) & (df.max_depth == depth) & (df.method == m)].sort_values('lambd')
            for ax, y in ((ax_t, 'time'), (ax_m, 'peak_gb')):
                ax.plot(dall.lambd, dall[y], color=STYLE[m][0], linestyle=STYLE[m][2], linewidth=WIDTH[m], zorder=2)
                points(ax, dall, m, 'lambd', y)
        ax_t.set_xscale('log'); ax_t.set_yscale('log'); ax_t.set_xlabel('lambda'); ax_t.set_ylabel('runtime (s)')
        ax_t.set_title('time per lambda', loc='left')
        ax_m.set_xscale('log'); ax_m.set_yscale('log'); ax_m.set_xlabel('lambda'); ax_m.set_ylabel('peak memory (GB)')
        ax_m.set_title('peak memory per lambda', loc='left')
        for ax in (ax_t, ax_m):
            style_axes(ax)
            log_axes(ax)
    legend(fig, present)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def figures(subset, folder):
    """The figure of every dataset for the methods of `subset`, and an overview of their fronts, in `folder`."""
    os.makedirs(folder, exist_ok=True)
    all_depths = sorted(set(df.max_depth))
    overview, grid = plt.subplots(len(names), len(all_depths), figsize=(4.2 * len(all_depths), 3.0 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        dataset_figure(name, subset, os.path.join(folder, name + '.png'))
        depths = sorted(set(df[df.name == name].max_depth))
        for depth in all_depths:
            ax = grid[i][all_depths.index(depth)]
            if depth in depths:
                front_panel(ax, name, depth, subset)
                ax.set_title('%s, depth %d' % (name, depth), loc='left')
            else:
                ax.set_visible(False)
    legend(overview, subset)
    overview.savefig(os.path.join(folder, 'overview.png'), dpi=110, facecolor=SURFACE)
    plt.close(overview)


# With and without Branches with multiway splits, whose larger trees stretch the x-axis of the fronts.
if 'branches-multiway' in plotted:
    figures(plotted, os.path.join(args.out, 'with_multiway'))
    figures([m for m in plotted if m != 'branches-multiway'], os.path.join(args.out, 'without_multiway'))
else:
    figures(plotted, args.out)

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
swept = [m for m in methods if m not in PER_DEPTH]
lines += ['\nMethods with one run per depth (%s): their time is that of the run, which returns their whole front (DPDT) or a single tree.\n'
          % (', '.join(sorted(PER_DEPTH)) or 'none')]
lines += ['\n## Per lambda\n', '| Dataset | Depth | lambda | ' + ' | '.join('%s accuracy | leaves | time | memory' % m for m in swept) + ' |',
          '|---|---|---|' + '---|' * (4 * len(swept))]
by = {(r['name'], r['method'], r['lambd'], r['max_depth']): r for r in df.to_dict('records')}
for name in names:
    for depth in sorted(set(df[df.name == name].max_depth)):
        for lambd in sorted(set(df[(df.name == name) & (df.max_depth == depth) & df.method.isin(swept)].lambd)):
            cells = []
            for m in swept:
                r = by.get((name, m, lambd, depth))
                if r is None:
                    cells += [''] * 4
                elif r.get('accuracy') != r.get('accuracy') or 'accuracy' not in r:
                    cells += ['×', '', '', '']
                else:
                    t = r['time']
                    cells += ['%.4f%s' % (r['accuracy'], mark(r)), '%d' % r['leaves'], ('%.3f s' % t) if t < 1 else ('%.1f s' % t), '%.2f GB' % r['peak_gb']]
            lines.append('| %s | %d | %g | %s |' % (name, depth, lambd, ' | '.join(cells)))
lines += ['\n## Totals per method\n', '| Method | Runs | Proven | Total time | Mean time per run | Mean peak memory |', '|---|---|---|---|---|---|']
for m in methods:
    d = df[df.method == m]
    lines.append('| %s | %d | %d | %.2f h | %.1f s | %.2f GB |' % (m, len(d), (d.status == 'complete').sum(), d.time.sum() / 3600, d.time.mean(), d.peak_gb.mean()))
open(os.path.join(args.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
print('figures of %d datasets and report.md in %s' % (len(names), args.out))
