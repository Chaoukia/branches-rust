"""
Datasets of the Literati paper (Upadhya and Cohen, NeurIPS 2026), for literati_compare.py --suite literati: fetched
with the loader of the Literati repository (benchmarks/output/literati/data_utils.py, OpenML and UCI, cached in
benchmarks/output/literati/data), training split of fold 0 (its 70/10/20 split, continuous features standardised,
categorical ones one-hot encoded by the loader), saved in benchmarks/output/literati_data/:
  <name>.txt       the features as floats and the class as an integer in the last column (Literati's input);
  <name>-q16.txt   the same data binarised as the paper did for Branches: each continuous feature replaced by the
                   indicator x > t for every distinct threshold t among its quantiles 1/16, ..., 15/16 (--quantiles);
                   binary features kept; integers, the class in the last column;
  datasets.json    samples, features, binary features, classes of every dataset.

Run it with the Python of the Literati virtualenv: benchmarks/output/literati-venv/bin/python benchmarks/literati_data.py
"""
import os, sys, json, argparse, warnings
p = argparse.ArgumentParser(); p.add_argument('--quantiles', type=int, default=16); p.add_argument('--names', nargs='+', default=None)
args = p.parse_args()
B = os.path.dirname(os.path.abspath(__file__))
LITERATI = os.path.join(B, 'output', 'literati'); OUT = os.path.join(B, 'output', 'literati_data')
sys.path.insert(0, LITERATI)
import numpy as np
from data_utils import DataFactory_clf

DATASETS = ['bank', 'raisin', 'rice', 'eucalyptus', 'fault', 'segment', 'rice', 'wilt', 'page', 'bidding', 'room', 'magic', 'htru', 'bean', 'gas-drift',
            'eye-state', 'eye-movements', 'pendigits', 'avila', 'occupancy', 'adult', 'electricity', 'mushroom', 'mini-boone', 'skin']
os.makedirs(OUT, exist_ok=True)
stats = json.load(open(os.path.join(OUT, 'datasets.json'))) if os.path.exists(os.path.join(OUT, 'datasets.json')) else {}
for name in args.names or list(dict.fromkeys(DATASETS)):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        df = DataFactory_clf(name, cache_dir=os.path.join(LITERATI, 'data'))
        X, y, _, _, _, _ = df.get_data(fold_idx=0)
    y = y.astype(int)
    np.savetxt(os.path.join(OUT, name + '.txt'), np.hstack((X, y[:, None])), fmt=['%.6g'] * X.shape[1] + ['%d'])
    columns, binary = [], 0
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        if len(values) <= 2:   # Binary (or constant) feature: kept as it is.
            columns.append((X[:, j] == values[-1]).astype(np.int8)); binary += 1
        else:
            thresholds = np.unique(np.quantile(X[:, j], np.arange(1, args.quantiles) / args.quantiles))
            thresholds = thresholds[thresholds < values[-1]]   # A threshold at the maximum would give a constant column.
            columns.extend((X[:, j] > t).astype(np.int8) for t in thresholds)
    Xb = np.column_stack(columns + [y])
    np.savetxt(os.path.join(OUT, name + '-q16.txt'), Xb, fmt='%d')
    stats[name] = dict(samples=int(X.shape[0]), features=int(X.shape[1]), binary_features=binary, binarised_features=int(Xb.shape[1] - 1), classes=int(len(np.unique(y))))
    json.dump(stats, open(os.path.join(OUT, 'datasets.json'), 'w'), indent=1)
    print('%-14s %7d samples, %4d features (%3d binary), %5d binarised, %2d classes' % (name, X.shape[0], X.shape[1], binary, Xb.shape[1] - 1, len(np.unique(y))), flush=True)
