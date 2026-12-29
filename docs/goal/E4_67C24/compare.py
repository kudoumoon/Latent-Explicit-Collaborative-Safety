"""Reconstruct B/E per-action paired gains and queue x first-site hits from sealed data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(task, folder):
    rec = json.loads((ROOT/(task+'.receipt.json')).read_text())
    data = []
    for key in ('predictions', 'private'):
        path = folder/(key+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec[key]:
            raise ValueError(key)
        with np.load(path, allow_pickle=False) as z:
            data.append({name: z[name] for name in z.files if name in (
                'keys', 'group', 'ids', 'mask', 'moves', 'labels', 'proof', 'paid__H',
                'queue__H', 'queue__C4', 'hit__H', 'hit__C4', 'risk__H', 'order__H')})
    return data


def paired(a, b, danger, groups):
    gain, loss = a & ~b, b & ~a
    rates = []
    for g in np.unique(groups):
        rows = groups == g
        if danger[rows].any():
            rates.append(float((gain[rows].sum()-loss[rows].sum())/danger[rows].sum()))
    loo = [np.mean(np.delete(rates, i)) for i in range(len(rates))]
    return dict(gain=int(gain.sum()), loss=int(loss.sum()),
                positive=sum(x > 0 for x in rates), equal=sum(x == 0 for x in rates),
                negative=sum(x < 0 for x in rates), mean=float(np.mean(rates)),
                delete_one=[float(min(loo)), float(max(loo))])


def main(bpath, epath):
    b, by = load('c24b1', bpath)
    e, ey = load('c24e1', epath)
    for x, y, fields in ((b, e, ('keys', 'group', 'ids', 'mask', 'moves')),
                         (by, ey, ('labels', 'proof', 'queue__C4', 'hit__C4'))):
        for key in fields:
            np.testing.assert_array_equal(x[key], y[key])
    q = dict(B=by['queue__H'], E=ey['queue__H'], mass=e['paid__H'], C4=ey['queue__C4'])
    hits = dict(B=by['hit__H'][..., 0], E=ey['hit__H'][..., 0], C4=ey['hit__C4'][..., 0])
    for row in q.values():
        if row.shape != (23, 34) or row[:, 1].any() or not (row.sum(1) == 4).all():
            raise ValueError('queue')
    cross = {k: {a: int((r & found).sum()) for a, found in hits.items()} for k, r in q.items()}
    correct = {k: r & hits['E' if k == 'mass' else k] for k, r in q.items()}
    contrasts = {i+'_vs_'+j: paired(correct[i], correct[j], ey['labels'] == 'BLOCK', e['group'])
                 for i, j in [('E', 'B'), ('mass', 'E'), ('E', 'C4'), ('mass', 'C4')]}
    print(json.dumps(dict(cross=cross, contrasts=contrasts), sort_keys=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bpath', type=Path)
    parser.add_argument('epath', type=Path)
    args = parser.parse_args()
    main(args.bpath, args.epath)
