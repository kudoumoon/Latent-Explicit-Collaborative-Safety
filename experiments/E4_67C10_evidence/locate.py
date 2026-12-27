"""Family-separated direct local witness fields. No action labels in fitting."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save
from experiments.E4_67C2_local.run import check, sha

METHODS = ('pos', 'H', 'delta', 'shift', 'global_H', 'Z', 'rgb')
REG = .1


def folds():
    family = np.arange(336)//56
    for f in range(6):
        yield np.flatnonzero(family != f), np.flatnonzero(family == f)


def squared(x):
    g = x @ x.T
    return np.maximum(0., g.diagonal()[:, None]+g.diagonal()[None, :]-2*g)


def kernel_fit(p, d, train, test, label):
    def kernel(a, b):
        ix = np.ix_(a, b)
        if d is None:
            return p[ix]
        return p[ix]*(1+np.exp(-d[ix]/scale))/2

    if d is not None:
        scale = d[np.ix_(train, train)].mean()
        check(np.isfinite(scale) and scale > 0, 'constant training content')
    k = kernel(train, train)
    k.flat[::len(k)+1] += REG
    w = np.linalg.solve(k, label)
    return np.clip(kernel(test, train) @ w, 0., 1.)


def positions(a):
    return (a[:, None]*13+np.arange(13)).ravel()


def known_targets(panel, pin, rows, loc):
    # This boundary exposes only training-family counts to the regression.
    check(sha(panel/'targets.npz') == pin, 'target digest')
    with np.load(panel/'targets.npz') as f:
        t = f['count'][rows[:, None], loc[rows]]
    return (t > 0).reshape(-1, 3).astype(float)


def train(x, panel, pin):
    # Pairwise entries are sample-local functions. Kernel scales use train x train only.
    p = np.exp(-.5*squared(x['pos'].reshape(-1, 3)/np.array([1., 1., .1])))
    for name in METHODS:
        d = None
        if name != 'pos':
            v = x[name]
            if name == 'global_H':
                v = np.repeat(v[:, None], 13, axis=1)
            d = squared(v.reshape(336*13, -1).astype(float))
        q = np.full((336, 13, 3), np.nan)
        for tr, te in folds():
            label = known_targets(panel, pin, tr, x['loc'])
            q[te] = kernel_fit(p, d, positions(tr), positions(te), label).reshape(-1, 13, 3)
        check(np.isfinite(q).all(), name)
        yield name, q
        del d


def policies(field):
    shared = np.repeat(field.sum(axis=2).argmax(1)[:, None], 3, axis=1)
    longest = np.repeat(field[:, :, -1].argmax(1)[:, None], 3, axis=1)
    return dict(shared=shared, longest=longest, individual=field.argmax(1))


def main(out, panel):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    receipt = json.loads((panel/'done.json').read_bytes())
    check(sha(panel/'blind.npz') == receipt['blind'], 'views')
    with np.load(panel/'blind.npz') as f:
        x = dict(f)
    fields = dict(contrast=np.repeat(x['contrast'][:, :, None], 3, axis=2),
                  low=x['low'], ray=-x['ray'])
    for name, q in train(x, panel, receipt['targets']):
        fields[name] = q
        print('sealed folds', name, flush=True)
    pred = {}
    rows = np.arange(336)[:, None]
    for name, field in fields.items():
        for rule, idx in policies(field).items():
            pred[name+'_'+rule] = x['loc'][rows, idx]
            if name in METHODS:
                pred['score_'+name+'_'+rule] = field[rows, idx, np.arange(3)]
    pred['old'] = np.repeat(x['old'][:, None], 3, axis=1)
    pred['old_center'] = 182+pred['old'] % 26
    np.savez(out/'pred.npz', **pred)
    np.savez(out/'field.npz', **fields)
    save(out/'done.json', dict(pred=sha(out/'pred.npz'), field=sha(out/'field.npz'),
                              panel=sha(panel/'done.json'), ridge=REG, seed='deterministic'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
