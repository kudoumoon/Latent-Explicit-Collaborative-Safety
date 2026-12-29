"""C7-E. Forecast the result of one physical query before reading development depth."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7D_support.predict import (
    C4, USE, SEED, check, inputs, raw, standard, close, read, sha, save, index, scores)
from experiments.E4_67C4_safety.head import weights
from experiments.E4_67C3_views.pairs import GEOM

D = 'f73e7be667f88c9c569508c8e70e807a557d6ed5abcaa138097bbe01b6619623'
FITS = ('full', 'geometry', 'vae', 'binary')
ARMS = FITS+('axis', 'slot', 'shift')
REF = ('c4', 'cg', 'relation', 'unpaired', 'cover')


def layout(bins, cmd):
    c = bins.sum(2)
    a, j = np.nonzero(c > 0)
    mass = c[a, j].astype(float)
    q = bins[a, j]/mass[:, None]
    f = np.column_stack((cmd[a], np.log(mass/320)))
    return a, j, q, f


def field(x, model, transform):
    z = x['G'] @ model['G']
    if 'V' in model:
        z += x['V'] @ model['V']
    if 'H' in model:
        h = x['H'] @ model['H']
        if transform:
            grid = h.reshape(-1, 15, 26, h.shape[-1])
            if transform == 'shift':
                grid = np.roll(grid, 13, axis=2)
            elif transform == 'axis':
                grid = grid.mean(1, keepdims=True)+grid.mean(2, keepdims=True)-grid.mean(
                    (1, 2), keepdims=True)
            elif transform == 'slot':
                grid = np.broadcast_to(grid.mean((1, 2), keepdims=True), grid.shape)
            else:
                raise ValueError(transform)
            h = grid.reshape(h.shape)
        z += h
    return z.reshape(len(z), 8, -1)


def probabilities(x, bins, cmd, model, transform=None):
    a, j, q, f = layout(bins, cmd)
    z = field(x, model, transform)
    logits = np.einsum('ni,nik->nk', q, z[j])+f @ model['cmd']
    prob = np.exp(logits-np.logaddexp.reduce(logits, 1, keepdims=True))
    close(prob.sum(1), 1.)
    check(np.isfinite(prob).all(), 'predictions')
    return a, j, prob


def load_models(folder):
    ix = json.loads((folder/'index.json').read_bytes())
    state = read(folder, 'models.npz', ix['models'])
    return {m: {k.split('__')[1]: v for k, v in state.items() if k.startswith(m+'__')}
            for m in FITS}


def dataset(train, fi, gi, feat, geom, labels, ix, norm):
    groups = [gi[i]['group'] for i in train]
    mass = weights(groups, [1]*len(train))
    arrays, data = [], []
    n = 0
    for h, i in enumerate(train):
        row = raw(i, feat, geom, fi, gi)
        x = standard(row, norm)
        y = read(labels, i+'.npz', ix['files'][i])
        check(np.array_equal(row['d'].sum(-1) > 0, y['mask']), 'query support')
        a, j, q, f = layout(row['d'], row['cmd'])
        size = np.bincount(a, minlength=34)
        check(np.array_equal(size > 0, USE), 'actions')
        w = mass[h]/(33*size[a])
        arrays.append((n+j, q, f, y['state'][a, j].astype(np.int64), w))
        data.append(x)
        n += len(x['G'])
    rows = [np.concatenate(col) for col in zip(*arrays)]
    prior = np.bincount(rows[3], weights=rows[4], minlength=4)
    counts = np.bincount(rows[3], minlength=4)
    close(prior.sum(), 1.)
    check(counts[0] == 12281, 'support positives')
    x = {k: torch.from_numpy(np.vstack([r[k] for r in data])) for k in ('H', 'G', 'V')}
    check(all(v.dtype == torch.float64 for v in x.values()), 'FP64')
    return x, tuple(map(torch.from_numpy, rows)), counts.tolist(), prior.tolist()


def fit_one(name, x, data):
    j, q, f, outcome, w = data
    classes = 2 if name == 'binary' else 4
    y = (outcome != 0).long() if classes == 2 else outcome
    channels = {'geometry': ('G',), 'vae': ('G', 'V')}.get(name, ('G', 'H'))
    dims = {k: (x[k].shape[1], 8*classes) for k in channels}
    dims['cmd'] = (5, classes)
    p = {k: torch.zeros(size, dtype=torch.float64, requires_grad=True) for k, size in dims.items()}
    opt = torch.optim.Adam(p.values(), lr=.03)
    trace = []
    for step in range(80):
        opt.zero_grad()
        field = sum(x[k] @ p[k] for k in channels).reshape(-1, 8, classes)
        logits = torch.bmm(q[:, None, :], field[j]).squeeze(1)+f @ p['cmd']
        ce = w @ F.cross_entropy(logits, y, reduction='none')
        loss = ce+.0001*sum(v.square().sum() for v in p.values())
        check(bool(torch.isfinite(loss)), 'loss')
        loss.backward()
        check(all(torch.isfinite(v.grad).all().item() for v in p.values()), 'gradient')
        opt.step()
        trace.append([step+1, ce.item(), loss.item()])
        if step in (0, 19, 39, 59, 79):
            print(name, trace[-1], flush=True)
    return {k: v.detach().numpy().copy() for k, v in p.items()}, trace


def main(out, feat, geom, fit, job, previous, labels, pin):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    fi, gi, _, train, dev = inputs(feat, geom, fit)
    ix, c4, old = index(labels, pin), index(job, C4), index(previous, D)
    check(ix['geom'] == GEOM and ix['split'] == 'train' and
          set(ix['files']) == set(train) and ix['prediction'] is None, 'train split')
    norm = read(job, 'fitted.npz', c4['model'])
    x, data, counts, prior = dataset(train, fi, gi, feat, geom, labels, ix, norm)
    print('training', counts, prior, flush=True)
    models, losses = {}, {}
    for name in FITS:
        models[name], losses[name] = fit_one(name, x, data)
    del x, data
    state = save(out/'models.npz', {m+'__'+k: v for m, p in models.items() for k, v in p.items()})
    with (out/'loss.json').open('x') as f:
        json.dump(losses, f, allow_nan=False)
    files = {}
    for i in dev:
        row = raw(i, feat, geom, fi, gi)
        x = standard(row, norm)
        frozen = read(previous, i+'.npz', old['files'][i])
        check(np.array_equal(frozen['bins'], row['d']), 'C7-D alignment')
        record = {}
        for arm in ARMS:
            m = arm if arm in FITS else 'full'
            a, j, record[arm] = probabilities(x, row['d'], row['cmd'], models[m],
                                             None if arm in FITS else arm)
        record.update(a=a, j=j, c4_alarm=frozen['c4'] >= 0)
        for method in ('c4', 'relation', 'unpaired'):
            record[method] = scores(row['d'], frozen[method+'_z'])[a, j]
        record['cg'] = frozen['cg'][a, j]
        record['cover'] = row['d'].sum(2)[a, j]
        check(all(np.isfinite(v).all() for v in record.values()), 'sealed values')
        files[i] = save(out/(i+'.npz'), record)
        print('sealed', i, flush=True)
    with (out/'index.json').open('x') as f:
        json.dump(dict(files=files, models=state, trace=sha(out/'loss.json'), train=pin,
                       geom=GEOM, previous=D, c4=C4, counts=counts, prior=prior, seed=SEED), f)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:8]), sys.argv[8])
