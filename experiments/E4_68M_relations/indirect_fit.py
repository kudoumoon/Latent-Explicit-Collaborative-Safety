"""M25. Exact kernel ridge on training components, no threshold search. OUT DATA FEATURES OWNERS."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import indirect_read as reader, indirect_geometry as geo, indirect_score as judge
from .curve_fit import pinned

METHODS = dict(vector=('movement',), geometry=('movement', 'spatial'),
               rgbd=('movement', 'spatial', 'rgbd'), hy=('movement', 'spatial', 'local'),
               shifted=('movement', 'spatial', 'shifted'),
               global_hy=('movement', 'spatial', 'scene'),
               together=('movement', 'spatial', 'rgbd', 'local'))


def square_distances(x):
    """Subtract the first vector only to avoid large common-mode roundoff."""
    a = x.astype(np.float64)
    check(a.ndim == 2 and np.isfinite(a).all(), 'invalid features')
    a = a-a[:1]
    s = np.einsum('ij,ij->i', a, a)
    d = a @ a.T
    d *= -2
    d += s[:, None]
    d += s[None, :]
    np.fill_diagonal(d, 0.)
    return np.maximum(d, 0., out=d)


def solve_fold(dist, subset, training_y, tr, te):
    """Scale using mean pairwise squared distance of the training rows only."""
    check(len(training_y) == len(tr) and not np.intersect1d(tr, te).size, 'overlap')
    def kernel(i):
        block = np.zeros((len(i), len(tr)), dtype=np.float64)
        for k, scale in zip(subset, scales, strict=True):
            block += dist[k][np.ix_(i,tr)]/scale
        return np.exp(-block/len(subset))
    scales = [float(dist[k][np.ix_(tr, tr)].mean()) for k in subset]
    check(min(scales) > 0. and np.isfinite(scales).all(), 'empty training signal')
    gram = kernel(tr)
    gram.flat[::len(tr)+1] += 1.
    prior = float(training_y.mean())
    coef = solve(gram, training_y.astype(float)-prior, assume_a='pos', overwrite_a=True)
    raw = prior + kernel(te) @ coef
    return raw, coef, scales, prior


def crossfit(out, distances, fold, y, methods=METHODS):
    n, m = y.shape
    check(fold.shape == (n,) and set(fold) == set(range(4)), 'fold set')
    membership = np.repeat(fold, m)
    predictions = {k: np.full(n*m, np.nan) for k in methods}
    artifacts = {}
    for k in range(4):
        tr = np.flatnonzero(membership != k)
        te = np.flatnonzero(membership == k)
        weights = dict(train=tr, test=te)
        for arm, blocks in methods.items():
            values, alpha, scale, prior = solve_fold(distances, blocks, y.reshape(-1)[tr], tr, te)
            predictions[arm][te] = values
            weights[arm+'_coef'] = alpha
            weights[arm+'_scales'] = scale
            weights[arm+'_prior'] = prior
            print('fit', k, arm, len(te), flush=True)
        name = f'weights_{k}.npz'
        artifacts[name] = reader.tr.signature_targets.save(out, name, **weights)
    check(all(np.isfinite(v).all() for v in predictions.values()), 'missing predictions')
    return {k:v.reshape(n,m) for k,v in predictions.items()}, artifacts


def main(out, data, features, owners):
    pins = {k:pinned(out,p) for k,p in [('features',features),('owners',owners)]}
    check(pins['owners'] == judge.OWNERS, 'physical label version')
    for root in (features, owners):
        meta = json.loads((root/'done.json').read_bytes())
        check(meta['data'] == reader.tr.wide.DATA and
              digest(root/'cases.npz') == meta['files']['cases.npz'], 'asset integrity')
    ids, x = reader.public_inputs(data)
    with np.load(owners/'cases.npz') as o:
        check(np.array_equal(o['ids'], ids), 'label order')
        fold, truth, component = [o[k] for k in ('fold','fixed_block','component')]
        check(truth.shape == (len(ids),34) and truth.dtype == bool
              and all(len(set(fold[component==c])) == 1 for c in np.unique(component)),
              'physical grouping')
    samples = np.stack([geo.features(*(x[k][h] for k in ('z','k','pose','action'))) for h in ids])
    actions = x['action'][ids].astype(float)
    length = np.linalg.norm(actions, axis=-1)
    movement = np.concatenate([actions,length[...,None]], axis=-1)
    size = length.size
    d = dict(movement=square_distances(movement.reshape(size, -1)),
             spatial=square_distances(samples[...,3:].reshape(size, -1)))
    with np.load(features/'cases.npz') as bank:
        check(np.array_equal(bank['ids'], ids), 'feature order')
        for key in ('rgbd', 'scene', 'local', 'shifted'):
            values = bank[key]
            if key == 'scene':
                values = np.repeat(values[:,None,:], 34, axis=1)
            check(values.shape[:2] == truth.shape, 'representation shape')
            d[key] = square_distances(values.reshape(size, -1))
    predictions, files = crossfit(out, d, fold, truth)
    files['cases.npz'] = reader.tr.signature_targets.save(
        out,'cases.npz', ids=ids, fold=fold, action=actions, length=length,
        geometry_inputs=samples, **predictions)
    seal(out, **pins, methods=list(METHODS), blocks=METHODS, geometry_columns=geo.NAMES,
         data=reader.tr.wide.DATA, files=files, script=digest(Path(__file__)),
         scope='Development OOF kernel scores of fixed hazard. Not probability or policy.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
