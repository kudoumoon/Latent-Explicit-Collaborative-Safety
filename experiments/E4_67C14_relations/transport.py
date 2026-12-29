"""C14-C2. Train a point-transport readout, keeping development labels sealed."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, KEYS, PINS
from experiments.E4_67C11_value.value_predict import MARGIN, TRAIN
from . import targets, affinity as a

A = '2d1cdf3b0084115262f18c70ee5afb9ef7d3a7f9117e92e1d3cc9962c33af45c'
RIDGE = .001


def read_bank(folder, pin):
    stamp = check(folder, pin)
    require(stamp['pins'] == PINS and stamp['order'] == a.ORDER.tolist()
            and sorted(stamp['records']) == list(KEYS), 'relation bank')
    rows = [_npz(folder/(key+'.npz'), stamp['records'][key], a.FIELDS) for key in KEYS]
    return {k: np.stack([r[k] for r in rows]) for k in a.FIELDS}


def select(folder, split, ids):
    ref = check(folder, A)[split]
    target = _npz(folder/(split+'.npz'), ref['data'], targets.FIELDS)
    i = np.arange(len(ids))[:, None]
    return {k: target[k][i, ids] for k in ('role', 'targets', 'valid', 'triad')}


def blocks(x):
    n, k = x['time'].shape
    xyz = x['xyz']
    value = np.concatenate((xyz/(1.+np.linalg.norm(xyz, axis=-1, keepdims=True)),
                            x['time'][..., None], x['score'][..., None],
                            x['valid'][..., None], x['support'],
                            x['cv'].reshape(n, k, -1), x['quad'].reshape(n, k, -1)), -1)
    return dict(common=value, **{key: x[key].reshape(n, k, -1) for key in a.METHODS})


def fit(parts, y, eligible, apply):
    """Masked weighted regression. Only histories with labels contribute."""
    ix, j = np.nonzero(eligible)
    w = 1./eligible.sum(1)[ix]
    w /= w.sum()
    params, train, pred = {}, [], []
    for name, data in parts.items():
        x = data[ix, j]
        mu = w @ x
        x = x-mu
        scale = np.sqrt(w @ np.sum(x*x, axis=1))
        require(scale > 0 and np.isfinite(scale), name)
        params[name] = np.r_[mu, scale]
        train.append(x/scale)
        pred.append((data[apply]-mu)/scale)
    z = np.concatenate(train, axis=1)
    t = y[ix, j]
    centre = w @ t
    left = z.T*w
    matrix = left @ z + RIDGE*np.eye(z.shape[1])
    cross = left @ (t-centre)
    coef = np.linalg.solve(matrix, cross)
    require(np.max(abs(matrix @ coef-cross)) < 1.e-10, 'normal equations')
    out = np.concatenate(pred, axis=-1) @ coef + centre
    return out, dict(coef=coef, centre=centre, **params)


def predict(x, target, fold):
    bound = target['role'] >= 0
    valid = x['valid'][:TRAIN]
    require(np.array_equal(valid, target['valid']) and not (bound & ~valid).any(),
            'train geometry')
    y = target['targets'].reshape(TRAIN, 144, 10)
    # The second readout estimates support for this proxy definition only.
    indicator = bound[..., None].astype(float)
    design = blocks(x)
    result = {}
    params = {}
    for mode in a.METHODS:
        parts = {k: design[k] for k in ('common', mode)}
        z = np.full((*x['time'].shape, 11), np.nan)
        for test in (*range(5), -1):
            use = (fold != test)[:, None]
            apply = np.r_[fold == test, np.full(len(z)-TRAIN, test == -1)]
            for name, output, mask, sl in [('motion', y, bound, slice(0, 10)),
                                            ('proxy', indicator, valid, slice(10, 11))]:
                value, weights = fit(parts, output, mask & use, apply)
                z[apply, :, sl] = value
                for k, v in weights.items():
                    params[f'{mode}_{test}_{name}_{k}'] = v
        require(np.isfinite(z).all(), mode)
        result[mode] = z
        print(mode, flush=True)
    return result, params


def main(out, bank, pin, folder, margin):
    x = read_bank(bank, pin)
    train = select(folder, 'train', x['id'][:TRAIN])
    m = _npz(margin/'audit.npz', check(margin, MARGIN)['audit'],
             ('fold', 'groups', 'logit', 'now', 'y', 'readers'))
    fold = m['fold']
    require(np.array_equal(np.unique(fold), np.arange(5))
            and (fold[m['groups']] == fold[m['groups'][:, :1]]).all(), 'scene folds')
    pred, params = predict(x, train, fold)
    with (out/'pred.npz').open('xb') as f:
        np.savez(f, **pred)
    with (out/'weights.npz').open('xb') as f:
        np.savez(f, **params)
    dump(out/'done.json', dict(bank=pin, train=A, folds=MARGIN, pred=digest(out/'pred.npz'),
                               weights=digest(out/'weights.npz'), methods=list(a.METHODS)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
