"""C15-C2. Preserve within-slot source/trajectory interactions before risk readout."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, KEYS
from experiments.E4_67C13_applicability import likelihood as ll
from experiments.E4_67C14_relations import affinity, link, transport, contribution
from . import tokens

N = ll.TRAIN
SLOTS = 12
VIS = tokens.NAMES[:-1]


def closeness(x, i, pred):
    path = pred[:, :10].reshape(-1, 5, 2)
    d = link.proximity(x['xyz'][i], path, x['actions'][i][:, [0, 2]])
    r = 1./(1.+(d/.2)**2)
    require(np.array_equal(link.features(x, i, 'geo', pred)[..., 7:11], r),
            'C14 four segment replay')
    return r


def group(x):
    return x.reshape(*x.shape[:-2], SLOTS, 12, x.shape[-1])


def centre(x):
    u = group(x)
    return (u-u.mean(-2, keepdims=True)).reshape(x.shape)


def outer(r, f):
    """Contract sources, never channels, before summing over histories' own slots."""
    n, a, m, t = r.shape
    require(f.shape[:2] == (n, m), 'address dimension')
    return (r.transpose(0, 1, 3, 2).reshape(n, a*t, m) @ f).reshape(n, a, -1)/m


def separate(r, f):
    return outer(group(r).mean(-2), group(f).mean(-2)), outer(centre(r), centre(f))


def attribute(r, f, weight):
    q = centre(f) @ weight.T
    rho = centre(r)
    return rho, q, np.einsum('hait,hit->hai', rho, q)/q.shape[1]


def rotations(rho, q):
    for k in range(1, 12):
        other = np.roll(group(q), k, axis=-2).reshape(q.shape)
        yield np.einsum('hait,hit->ha', rho, other)/q.shape[1]


def read(folder, pin, ids):
    meta = check(folder, pin)
    require(meta['bank'] == tokens.FIELD and tuple(meta['records']) == KEYS, 'tokens')
    data = {k: np.empty((*ids.shape, d)) for k, d in zip(tokens.NAMES, tokens.DIMS)}
    for i, key in enumerate(KEYS):
        z = _npz(folder/(key+'.npz'), meta['records'][key], ('ids', *tokens.NAMES))
        require(np.array_equal(z['ids'], ids[i]), 'unaligned features')
        for k in data:
            data[k][i] = z[k]
    return data


def train(out, key, base, extra, y, terms, feats, r):
    predictions, items, params = {}, {}, {}
    design = np.concatenate([base, *extra], axis=-1)
    w, info = ll.fit(design[:N], y, terms, None, False)
    params['beta'] = w
    z = ll.accumulate(design[N:], w[1:], w[0])
    require(z.tobytes() == ll.accumulate(design[N:, ::-1], w[1:], w[0])[:, ::-1].tobytes(),
            'candidate reversal')
    predictions[key] = z
    if feats:
        f, scales = feats
        for i, value in enumerate(scales):
            params['scale'+str(i)] = value
        mu, mul = scales[-1]
        d = len(mu)
        effective = w[-d:]*mul
        rho, q, parts = attribute(r[N:], f[N:], effective.reshape(4, -1))
        # Remove the raw cross-moment, keeping training centring and the intercept.
        fixed = ll.accumulate(design[N:, :, :-d], w[1:-d], w[0]-mu@effective)
        err = np.max(np.abs(z-fixed-parts.sum(2)))
        rolled = np.stack(list(rotations(rho, q)))
        require(err < 1.e-9 and np.max(abs(rolled.sum(0)+parts.sum(2))) < 1.e-9,
                'binding or rotation identity')
        info.update(error=float(err), dimension=d)
        items.update(q=q, parts=parts)
        predictions[key+'_cut'] = fixed
        if key in ('H', 'X'):
            for j, offset in enumerate(rolled):
                predictions[f'{key}_rotate{j+1}'] = fixed+offset
    with (out/(key+'.npz')).open('xb') as f:
        np.savez(f, **items, **params, **predictions)
    print(key, info, flush=True)
    return {key: dict(fit=info, fields=list(predictions), sha=digest(out/(key+'.npz')))}


def feature_job(key):
    # Forked workers inherit the same read-only bank. No file handles are shared.
    f = data[key]
    length = np.linalg.norm(f, axis=-1, keepdims=True)
    f = f/np.maximum(1.e-12, length)
    u, c = separate(r, f)
    u, us, _ = ll.transform(u, y)
    c, cs, _ = ll.transform(c, y)
    result = train(out, key+'_U', explicit, [u], y, terms, None, r)
    result.update(train(out, key, explicit, [u, c], y, terms, (f, [us, cs]), r))
    return result


def main(folder, features, pin, bank, prediction, old, prep, rays, margin, bridge, model, *dirs):
    global out, data, r, explicit, y, terms
    out = folder
    x = transport.read_bank(bank, tokens.FIELD)
    flow = check(prediction, tokens.MOVE)
    path = _npz(prediction/'pred.npz', flow['pred'], affinity.METHODS)['geo']
    require(x['valid'].all() and flow['bank'] == tokens.FIELD, 'geometry')
    raw, a, y, groups, _, _ = ll.get_blocks(old, contribution.B1, prep, rays, margin,
                                            bridge, model, dirs)
    require(np.array_equal(x['actions'], a), 'roster')
    terms, _ = ll.conditional._strata(y, groups)
    base = np.concatenate([ll.transform(raw[k], y)[0]
                           for k in dict(ll.variants())['motion']], axis=-1)
    del raw
    r = np.stack([closeness(x, i, pred) for i, pred in enumerate(path)])
    require(r.shape == (321, 34, 144, 4) and (r > 0).all() and (r <= 1.).all(), 'closeness')
    data = read(features, pin, x['id'])
    record = np.concatenate([transport.blocks(x)['common'], x['geo'].reshape(321, 144, -1),
                             x['xyz'], data.pop('address'), path], axis=-1)
    mu, sd = record[:N].mean((0, 1)), record[:N].std((0, 1))
    keep = sd > 1.e-12
    f = np.concatenate([np.ones((*record.shape[:2], 1)), (record[..., keep]-mu[keep])/sd[keep]], -1)
    u, c = separate(r, f)
    u, us, _ = ll.transform(u, y)
    c, cs, _ = ll.transform(c, y)
    with (out/'alignment.npz').open('xb') as file:
        np.savez(file, ids=x['id'][N:], actions=a[N:], r=r[N:], mu=mu, sd=sd)
    runs = train(out, 'base', base, [], y, terms, None, r)
    runs.update(train(out, 'X_U', base, [u], y, terms, None, r))
    runs.update(train(out, 'X', base, [u, c], y, terms, (f, [us, cs]), r))
    explicit = np.concatenate([base, u, c], axis=-1)
    with ProcessPoolExecutor(2, mp_context=mp.get_context('fork')) as pool:
        for item in pool.map(feature_job, VIS):
            runs.update(item)
    dump(out/'done.json', dict(source=pin, geometry=tokens.MOVE, bank=tokens.FIELD,
                               align=digest(out/'alignment.npz'), runs=runs,
                               inputs=[digest(d/'done.json') for d in
                                       (old, prep, rays, margin, bridge, model, *dirs)]))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
