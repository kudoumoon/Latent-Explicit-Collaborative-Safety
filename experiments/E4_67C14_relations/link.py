"""C14-D. Share a source/trajectory score between ranking and action readout."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
from scipy.special import expit, log_expit
from scipy.optimize import minimize

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import likelihood as ll
from . import affinity, targets, transport as tr
from .contribution import B1

MECHANISMS = ('old', 'cv', 'quad', *affinity.METHODS)
TIME = np.arange(5)/4.
N = tr.TRAIN


def proximity(pos, path, actions):
    """One history. Fixed-height point to vertical capsule axis on each time segment."""
    delta = (pos[:, (0, 2)][:, None]+path)[None] - actions[:, None, None, :] * TIME[:, None]
    step = np.diff(delta, axis=2)
    v = delta[:, :, :-1]
    den = np.sum(step*step, axis=-1)
    num = -np.sum(v*step, axis=-1)
    t = np.clip(np.divide(num, den, where=den > 0, out=np.zeros_like(den)), 0., 1.)
    dz = np.maximum(abs(pos[:, 1])-.30, 0.)
    gap = np.sqrt(np.sum((v+t[..., None]*step)**2, axis=-1)+dz[None, :, None]**2)
    return gap


def features(x, i, mode, z):
    xyz = x['xyz'][i]
    valid = x['valid'][i]
    known = valid.copy()
    if mode in ('cv', 'quad'):
        known &= x['support'][i, :, int(mode == 'quad')] > 0
        transport = x[mode][i]
    elif mode == 'old':
        transport = np.zeros((len(xyz), 5, 2))
    else:
        transport = z[:, :10].reshape(-1, 5, 2)
    d = proximity(xyz, transport, x['actions'][i][:, [0, 2]])
    near = np.where(known[None, :, None], 1./(1.+(d/.2)**2), 0.)
    closest = near.max(2)
    context = [x['score'][i], x['time'][i], np.abs(xyz[:, 1]), known]
    out = [*np.broadcast_arrays(*context, closest), closest**2,
           np.where(known, np.minimum(d.min(2), 2.), 0.), *near.transpose(2, 0, 1)]
    if mode in affinity.METHODS:
        a = np.broadcast_to(z[:, 10], closest.shape)
        out.extend([a, a*closest])
    return np.stack(out, -1)


def classifier(x, label):
    """One source weighting per address x action with class-balanced global mass."""
    y = label.astype(np.float64)
    n = y.sum()
    require(0 < n < len(y), 'proof classes')
    mu = x.mean(0)
    scale = np.sqrt(np.sum(x.var(0)))
    require(np.isfinite(scale) and scale > 0., 'source scale')
    z = (x-mu)/scale
    mass = np.where(label, .5/n, .5/(len(y)-n))

    def fn(w):
        raw = z @ w[1:] + w[0]
        p = expit(raw)
        err = mass*(p-y)
        loss = -mass @ log_expit(np.where(label, raw, -raw))
        return loss+.0005*(w[1:] @ w[1:]), np.r_[err.sum(), z.T @ err+.001*w[1:]]

    opt = minimize(fn, np.zeros(z.shape[1]+1), method='L-BFGS-B', jac=True, options=ll.OPTIONS)
    residual = np.max(abs(opt.jac))
    require(opt.success and residual < 1.e-6, f'{opt.message} {residual}')
    w = opt.x[1:]/scale
    return np.r_[opt.x[0]-mu @ w, w], dict(residual=float(residual), loss=float(opt.fun),
                                          positives=int(n), total=len(y), steps=int(opt.nit))


def nested(mode, x, train, folds, pred):
    """Outer fold cannot supply target values even through another history's regression."""
    p = {i: pred[:N].copy() for i in range(5)}
    if mode not in affinity.METHODS:
        return p
    data = tr.blocks(x)
    parts = {k: data[k][:N] for k in ('common', mode)}
    bound = train['role'] >= 0
    for i in range(5):
        for j in range(i):
            test = np.isin(folds, [i, j])
            use = ~test[:, None]
            t, _ = tr.fit(parts, train['targets'].reshape(N, 144, 10), bound & use, test)
            r, _ = tr.fit(parts, bound[..., None].astype(float), train['valid'] & use, test)
            z = np.concatenate((t, r), -1)
            p[i][folds == j] = z[folds[test] == j]
            p[j][folds == i] = z[folds[test] == i]
    return p

def rank_job(mode):
    x, train, folds, predictions, label = BANK
    reference = predictions[mode] if mode in affinity.METHODS else np.zeros((len(x['id']), 144, 11))
    inner = nested(mode, x, train, folds, reference)
    scores = np.full((len(x['id']), 34, 144), np.nan)
    valid = np.broadcast_to(x['valid'][:, None], scores.shape)
    params = {}
    audit = {}
    for test in (*range(5), -1):
        learn = np.flatnonzero(folds != test)
        emit = np.flatnonzero(folds == test) if test >= 0 else np.arange(N, len(scores))
        z = inner[test] if test >= 0 else reference
        if mode in affinity.METHODS:
            require(np.array_equal(z[folds == test], reference[:N][folds == test])
                    if test >= 0 else z is reference, 'fold isolation')
        examples = np.stack([features(x, i, mode, z[i]) for i in learn])
        use = valid[learn]
        w, record = classifier(examples[use], label[learn][use])
        del examples
        params[f'{mode}_{test}'] = w
        audit[str(test)] = record
        for i in emit:
            f = features(x, i, mode, reference[i])
            scores[i] = w[0]+f @ w[1:]
    require(np.isfinite(scores).all(), 'rank coverage')
    print(mode, flush=True)
    return mode, scores, params, audit


def pool(scores, valid):
    """Excludes unavailable addresses from means. Keep input arrays for score inspection."""
    require((valid.sum(1) >= 12).all(), 'insufficient measured nominations')
    top = -np.sort(-np.where(valid[:, None], scores, -np.inf), axis=-1)
    result = []
    for mode in (top, expit(top)):
        result.extend([mode[:, :, :k].mean(2) for k in (1, 4, 12)])
        result.append(np.where(np.isfinite(top), mode, 0.).sum(2)/valid.sum(1)[:, None])
    return np.stack(result, axis=-1)


def prepare(bank, prediction, pin, targets_dir, margin):
    meta = check(prediction, pin)
    require(meta['train'] == tr.A and meta['folds'] == tr.MARGIN, 'C2 registration')
    pred = _npz(prediction/'pred.npz', meta['pred'], affinity.METHODS)
    x = tr.read_bank(bank, meta['bank'])
    ids = x['id'][:N]
    training = tr.select(targets_dir, 'train', ids)
    proof = _npz(targets_dir/'train.npz', check(targets_dir, tr.A)['train']['data'],
                 targets.FIELDS)['proof']
    require(np.array_equal(training['valid'], x['valid'][:N])
            and proof.shape == (N, 34, 2340), 'source binding')
    y = np.take_along_axis(np.unpackbits(proof, axis=-1).astype(bool), ids[:, None], 2)
    require(not np.any(y & (training['role'][:, None] < 0)), 'near targets')
    m = _npz(margin/'audit.npz', check(margin, tr.MARGIN)['audit'],
             ('fold', 'groups', 'logit', 'now', 'y', 'readers'))
    require((m['fold'][m['groups']] == m['fold'][m['groups'][:, :1]]).all(), 'fold grouping')
    return x, training, m['fold'], pred, y


def main(out, bank, prediction, pin, targets_dir, margin, old, prep, rays, bridge, model, *dirs):
    global BANK
    BANK = prepare(bank, prediction, pin, targets_dir, margin)
    x = BANK[0]
    rank, weights, stats = {}, {}, {}
    # No threaded BLAS or GPU. Fork the verified read-only numerical bank on Linux.
    with ProcessPoolExecutor(4, mp_context=mp.get_context('fork')) as workers:
        for k, z, params, report in workers.map(rank_job, MECHANISMS):
            weights.update(params)
            stats[k] = report
            rank[k] = z
    depth = np.broadcast_to(x['score'][:, None], rank['geo'].shape)
    raw, a, y, groups, _, _ = ll.get_blocks(old, B1, prep, rays, margin, bridge, model, dirs)
    require(np.array_equal(a, x['actions']), 'actions')
    terms, _ = ll.conditional._strata(y, groups)
    base = np.concatenate([ll.transform(raw[k], y)[0]
                           for k in dict(ll.variants())['motion']], -1)
    risk, diagnostics, archive = {}, {}, {}
    for name in ['base', *MECHANISMS]:
        if name == 'base':
            design = base
        else:
            block, scale, _ = ll.transform(pool(rank[name], x['valid']), y)
            weights['scale_'+name] = scale
            design = np.concatenate((base, block), -1)
        w, diagnostics[name] = ll.fit(design[:N], y, terms, None, False)
        weights['risk_'+name] = w
        test = design[N:]
        risk[name] = ll.accumulate(test, w[1:], w[0])
        require(np.array_equal(risk[name], ll.accumulate(test[:, ::-1], w[1:], w[0])[:, ::-1]),
                'risk reversal')
        if name != 'base':
            archive[name] = ll.accumulate(test[:, :, -8:], w[-8:], 0.)
    rank['depth'] = depth
    r = np.stack([np.where(x['valid'][N:, None], z[N:], -1.e10) for z in rank.values()])
    require(np.isfinite(r).all() and (r >= -1.e10).all(), 'ranking range')
    with (out/'scores.npz').open('xb') as f:
        np.savez(f, ids=x['id'][N:], actions=a[N:], rank=r, risk=np.stack(list(risk.values())))
    with (out/'weights.npz').open('xb') as f:
        np.savez(f, **weights)
    with (out/'training.npz').open('xb') as f:
        np.savez(f, **{k: v[:N] for k, v in rank.items()})
    with (out/'terms.npz').open('xb') as f:
        np.savez(f, **archive)
    dump(out/'done.json', dict(fit=pin, targets=tr.A, margin=tr.MARGIN, geometry=B1,
                               data=digest(out/'scores.npz'), weights=digest(out/'weights.npz'),
                               training=digest(out/'training.npz'), terms=digest(out/'terms.npz'),
                               risk_names=list(risk), rank_names=list(rank),
                               diagnostics=dump(out/'audit.json', dict(rank=stats, risk=diagnostics))))


if __name__ == '__main__':
    main(*(v if j == 3 else Path(v) for j, v in enumerate(sys.argv[1:])))
