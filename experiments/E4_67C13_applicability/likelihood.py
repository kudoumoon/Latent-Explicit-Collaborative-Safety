"""C13-B2. Training-only likelihoods, fixed predictors, sealed dev reads."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from wms.safemove import require
from experiments.E4_67C11_value import conditional, risk_train
from experiments.E4_67C11_value.risk_learn import OPTIONS, GRAD_LIMIT
from experiments.E4_67C11_value.risk_dot import accumulate
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.ray_extract import _npz, PINS, KEYS
from experiments.E4_67C11_value.bridge_train import D0, B4, D2
from experiments.E4_67C11_value.panels import check, A0, SOURCE
from experiments.E4_67C11_value.value_predict import train_only, MARGIN, TRAIN
from experiments.E4_67C12_diagnosis.contrast import D3
from .content import BLOCKS, SEEDS

RIDGE = .001
MODES = ('across', 'dual')


def transform(x, y):
    """Unit RMS vector norm per input block, without amplifying rare columns."""
    raw = x[:len(y)][y >= 0]
    mu = raw.mean(0)
    varying = np.ptp(raw, axis=0) > 0
    scale = np.sqrt(np.mean(np.sum((raw[:, varying]-mu[varying])**2, axis=1)))
    require(scale > 1.e-8 and np.isfinite(scale), 'degenerate block')
    z = ((x-mu)*varying)/scale
    return z, np.stack([mu, varying/scale]), dict(
        d=len(mu), rms=float(scale), constants=int((~varying).sum()),
        constant_drift=int(np.any(x[len(y):, :, ~varying] != raw[0, ~varying], (0, 1)).sum()),
        peak_train=float(np.linalg.norm(z[:len(y)][y >= 0], axis=-1).max()),
        peak_dev=float(np.linalg.norm(z[len(y):], axis=-1).max()))


def pairs(y, a):
    d = np.linalg.norm(a, axis=-1)
    eq = np.isclose(d[:, None], d[:, :, None], rtol=1e-9, atol=1e-9)
    require((np.sort(eq.sum(2), axis=1) == [1]+[6]*6+[9]*27).all(), 'length bins')
    eligible = eq & (y[:, :, None] == 1) & (y[:, None, :] == 0)
    g, i, j = np.nonzero(eligible)
    row = np.full(y.shape, -1, int)
    row[y >= 0] = np.arange((y >= 0).sum())
    return row[g, i], row[g, j], 1./eligible.sum(-1)[g, i]


def objective(x, label, terms, size, comparisons, w):
    z = x @ w[1:] + w[0]
    extra, v = conditional._conditional(z, terms, size)
    loss = np.logaddexp(0., (1.-2.*label)*z).mean()+extra
    v += (expit(z)-label)/len(label)
    if comparisons is not None:
        i, j, weight = comparisons
        dz = z[j]-z[i]
        loss += weight @ np.logaddexp(0., dz)/size
        grad = weight*expit(dz)/size
        np.add.at(v, i, -grad)
        np.add.at(v, j, grad)
    return (loss+.5*RIDGE*(w[1:] @ w[1:]),
            np.r_[v.sum(), x.T @ v+RIDGE*w[1:]])


def fit(x, y, terms, comparisons, dual):
    valid = y >= 0
    target = y[valid].astype(float)
    design = x[valid]
    args = design, target, terms, y.size//3, comparisons if dual else None

    def fn(w):
        return objective(*args, w)

    opt = minimize(fn, np.zeros(design.shape[-1]+1), jac=True, method='L-BFGS-B', options=OPTIONS)
    require(opt.success and abs(opt.jac).max() < GRAD_LIMIT['absolute']
            and np.isfinite(opt.x).all(), f'optimizer {opt.message}, {abs(opt.jac).max()}')
    return opt.x, dict(loss=float(opt.fun), iterations=int(opt.nit),
                       residual=float(abs(opt.jac).max()))


def get_blocks(bank, pin, prep, rays, margin, bridge, model, dirs):
    b = check(bank, pin)
    require(b['pins'] == PINS and b['writer'] == B4 and tuple(b['records']) == KEYS, 'B1')
    files = [_npz(bank/(key+'.npz'), b['records'][key][0],
                  ['actions', 'static', 'velocity', *BLOCKS]) for key in KEYS]
    raw = {k: np.stack([f[k] for f in files]) for k in files[0]}
    a = raw.pop('actions')
    geo = risk_train.geometry(prep, dirs)
    r = risk_train.read_rays(rays, D0)
    require(check(rays, D0)['a0'] == A0 and np.array_equal(a, r['actions'])
            and np.array_equal(a, geo['actions']), 'D0 alignment')
    gm = check(model, D2)
    g = _npz(model/'G.npz', gm['methods']['G']['scores'],
             ('absolute', 'absolute_weight', 'relative', 'relative_weight'))
    G = risk_train.design('G', geo, r)[0]
    w = g['absolute_weight']
    require(accumulate(G[TRAIN:], w[1:], w[0]).tobytes() == g['absolute'].tobytes(),
            'G reproduction')
    raw['action'] = G[..., :7]
    raw['past'] = G[..., 7:211]
    raw['rays'] = G[..., 211:]
    y = train_only(margin, a)
    m = _npz(margin/'audit.npz', check(margin, MARGIN)['audit'],
             ('fold', 'groups', 'logit', 'now', 'y', 'readers'))
    dispatch = check(bridge, D3)
    dev = _npz(bridge/'roster.npz', dispatch['roster'], ('groups', 'donors', 'scenes', 'actions'))
    require(dispatch['source'] == SOURCE and np.array_equal(dev['actions'], a[TRAIN:]), 'roster')
    groups = np.vstack([m['groups'], TRAIN+dev['groups']])
    require(groups.shape == (107, 3) and np.array_equal(np.sort(groups.ravel()), np.arange(321))
            and (m['groups'] < TRAIN).all() and (dev['groups'] >= 0).all(), 'splits')
    for x in (a, raw['static'], raw['position']):
        require((x[groups] == x[groups[:, :1]]).all(), 'triad address and terminal geometry')
    for seed in SEEDS:
        h = raw[f'H_{seed}'].reshape(321, 34, 2, 9, 2, 16)
        raw[f'pool_{seed}'] = h.mean((2, 4)).reshape(321, 34, -1)
    return raw, a, y, m['groups'], dev['donors'], g['absolute']


def variants():
    base = ['action', 'past', 'rays']
    common = [*base, 'static', 'position', 'velocity']
    yield 'terminal', ['action', 'static']
    yield 'refit', base
    yield 'pre', common[:-1]
    yield 'motion', common
    for name in BLOCKS:
        if name != 'position':
            yield name, [*common, name]
    for seed in SEEDS:
        yield f'pool_{seed}', [*common, f'pool_{seed}']


def main(out, bank, pin, prep, rays, margin, bridge, model, *dirs):
    raw, a, y, groups, donors, ref = get_blocks(bank, pin, prep, rays, margin, bridge, model, dirs)
    terms, _ = conditional._strata(y, groups)
    within = pairs(y, a[:TRAIN])
    data, weights, scaling, stats = {}, {}, {}, {}
    for k, x in raw.items():
        data[k], weights['scale_'+k], scaling[k] = transform(x, y)
    del raw
    scores, pieces = dict(G=ref), {}
    for name, cols in variants():
        x = np.concatenate([data[k] for k in cols], axis=-1)
        for mode in MODES:
            key = f'{mode}_{name}'
            w, audit = fit(x[:TRAIN], y, terms, within, mode == 'dual')
            stats[key] = dict(inputs=cols, **audit)
            weights[key] = w
            test = x[TRAIN:]
            score = accumulate(test, w[1:], w[0])
            require(score.tobytes() == accumulate(test[:, ::-1], w[1:], w[0])[:, ::-1].tobytes(),
                    'reversal')
            scores[key] = score
            if name == cols[-1] or name == 'motion':
                suffix = data[cols[-1]][TRAIN:]
                d = suffix.shape[-1]
                fixed = accumulate(test[..., :-d], w[1:-d], w[0])
                part = accumulate(suffix, w[-d:], 0.)
                require(np.allclose(score, fixed+part, atol=1e-10, rtol=0), 'separation')
                pieces[key] = part
                for i, donor in enumerate(donors, 1):
                    scores[f'{key}_donor{i}'] = fixed+part[donor]
                if d == 576:
                    clocks = (suffix*w[-d:]).reshape(90, 34, 2, 9, 2, 16).sum((3, 5))
                    require(np.allclose(clocks.sum((2, 3)), part, rtol=0, atol=1e-10), 'clocks')
                    pieces[key+'_time'] = clocks
        print(name, flush=True)
    hashes = {}
    for name, blob in [('weights', weights), ('logits', scores), ('components', pieces)]:
        p = out/(name+'.npz')
        with p.open('xb') as f:
            np.savez(f, **blob)
        hashes[name] = digest(p)
    audit = dump(out/'fits.json', dict(stats=stats, scaling=scaling, terms=sum(len(t[0]) for t in terms),
                                       within=len(within[0]), weight=float(within[2].sum())))
    dump(out/'done.json', dict(bank=pin, margin=MARGIN, rays=D0, model=D2, roster=D3, audit=audit,
                               upstream=[digest(d/'done.json') for d in [prep, *dirs]], **hashes))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
