"""E4.68-B. Can old HY slots warn about hazards without any old depth hit?

Run with the HY environment on CPU: python -B -m experiments.E4_68B_value.missing OUT ROOT

V11 development probes only. The C24 export supplies observations, not trained
weights. Every score is a candidate warning. No review, veto or execution occurs.
"""
import os
from pathlib import Path
import resource
import sys

import numpy as np

from experiments.E4_67C22_segment import layer
from experiments.E4_67C22_segment.layer import require
from experiments.E4_67C24_reader import native


CACHE = 'E4_67C24_reader/run_20261228_162459_367264'
PIN = 'c9c0ee8753303cd3c38c120f16486372c70a8ca5c30280df14e5800dd45b7d62'
ARMS = ('M', 'G', 'GR', 'G15', 'G33', 'GH', 'GRH')
SHIFTS = ('GH_roll', 'GRH_roll')
REFERENCE = 'risk__GRH'


def pooling(mask, segment, mass):
    """Mean and four within-candidate contrasts. An absent segment has no contrast."""
    n = mask.sum(1, keepdims=True)
    require((n > 0).all() and (segment >= 0).all() and (mass[mask] > 0).all()
            and np.allclose(segment.sum(-1)[mask], 1), 'nominal segment coverage')
    uniform = mask/n
    parts = segment.transpose(0, 2, 1)*np.where(mask, mass, 0.)[:, None, :]
    total = parts.sum(2, keepdims=True)
    centered = np.divide(parts, total, out=np.zeros_like(parts), where=total > 0)
    centered -= uniform[:, None, :]*(total > 0)
    return np.concatenate((uniform[:, None, :], centered), axis=1), total[..., 0]


def shifted(index, mask):
    """Rotate H among the same action's valid addresses. Do not move G or RGB."""
    result = index.copy()
    for row, valid in zip(result, mask, strict=True):
        row[valid] = np.roll(row[valid], int(valid.sum())//2)
    return result


def features(root, x, split):
    """Pre-score features. Read only public C2 observations, even on training rows."""
    base = root/'outputs'
    fi, gi, keys = native._panel(base, split)
    require(np.array_equal(x['keys'], keys), 'C2 alignment')
    rows = []
    for i, key in enumerate(keys):
        rgb, moves = native._fields(base/native.GEOMETRY/(key+'.npz'), gi[key]['sha'],
                                    ('R', 'moves'))
        require(rgb.shape == (fi[key]['slots']*native.TILES, 3) and np.isfinite(rgb).all()
                and np.array_equal(moves, x['moves'][i]), 'C2 observations')
        use = x['mask'][i].any(1)
        mask, ids, idx, geo, seg = (x[k][i, use] for k in
                                    ('mask', 'ids', 'index', 'geo', 'segment'))
        m = moves[use]
        length = np.linalg.norm(m, axis=1, keepdims=True)
        require((length > 0).all() and (ids[mask] < len(rgb)).all(), 'movement or tile')
        pool, counts = pooling(mask, seg, geo[:, :, 16:].sum(2))
        colors = rgb[np.maximum(0, ids)]/255.
        row = dict(M=np.hstack((m, length, m/length)),
                   G=np.hstack(((pool @ geo).reshape(len(m), -1), np.log1p(counts),
                                np.log1p(x['width'][i, use, None]))),
                   R=pool @ np.concatenate((colors, colors**2), axis=2))
        for suffix in ('', '_roll') if split == 'dev' else ('',):
            address = shifted(idx, mask) if suffix else idx
            for j, name in enumerate(('B15', 'B33')):
                row[name+suffix] = pool @ x['h'][i, address, j]
        rows.append(row)
    return {k: np.vstack([r[k].reshape(len(r[k]), -1) for r in rows]) for k in rows[0]}


def weights(group, use):
    """Group, then history, then included movement. No example class reweighting."""
    g, inverse, size = np.unique(group, return_inverse=True, return_counts=True)
    require(len(group) == len(use) and use.any(1).all(), 'empty history')
    return (use/(len(g)*size[inverse]*use.sum(1))[:, None])[use]


def rbf(train, dev, w):
    """Return train/train and dev/train rows, using training statistics only."""
    mean = w @ train
    x = train-mean
    z = dev-mean
    xx = np.einsum('ij,ij->i', x, x)
    zz = np.einsum('ij,ij->i', z, z)
    scale2 = w @ xx
    require(scale2 > 0 and np.isfinite(scale2) and np.isfinite(zz).all(), 'kernel stream')
    d = np.r_[xx, zz][:, None]+xx-2*np.vstack((x @ x.T, z @ x.T))
    return np.exp(-np.maximum(d, 0.)/(2*scale2))


def kernels(train, dev, w):
    def mix(a, b):
        return (a+b+a*b)/3.

    k = {s: rbf(train[s.removesuffix('_roll')], x, w) for s, x in dev.items()}
    g = mix(k['M'], k['G'])
    gr = mix(g, k['R'])
    result = dict(M=k['M'], G=g, GR=gr, G15=mix(g, k['B15']), G33=mix(g, k['B33']))
    for suffix in ('', '_roll'):
        dual = (k['B15'+suffix]+k['B33'+suffix])/2
        result['GH'+suffix] = mix(g, dual)
        result['GRH'+suffix] = mix(gr, dual)
    return {name: 1+kernel for name, kernel in result.items()}  # Penalized intercept.


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def fit(k, y, w):
    """Weighted kernel logistic regression with a fixed 1/n RKHS penalty."""
    require(k.shape == (len(y), len(y)) and np.isin(y, [0, 1]).all()
            and (w > 0).all() and np.isclose(w.sum(), 1), 'probe inputs')
    ridge = 1./len(y)
    alpha = np.zeros(len(y))
    trace = []

    def loss(a):
        logits = k @ a
        return float(w @ (np.logaddexp(0., logits)-y*logits)+ridge*.5*(a @ logits))

    for _ in range(40):
        p = sigmoid(k @ alpha)
        residual = ridge*alpha+w*(p-y)
        value = loss(alpha)
        error = float(np.abs(residual).max())
        trace.append(dict(objective=value, brier=float(w @ (p-y)**2), residual=error))
        if error <= 1.e-10:
            return alpha, trace
        # The representer equation also holds when two commands have identical inputs.
        system = ridge*np.eye(len(y))+(w*p*(1-p))[:, None]*k
        step = np.linalg.solve(system, residual)
        slope = residual @ (k @ step)
        for j in range(24):
            rate = 2.**-j
            test = alpha-rate*step
            if loss(test) <= value-1.e-4*rate*slope+1.e-14:
                alpha = test
                break
        else:
            raise ArithmeticError('Newton line search')
    raise ArithmeticError('Newton convergence')


def train_probes(kernels_by_arm, targets, w):
    params, traces = {}, {}
    for name in ARMS:
        for objective, labels in targets.items():
            key = objective+'__'+name
            params[key], traces[key] = fit(kernels_by_arm[name][:len(w)], labels, w)
            print('fit', key, traces[key][-1], flush=True)
    return params, traces


def predict(kernels_by_arm, params, use):
    scores = {}
    for name in ARMS+SHIFTS:
        for objective in ('risk', 'support'):
            coef = params[objective+'__'+name.removesuffix('_roll')]
            p = np.full(use.shape, np.nan)
            p[use] = sigmoid(kernels_by_arm[name][len(coef):] @ coef)
            require(np.isfinite(p[use]).all(), 'probe predictions')
            scores[objective+'__'+name] = p
    return scores


def changes(candidate, baseline, mask, group):
    """Raw additions/losses and sensitivity to dropping one eligible group."""
    add = mask & candidate & ~baseline
    loss = mask & ~candidate & baseline
    rows = []
    for g in np.unique(group[mask.any(1)]):
        take = group == g
        rows.append([int(mask[take].sum()), int(add[take].sum()), int(loss[take].sum())])
    rates = np.array([(a-b)/n for n, a, b in rows])
    return dict(gain=int(add.sum()), loss=int(loss.sum()), group_n_gain_loss=rows,
                macro=float(rates.mean()) if rows else None,
                min_leave_one=float((rates.sum()-rates.max())/(len(rows)-1))
                if len(rows) > 1 else None)


def score(x, y):
    labels, proof, group = y['labels'], y['witness'], x['group']
    block = labels == 'BLOCK'
    missing = block & ~proof
    bins = dict(missing=missing, witnessed=proof, free=(labels == 'FREE') & native.USE,
                contact=labels == 'CONTACT')
    n = {k: int(m.sum()) for k, m in bins.items()}
    h, a, b = layer.mirrors(labels)
    require(n == dict(missing=34, witnessed=105, free=617, contact=3) and len(h) == 55
            and not (proof & ~block).any() and np.array_equal(proof, y['proof'].any(2)),
            'C24 development denominators')
    scores = {k: x[k] for k in x if k.startswith(('risk__', 'support__'))}
    scores['risk__C4'] = y['c4_risk']
    single, paired = {}, {}
    for name, p in scores.items():
        q, ties = layer.schedule(p[..., None])
        top, alarm = q[..., 0], p >= .5
        y['top4__'+name] = top
        require((top.sum(1) == 4).all() and not top[:, 1].any(), 'four warnings per history')
        err = (p[:, native.USE]-block[:, native.USE])**2
        correct = p[h, a] > p[h, b]
        single[name] = dict(
            top4={k: int(top[m].sum()) for k, m in bins.items()},
            alert={k: int(alarm[m].sum()) for k, m in bins.items()},
            risk_brier=float(err.mean()),
            macro_risk_brier=float(np.mean([err[group == g].mean() for g in np.unique(group)])),
            support_brier=float(np.mean((p[:, native.USE]-proof[:, native.USE])**2)),
            missing_brier=float(np.mean((1-p[missing])**2)),
            mirror=int(correct.sum()), missing_mirror=int((correct & missing[h, a]).sum()),
            mirror_ties=int((p[h, a] == p[h, b]).sum()), top4_ties=int(ties.sum()))
    require(single['risk__C4']['mirror'] == 28 and single['risk__C4']['alert']['free'] == 49,
            'frozen C4 reference')
    for name, p in scores.items():
        if name != REFERENCE:
            paired[name] = {k: changes(y['top4__'+REFERENCE], y['top4__'+name], m, group)
                            for k, m in bins.items()}
            paired[name]['alert_missing'] = changes(scores[REFERENCE] >= .5, p >= .5,
                                                      missing, group)
    return dict(scope='V11 old development probes only, no transfer or physical decisions',
                panel=dict(**n, histories=23, groups=11, stop=23, warnings=92, mirrors=len(h),
                           missing_mirrors=int(missing[h, a].sum()),
                           missing_groups=int(len(np.unique(group[missing.any(1)]))),
                           missing_ceiling=layer.ceiling(missing)),
                single=single, reference=REFERENCE, reference_vs=paired)


def run(out, root):
    from experiments.E4_67C11_value.intake import dump
    from experiments.E4_67C24_reader import multi

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    train, dev = multi.inputs(root, root/'outputs'/CACHE, PIN)
    use, active = (d['mask'].any(2) for d in (train, dev))
    require((use.sum(1) == 22).all() and np.array_equal(active, np.tile(native.USE, (23, 1))),
            'C7-F exclusion or development scope')
    ref = native.targets(root, train, 'train')
    targets = dict(risk=ref['labels'][use] == 'BLOCK', support=ref['witness'][use])
    require(np.array_equal(train['y'][use], targets['risk'])
            and np.array_equal(train['proof'][use], ref['proof'][use]), 'training binding')
    w = weights(train['group'], use)
    tr = features(root, train, 'train')
    del train
    dv = features(root, dev, 'dev')
    x = {k: dev[k] for k in (*multi.FIELDS, 'moves', 'mask')}
    del dev
    k = kernels(tr, dv, w)
    params, traces = train_probes(k, targets, w)
    path = out/'weights.npz'
    weights_pin = multi.save(path, params)
    x.update(predict(k, multi.read(path, weights_pin), active))
    path = out/'predictions.npz'
    receipt = dict(code=native.sha(Path(__file__)), cache=CACHE, pin=PIN, inputs=multi.INPUTS,
                   seed=None, optimizer='deterministic Newton', ridge=1./len(w),
                   supervision=dict(risk='C2 independent BLOCK label',
                                    support='C2 positive count on any measured old tile'),
                   training_rows=len(w), train_positives={k: int(v.sum()) for k, v in targets.items()},
                   weights=weights_pin, training=dump(out/'training.json', traces),
                   predictions=multi.save(path, x))
    seal = dump(out/'seal.json', receipt)
    print('sealed', seal, flush=True)
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    summary = score(x, y)
    done = dict(receipt, seal=seal, control=native.C4, private=multi.save(out/'private.npz', y),
                summary=dump(out/'summary.json', summary),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('done.json', dump(out/'done.json', done), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
