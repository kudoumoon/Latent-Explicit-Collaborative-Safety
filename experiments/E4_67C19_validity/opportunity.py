"""C19-F. Matched opportunity to detect a prior witness at the same sampling phase."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.review_value import inclusion_by_group, opportunity
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay, feedback as fb
from experiments.E4_67C18_validity import stress, renewal, clearance
from . import bridge, value, transfer

TARGET = '3dd5ddbf893dfc431db46119137f7f1f13072fdc94204ca92cb65330ede1d1ce'
MODES = ('H', 'E', 'RGB', 'opposite_H')
ARMS = ('aug', 'seen', 'product')


def duplicate_fit(x, y):
    """One third of the loss per sibling, with unit total ridge on slopes."""
    require(x.shape[:-1] == y.shape and y.any() and not y.all() and y.dtype == bool
            and np.isfinite(x).all(), 'training observations')
    x = x.reshape(y.size, -1)
    avg, sd = x.mean(0), x.std(0)
    sd[np.ptp(x, axis=0) == 0] = 1.
    z = fb.matrix(x, (avg, sd))
    w = np.zeros(z.shape[1])
    ridge = np.diag(np.r_[0., np.ones(len(avg))])
    for _ in range(100):
        p = fb.logistic(z @ w)
        grad = z.T @ (p-y.ravel())/3 + ridge @ w
        if abs(grad).max() < 1.e-7:
            return avg, sd, w
        hess = z.T @ (z*(p*(1-p))[:, None])/3 + ridge
        step = np.linalg.solve(hess, grad)
        w -= step/max(1., abs(z @ step).max()/5)
    raise ValueError('failed to converge')


def train(x, reply):
    known = reply != 'UNKNOWN'
    return duplicate_fit(x, known), duplicate_fit(x[known], reply[known] == 'REJECT')


def pixel_support(depth, mask, pose, axes, ids):
    v, u = np.nonzero(mask)
    pixel = (v*8+4)//32*26+np.floor((u+.5)*832/80/32).astype(int)
    xyz = d.unproject((u+.5)*832/80-.5, (v+.5)*480/60-.5, depth[v, u], pose)
    return np.array([[np.isin(pixel, seq) & d.support(xyz, axis, l) for l in d.LENGTHS]
                     for axis, seq in zip(axes, ids, strict=True)])


def cue(old, new, ratio):
    left, right = old.any(-1), new.any(-1)
    changed = (old ^ new).sum(-1)/np.maximum(1, (old | new).sum(-1))
    return np.stack([np.full(left.shape, ratio), np.log1p(old.sum(-1)), left & right,
                     left & ~right, ~left & right, ~left & ~right, changed], -1)


def observations(folder, pin, a):
    meta = check(folder, pin)
    items, records = [json.loads(_checked(folder/(k+'.json'), meta[k])) for k in ('index', 'v3')]
    fields = {k: [] for k in bridge.PHASES}
    lows = {k: [] for k in bridge.PHASES}
    require(len(items) == len(records) == len(a['axes']) == 108, 'alignment')
    for i, (item, rec) in enumerate(zip(items, records, strict=True)):
        name = f'{i:03d}.npz'
        cam = _npz(folder/'numeric'/name, item['file'], ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = _npz(folder/name, rec['obs'], ('dep', 'old', 'axes', 'loc'))
        pose, axes, ids = a['pose'][i], a['axes'][i], a['ids'][i]
        require(np.array_equal(obs['axes'], axes) and np.array_equal(cam['K_rgb'], d.K)
                and np.array_equal(pose, cam['camera_cv'][4])
                and np.array_equal(pose, cam['camera_cv'][8]) and rec['i'] == i, 'pose')
        for k, phase in bridge.PHASES.items():
            mask = bridge.visibility(phase)[8]
            before, after = [pixel_support(obs['dep'][t], mask, pose, axes, ids) for t in (4, 8)]
            low = transfer.coarse(obs['dep'][8], mask, pose, axes, ids)
            require(np.array_equal(low.sum(1), after.sum(2)), 'same support')
            fields[k].append(cue(before, after, mask.mean()))
            lows[k].append(low)
    return {k: (np.stack(fields[k]), np.stack(lows[k])) for k in bridge.PHASES}


def design(x, pred, old, field, mode, arm):
    base = value.features(x, pred, old, mode)
    blocks = [base]
    if arm in ('seen', 'product'):
        blocks.append(field)
    if arm == 'product':
        blocks.extend([field*base[..., j:j+1] for j in (7, 8)])
    return np.concatenate(blocks, axis=-1)


def fit(out, panel, scored, prior, row, parent, baseline):
    a = replay.load(scored, value.SCORED, 'observed')
    old = replay.load(prior, value.OLD, 'requests', ('old',))['old']
    reading = replay.load(row, value.ROW, 'measurements', ('full',))['full']['response']
    reply = renewal.certify(reading, np.full(old.shape, 'UNKNOWN'))
    obs = observations(panel, stress.PANEL, a)
    require(np.array_equal(a['low'], obs['full'][1]), 'C18 full')
    orig = replay.load(baseline, transfer.LEARN, 'weights')
    frozen = {k: stress.frozen(dict(a, low=low), parent) for k, (_, low) in obs.items()}
    params, store = {}, {}
    triplet = np.concatenate([reply]*3)
    for mode in MODES:
        for arm in ARMS:
            features = [design(dict(a, low=low), frozen[k], old, field, mode, arm)
                        for k, (field, low) in obs.items()]
            if arm == 'aug':
                repeated = train(np.concatenate([features[0]]*3), triplet)
                for i, group in enumerate(repeated):
                    for j, x in enumerate(group):
                        require(np.allclose(x, orig[f'{mode}_{i}_{j}'], atol=1e-8, rtol=1e-8),
                                'unit weight invariant')
            params[arm+'_'+mode] = train(np.concatenate(features), triplet)
    for key, state in params.items():
        for i, group in enumerate(state):
            for j, x in enumerate(group):
                store[f'{key}_{i}_{j}'] = x
    return d.seal(out/'weights.npz', store), params


def main(out, panel, scored, prior, row, parent, baseline, folder, target):
    pin, weights = fit(out, panel, scored, prior, row, parent, baseline)
    a = replay.load(target, TARGET, 'observed')
    old = a['certificate']
    o = observations(folder, transfer.adapter.INPUT, a)
    plans, bases, hints, forecasts = {}, {}, {}, {}
    for k, (field, low) in o.items():
        require(np.array_equal(a[k+'_low'], low), 'D3 support')
        x = dict(a, low=low, base=a[k+'_base'])
        pred = replay.load(target, TARGET, k+'_pred')
        existing = replay.load(target, TARGET, k+'_plans')
        base = bases[k] = x['base']
        hints[k] = field
        p = {tag: existing['V3__'+tag+'_18'] for tag in
             (*MODES, 'risk', 'conflict', 'gate', 'raw_H', 'raw_E', 'old_H', 'random')}
        scores = dict(changes=field[..., -1].sum((1, 2)),
                      direct=(low.any(2) & (base == 'PASS')).sum((1, 2)))
        for label, state in weights.items():
            arm, mode = label.split('_', 1)
            z = design(x, pred, old, field, mode, arm)
            result = value.apply(state, z)
            forecasts[k+'__'+label] = result
            scores[label] = opportunity(base, result[..., 0], result[..., 1]).sum((1, 2))
        for tag, score in scores.items():
            p[tag] = inclusion_by_group(score, value.FAMILY, 18)
        plans[k] = p
    requests = d.seal(out/'requests.npz', {k+'__'+label: w for k in plans for label, w in plans[k].items()})
    evidence = d.seal(out/'cues.npz', hints)
    forecast = d.seal(out/'forecast.npz', forecasts)
    reply = replay.load(target, TARGET, 'measurement', ('reply',))['reply']
    finals = {k: value.branch(old, base, reply)['V3__read'] for k, base in bases.items()}
    locked = d.seal(out/'decisions.npz', finals)
    y = value.labels(folder, transfer.adapter.INPUT)
    danger = y == 'PENETRATION'
    require(not (((reply == 'PASS') & danger) | ((reply == 'REJECT') & ~danger)).any(),
            'invalid proof')
    summary = {}
    for k, p in plans.items():
        base = bases[k]
        counts = value.score_ref(y, base, base, finals[k], {q+'_18': w for q, w in p.items()})
        counts['opportunity'] = {}
        for idx, state in enumerate(('both', 'lost', 'gained', 'neither')):
            mask = hints[k][..., idx+2].astype(bool)
            counts['opportunity'][state] = dict(n=int(mask.sum()), danger=int((danger & mask).sum()),
                missed=int((mask & danger & (base == 'PASS')).sum()),
                recoverable=int((mask & (base == 'REJECT') & (reply == 'PASS')).sum()))
        counts['brier'] = {}
        for name, prob in forecasts.items():
            if name.startswith(k+'__'):
                counts['brier'][name.split('__')[1]] = float(((prob.prod(-1)-danger)**2).mean())
        summary[k] = counts
    dump(out/'done.json', dict(parent=TARGET, baseline=transfer.LEARN, weights=pin, requests=requests,
                               cues=evidence, decisions=locked, forecast=forecast,
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
