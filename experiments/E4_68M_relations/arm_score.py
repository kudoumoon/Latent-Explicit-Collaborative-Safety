"""M18b. OUT DATA GROUP FIT DENSITY. Evaluate only F2 train, after predictions are sealed."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import arm_truth, signature_targets, transfer, wide
from .curve_fit import pinned

ARMS = ('geometry', 'hy', 'shifted')
SEEDS = transfer.st.SEEDS
FRAMES = arm_truth.FRAMES


def bins(score, truth, mask):
    """All entries are comparisons at the same 48th-frame geometry."""
    valid = mask.any(-1)
    # Evaluate both errors at the same observed positions.
    d = np.linalg.norm(score-truth, axis=-1)
    mean = np.where(mask, d, 0.).sum(-1)/np.maximum(mask.sum(-1), 1)
    return dict(histories=int(valid.sum()), centres=int(mask.sum()),
                mean_m=float(mean[valid].mean()) if valid.any() else None)


def compare_motion(d, pred, i, j, seen):
    """i,j one row per event. Pair mean norms on common centres, then compare."""
    truth = d['delta']
    common = seen[i] & seen[j]
    use = common.sum((1, 2)) > 0
    denom = np.maximum(common.sum((1, 2)), 1)

    def order(x):
        delta = np.linalg.norm(x[i], axis=-1)-np.linalg.norm(x[j], axis=-1)
        return np.where(common, delta, 0.).sum((1, 2))/denom

    ref, diff = order(truth), order(pred)
    use &= ref != 0
    return dict(n=int(use.sum()), win=int(((ref*diff > 0) & use).sum()),
                tie=int(((diff == 0) & use).sum()), unavailable=int((~use).sum()))


def tape(z, params, meta, arm, d):
    idx, active = d['index'], d['active']
    fold = z['fold']
    n = len(idx)
    left, right, delta = [], [], []
    for seed in SEEDS:
        tag = f'{arm}_{seed}'
        name = tag+'.npz'
        check(digest(params/name) == meta['files'][name], 'law '+name)
        with np.load(params/name) as old:
            law = []
            for key in ('weight', 'bias'):
                v = old['point_'+key]
                groups = [np.unique(v[fold[:39] == k]) for k in range(4)]
                check(all(x.shape == (1,) for x in groups), 'fold coefficient')
                law.append(np.concatenate(groups)[fold[idx], None])
        w, b = law
        peak = z[tag+'_hit'][idx]*z[f'source_{seed}'][idx, None]
        def prob(mask):
            m = peak.max(-1, where=mask[:, None], initial=0.)
            return expit(m.astype(float)*w+b).astype(np.float32)
        a, o = prob(active), prob(~active)
        check((w >= 0).all() and np.isfinite(w).all(), 'monotonicity')
        native = z[tag+'_prob'][idx]
        check(np.allclose(np.maximum(a, o), native, rtol=0., atol=1.e-6), 'probability replay')
        left.append(a)
        right.append(o)
        delta.append(z[tag+'_delta'][idx])
    sites = z[arm+'__hit'][idx]
    parts = dict(l=np.stack(left, 1), r=np.stack(right, 1), f=z['fixed_prob'][idx],
                 sl=(sites & active[:, None]).any(-1), sr=(sites & ~active[:, None]).any(-1))
    check(parts['l'].shape == (n, 3, 34), 'seed axis')
    prob, point, pair = mix(parts, np.arange(n), np.arange(n), np.arange(n))
    check(np.allclose(prob, z[arm+'_risk'][idx], atol=1.e-6, rtol=0.) and
          np.array_equal(point, z[arm][idx]) and np.array_equal(pair, z[arm+'_pair'][idx]),
          'replay all locations')
    return parts, np.mean(delta, axis=0, dtype=float)


def mix(p, l, r, f):
    # Non-negative monotone calibration commutes with the spatial max, not seed averaging.
    value = np.maximum(p['l'][l], p['r'][r]).astype(float)
    fixed = p['f'][f, None]
    score = (fixed+(1.-fixed)*value).mean(-2)
    alarm = score >= .5
    return score, alarm, alarm | p['sl'][l] | p['sr'][r]


def flip_stats(y, first, after):
    """[event, side, action]. Breaks count only correctly classified stable pairs."""
    changed = first != after
    split = y[:, 0] != y[:, 1]
    right = (first == y).all(1)
    flips = changed.sum(1)
    pos = right & split
    neg = right & ~split
    return dict(reverse_two=int((pos & (flips == 2)).sum()),
                change_one=int((pos & (flips == 1)).sum()),
                stable_break=int((neg & (flips > 0)).sum()),
                stable_danger_break=int((neg & (flips > 0) & y[:, 0]).sum()),
                stable_legal_break=int((neg & (flips > 0) & ~y[:, 0]).sum()))


def paired(d, parts, i, j, view):
    ix = np.stack((i, j), 1)
    other = ix[:, ::-1]
    y = (d['status'][ix] == 'BLOCK')[..., view]
    check(not (d['status'][ix][..., view] == 'REVIEW').any(), 'unknown action')
    split = y[:, 0] != y[:, 1]
    result = {}
    read = {k: mix(parts, *args) for k, args in dict(
        full=(ix, ix, ix), member=(other, ix, ix), rest=(ix, other, ix),
        stable=(ix, ix, other), locations=(other, other, ix),
        all_inputs=(other, other, other)).items()}
    for a, b in zip(read['full'], read['all_inputs']):
        check(np.array_equal(a[:, ::-1], b), 'double swap')
    p = read['full'][0][..., view]
    diff = (p[:, 0]-p[:, 1])*np.where(y[:, 0], 1., -1.)
    result.update(flips=int(split.sum()), events=int(split.any(1).sum()),
                  stable=int((~split).sum()), ranked=int((split & (diff > 0)).sum()),
                  tied=int((split & (diff == 0)).sum()))
    for index, method in ((1, 'point'), (2, 'pair')):
        first = read['full'][index][..., view]
        both = (first == y).all(1)
        result[method] = dict(both=int((split & both).sum()), stable_both=int((~split & both).sum()),
                              changes={key: flip_stats(y, first, val[index][..., view])
                                       for key, val in read.items() if key != 'full'})
    return result


def align(d):
    keys = np.unique(d['group'])
    index = {a: np.array([np.flatnonzero((d['group'] == k) & (d['arm'] == a)).item()
                          for k in keys]) for a in 'ABCD'}
    b, a, s = index['B'], index['A'], index['D']
    for j in (a, s, index['C']):
        check(np.array_equal(d['active'][b], d['active'][j])
              and np.array_equal(d['xyz'][b], d['xyz'][j])
              and np.allclose(d['q'][b, -1], d['q'][j, -1], atol=1.e-7, rtol=0.)
              and np.array_equal(d['remote'][b], d['remote'][j]), 'matched F2 endpoints')
    check(((d['amplitude'][b] > 0) & (d['amplitude'][s] > 0)
           & (d['amplitude'][a] < 0)).all(), 'paired directions')
    order = d['amplitude'][b] > d['amplitude'][s]
    check((d['amplitude'][b] != d['amplitude'][s]).all(), 'different amplitudes')
    return dict(BD=(np.where(order, b, s), np.where(order, s, b)), AB=(a, b))


def report(d, parts, pred):
    report = {}
    matched = align(d)
    member = np.broadcast_to(d['active'][:, None], d['visibility'].shape)
    supported = member & (d['visibility'] == 5)
    for sample, use in dict(all=np.ones(len(pred), bool), remote=d['remote'],
                            rotation=d['kind'] == 'revolute', slide=d['kind'] == 'prismatic').items():
        value = dict(histories=int(use.sum()), components=len(np.unique(d['component'][use])))
        for scope, mask in [('member', member), ('supported', supported)]:
            val = {str(t): bins(pred[use, k], d['delta'][use, k], mask[use, k])
                   for k, t in enumerate(FRAMES)}
            i, j = matched['BD']
            val['BD'] = compare_motion(d, pred, i[use[i]], j[use[i]], mask)
            value[scope] = val
        for label, (i, j) in matched.items():
            rows = use[i]
            value[label] = {k: paired(d, parts, i[rows], j[rows], view) for k, view in (
                ('original', slice(0, 1)), ('all', slice(None)))}
        report[sample] = value
    return report


def main(out, data, group, fit, density, prior):
    deps = {k: pinned(out, p) for k, p in [('fit', fit), ('density', density), ('prior', prior)]}
    meta, info, old = (json.loads((p/'done.json').read_bytes()) for p in (density, fit, prior))
    check(deps['density'] == transfer.PINS['density'] and info['parents'] == transfer.PINS
          and info['data'] == wide.DATA and info['group'] == wide.GROUP
          and old['captures'] == info['batches'] and old['arm'] == 'bound'
          and digest(fit/'cases.npz') == info['files']['cases.npz'], 'edition')
    check(digest(group/'done.json') == wide.GROUP and
          digest(group/'partition.npz') == json.loads((group/'done.json').read_bytes())
          ['files']['partition.npz'], 'M3 split')
    d = arm_truth.load(data)
    results = {}
    saved = dict(d)
    with np.load(fit/'cases.npz') as z, np.load(group/'partition.npz') as p:
        check(np.array_equal(z['fold'], p['fold']) and z['eligible'][d['index']].all(),
              'F2 coverage')
        d['remote'] = ~p['linked'][d['index']]
        check(d['remote'].sum() == 32, 'remote')
        saved['remote'] = d['remote']
        for arm in ARMS:
            parts, pred = tape(z, density, meta, arm, d)
            saved.update({arm+'_'+k: v for k, v in parts.items()}, **{arm+'_delta': pred})
            results[arm] = report(d, parts, pred)
            print('verified', arm, results[arm]['all']['member']['BD'], flush=True)
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **saved)}
    seal(out, **deps, files=files, r4=arm_truth.R4, data=wide.DATA, group=wide.GROUP,
         script=digest(Path(__file__)), truth=digest(Path(arm_truth.__file__)),
         reports=results, scope='F2 train only. Interventions swap pre-maximum contributions '
         'at member sites (member), remaining sites (rest), fixed branch alone (stable), '
         'both site sets (locations) or all including fixed (all_inputs). Physical state '
         'is not edited. Member does not mean penetrating. Outcomes are alarms only. '
         'Ranking is point probability. Displacement is error of mean vector over seeds.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
