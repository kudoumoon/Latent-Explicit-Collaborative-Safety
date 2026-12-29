"""C14-I1. Seal equal-size historical address lists before any outcome checks."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value import motion_votes as mv
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.loc_metrics import _select
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import CAL, PINS, _checked, _npz
from experiments.E4_67C13_applicability import nominate as nom
from experiments.E4_67C13_applicability.interleave import mix

G1 = '9032aa87234ac861442dc2989d4a238bd343146af70dd42f2fbefde95a4a4b72'
ANCHORS = ('near', 'reveal', 'near_reveal')
OLD = {'prior', 'fixed', *ANCHORS} | {
    f'{mode}_{seed}' for mode in ('ray', 'rgb', 'Z', 'global_H', 'shift_H', 'H', 'replace')
    for seed in (1051, 2027)
}
FIELDS = ('in_view', 'patch_valid', 'positive', 'negative', 'near', 'score', 'valid')


def geometry(x):
    """Measure both signs on the same support and check G1's one-sided convention."""
    depth = x['depth_m']
    require(depth.shape == (49, mv.HEIGHT, mv.WIDTH), 'depth shape')
    _, t, r, c = mv._addresses(None)
    require(all(np.isfinite(a).all() and (a >= 0.).all() for a in (depth[t, r, c], depth[-1])),
            'invalid axial depth')
    xyz, valid, _ = nom.sample(x)
    k = x['K_rgb']
    z = xyz[:, 2]
    uv = np.rint(xyz[:, :2]*np.diag(k)[:2]/np.maximum(.05, z[:, None])+k[:2, 2]).astype(int)
    inside = ((uv >= 1) & (uv < [mv.WIDTH-1, mv.HEIGHT-1])).all(1)
    in_view = valid & (z > .05) & inside
    i = np.flatnonzero(in_view)
    u, v = uv[i].T
    patch = np.stack([depth[-1, v+b, u+a] for b in (-1, 0, 1) for a in (-1, 0, 1)])
    lo, hi = patch.min(0), patch.max(0)
    ok = lo > 0.
    patch_valid = np.zeros(mv.COUNT, bool)
    patch_valid[i] = ok
    positive = np.zeros(mv.COUNT)
    negative = np.zeros(mv.COUNT)
    positive[i[ok]] = np.maximum(lo[ok]-z[i[ok]], 0.)
    negative[i[ok]] = np.maximum(z[i[ok]]-hi[ok], 0.)
    base = nom.geometry(x)
    near = base['near']
    score = near*positive/(positive+.16)
    require(np.array_equal(positive, base['reveal']) and np.array_equal(score, base['near_reveal']),
            'G1 positive depth replay')
    return dict(in_view=in_view, patch_valid=patch_valid, positive=positive, negative=negative,
                near=near, score=score, valid=valid)


def spread(scores):
    """One maximum per 10 by 13 region on each old image. Ties keep the first address."""
    grid = scores.reshape(len(scores), 12, mv.CELLS)
    cells = np.arange(mv.CELLS).reshape(3, 10, 4, 13).transpose(0, 2, 1, 3).reshape(12, 130)
    chosen = np.stack([ids[grid[:, :, ids].argmax(-1)] for ids in cells], axis=-1)
    return (chosen+np.arange(12)[:, None]*mv.CELLS).reshape(len(scores), 144)


def validate(plans, n):
    for name, ids in plans.items():
        require(ids.shape == (n, 144) and ids.dtype.kind in 'iu'
                and (ids.reshape(n, 12, 12)//mv.CELLS == np.arange(12)[:, None]).all()
                and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), 'slot or duplicate '+name)


def extend(old, data):
    n = len(data['near'])
    require(set(old) == OLD, 'G1 methods')
    validate(old, n)
    d = data['positive']+data['negative']
    scores = dict(near=data['near'], reveal=data['positive'], near_reveal=data['score'],
                  both=data['near']*d/(d+.16))
    for name in ANCHORS:
        require(np.array_equal(_select(scores[name])[1], old[name]), 'G1 plan replay '+name)
    plans = dict(old, both=_select(scores['both'])[1], spread=spread(scores['near_reveal']),
                 both_spread=spread(scores['both']))
    for other in ('reveal', 'near_reveal'):
        for a, b in (('near', other), (other, 'near')):
            plans[a+'__'+b] = mix(old[a], old[b])[0]
    validate(plans, n)
    scores.update(spread=scores['near_reveal'], both_spread=scores['both'])
    counts = {}
    for name, ids in plans.items():
        invalid = ~np.take_along_axis(data['valid'], ids, 1)
        counts[name] = dict(invalid=int(invalid.sum()))
        if name in scores:
            zero = np.take_along_axis(scores[name], ids, 1) == 0.
            counts[name].update(zero=int(zero.sum()), valid_zero=int((zero & ~invalid).sum()))
    return plans, counts


def main(out, prep, old):
    meta = check(prep, PINS['prep1'])
    g = check(old, G1)
    require(g['prep'] == PINS['prep1'] and g['writer'] == nom.B4 and g['screen'] == nom.B3
            and g['methods'] == sorted(OLD), 'G1 sources')
    frozen = _npz(old/'selected.npz', g['selected'], g['methods'])
    validate(frozen, 90)
    pins = json.loads(_checked(prep/'geo/index.json', meta['geo']))
    rows = []
    for h in range(231, 321):
        key = f'{h:03d}'
        x = _npz(prep/'geo'/(key+'.npz'), pins[key], (*CAL, 'actions_m', 'depth_m'))
        rows.append(geometry(x))
    data = {k: np.stack([row[k] for row in rows]) for k in FIELDS}
    plans, counts = extend(frozen, data)
    for name, arrays in [('plans', plans), ('evidence', data)]:
        with (out/(name+'.npz')).open('xb') as f:
            np.savez(f, **arrays)
    dump(out/'done.json', dict(prep=PINS['prep1'], old=G1, methods=sorted(plans), counts=counts,
                               plans=digest(out/'plans.npz'), evidence=digest(out/'evidence.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
