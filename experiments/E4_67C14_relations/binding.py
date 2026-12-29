"""C14-G. Can risk supervision identify a binding of scores to physical sources?"""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C13_applicability import likelihood as ll
from . import link, outcomes, replay, transport

BUDGETS = (1, 4, 12)


def rotate(z, offset):
    require(z.shape[-1] == 144, 'slot count')
    # Preserve the contiguous last-axis reduction used by the D forecast.
    out = np.roll(z.reshape(*z.shape[:-1], 12, 12), offset, axis=-1)
    return np.ascontiguousarray(out.reshape(z.shape))


def hit(first, k):
    return (first > 0) & (first <= k)


def describe(first, mask, unit, scene, k):
    y = hit(first, k)
    changed = np.any(y != y[0], axis=0)
    series = []
    for t in y:
        stats = outcomes.metrics(t, mask, unit, scene)
        stats.update(lost=int((mask & y[0] & ~t).sum()), gained=int((mask & ~y[0] & t).sum()),
                     both=int((mask & y[0] & t).sum()))
        series.append(stats)
    return dict(any_change=outcomes.metrics(changed, mask, unit, scene), offsets=series)


def load_fields(path, pin, fields):
    with np.load(io.BytesIO(_checked(path, pin)), allow_pickle=False) as f:
        return {k: f[k] for k in fields}


def main(out, scoring, pin, forecast, blind, blind_pin, prediction, bank, margin):
    sm = check(scoring, pin)
    dm = check(forecast, sm['forecast'])
    require(check(blind, blind_pin)['forecast'] == sm['forecast'], 'same D')
    r = replay.read(blind, blind_pin)
    scoring_keys = ['ids', 'proof', 'roles', 'unit', 'scene', 'mask__BLOCK', 'mask__proposed',
                    'mask__matched', 'first__geo', 'first__H', 'logit__H', 'logit__geo']
    s = load_fields(scoring/'private.npz', sm['private'], scoring_keys)
    d = _npz(forecast/'scores.npz', dm['data'], ('ids', 'actions', 'rank', 'risk'))
    x = transport.read_bank(bank, check(prediction, dm['fit'])['bank'])
    n = transport.TRAIN
    ids = d['ids']
    require(all(np.array_equal(ids, v) for v in (s['ids'], r['ids'], x['id'][n:]))
            and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
            and (ids.reshape(90, 12, 12)//outcomes.CELLS == np.arange(12)[:, None]).all()
            and r['valid'].all() and x['valid'][n:].all()
            and np.array_equal(d['actions'], r['actions'])
            and np.array_equal(d['actions'], x['actions'][n:]), 'D1 D2 F registration')
    y = ll.train_only(margin, x['actions'])
    train = load_fields(forecast/'training.npz', dm['training'], ['H', 'geo'])
    params = load_fields(forecast/'weights.npz', dm['weights'],
                         ['scale_H', 'scale_geo', 'risk_H', 'risk_geo'])
    block = s['mask__BLOCK']
    require(block.sum() == 228 and s['mask__matched'].sum() == 111
            and np.array_equal(s['mask__proposed'], block & s['proof'].any(2)), 'coverage')
    masks = dict(BLOCK=block, proposed=s['mask__proposed'], matched=s['mask__matched'],
                 primary=block & s['roles'][0], secondary=block & s['roles'][1])
    raw = {}
    summary = {}
    for name in ('H', 'geo'):
        score = d['rank'][dm['rank_names'].index(name)]
        risk = d['risk'][dm['risk_names'].index(name)]
        require(risk.tobytes() == s['logit__'+name].tobytes(), 'D risk')
        head = params['risk_'+name]
        reference = link.pool(score, r['valid'])
        past = link.pool(train[name], x['valid'][:n])
        def compute(pool):
            z, coeff, _ = ll.transform(np.concatenate([past, pool]), y)
            require(np.array_equal(coeff, params['scale_'+name]), 'D scale')
            design = np.concatenate([r['base'], z[n:]], axis=-1)
            return ll.accumulate(design, head[1:], head[0])
        first = []
        ordered = np.sort(-score, axis=-1)
        for shift in range(12):
            moved = rotate(score, shift)
            require(rotate(moved, -shift).tobytes() == score.tobytes()
                    and np.sort(-moved, axis=-1).tobytes() == ordered.tobytes(), 'multiset')
            current = link.pool(moved, r['valid'])
            require(reference.tobytes() == current.tobytes()
                    and compute(current).tobytes() == risk.tobytes(), 'invariance')
            first.append(outcomes.first_hit(moved, s['proof']))
            # Carry original tie indices with a joint change of coordinates.
            native = rotate(np.broadcast_to(np.arange(144), score.shape), shift)
            ranks = np.lexsort((native, -moved), axis=-1)
            together = np.take_along_axis(rotate(s['proof'], shift), ranks, axis=-1)
            control = np.where(together.any(-1), together.argmax(-1)+1, 0)
            require(np.array_equal(control, s['first__'+name]), 'joint relabel')
        first = np.stack(first)
        require(np.array_equal(first[0], s['first__'+name])
                and ((first > 0) == s['proof'].any(-1)).all(), 'unaltered baseline and ceiling')
        positive = {}
        if name == 'H':
            require(np.array_equal(score, r['ranks']['H']), 'H score')
            for variant, alt in r['ranks'].items():
                changed_pool = link.pool(alt, r['valid'])
                changed_risk = compute(changed_pool)
                positive[variant] = dict(inputs=int(np.any(changed_pool != reference, -1).sum()),
                                         risk=int((changed_risk != risk).sum()),
                                         alarms=int(((changed_risk >= 0) != (risk >= 0)).sum()))
        raw[name] = first
        summary[name] = dict(verified_logits=int(12*risk.size), verified_pools=int(12*risk.size),
                             all_slates=int(s['mask__proposed'].sum()), value_control=positive,
                             ties={str(k): int((block & (ordered[..., k-1] == ordered[..., k])).sum())
                                   for k in BUDGETS},
                             by_budget={str(k): {tag: describe(first, mask, s['unit'], s['scene'], k)
                                                 for tag, mask in masks.items()} for k in BUDGETS})
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **raw)
    dump(out/'done.json', dict(scoring=pin, blind=blind_pin, forecast=sm['forecast'],
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i in (2, 5) else Path(v) for i, v in enumerate(sys.argv[1:])))
