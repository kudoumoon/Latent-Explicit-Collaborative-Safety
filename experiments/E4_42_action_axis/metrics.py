"""Contrast two commands at the same state. All statistical units are layouts."""
import json
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check

STAGES = ('clean', 'first', 'endpoint', 'last', 'stored', 'natural', 'roundtrip', 'static')
NAMES = {-.5: 'average', -1.: 'exchange', .5: 'boost'}


def dot(x, y):
    check(x.shape == y.shape and x.dtype == y.dtype == np.float64, 'use FP64')
    return float(np.einsum('i,i->', x.ravel(), y.ravel(), optimize=False))


def direction(a, b, left, right):
    response = a-b
    target = left-right
    norm, total = dot(response, response), dot(target, target)
    product = dot(response, target)
    check(total > 0 and np.isfinite([norm, total, product]).all(), 'invalid reference or response')
    g = product/total
    perp = response-g*target
    return dict(norm=norm, product=product, target=total, g=g, amplitude=(norm/total)**.5,
                cosine=product/(norm*total)**.5 if norm > 0 else None,
                orthogonal=(dot(perp, perp)/total)**.5,
                credit=.5 if product == 0 else float(product > 0),
                predicted_boost_win=product > 1.5*norm)


def loss_bounds(y, other, target):
    check(y.shape[0] == 32, '32 latent channels')
    d, r = y-other, y-target
    total = dot(r, r)
    norm = dot(d, d)
    optimum = max(0., -dot(r, d))**2/norm if norm else 0.
    lengths = (d*d).sum(0)
    numerators = np.maximum(0., -(r*d).sum(0))**2
    valid = lengths > 0
    per_token = float((numerators[valid]/lengths[valid]).sum())
    check(0 <= optimum <= per_token+1e-9 and per_token <= total+1e-8, 'projection bound')
    actual = {}
    for amount, name in NAMES.items():
        residual = r+amount*d
        actual[name] = dot(residual, residual)
    check(total-actual['boost'] <= optimum+1e-8, 'global bound')
    return dict(base=total, global_max=optimum, token_max=per_token,
                inactive=int((~valid).sum()), **actual)


def pair(a, b, left, right, bound):
    row = direction(a, b, left, right)
    if not bound:
        return row
    items = [loss_bounds(a, b, left), loss_bounds(b, a, right)]
    row.update(by_side=items)
    for field in items[0]:
        row[field] = sum(r[field] for r in items)
    for amount, name in NAMES.items():
        expected = 2*amount*((1+amount)*row['norm']-row['product'])
        observed = row[name]-row['base']
        check(np.isclose(expected, observed, atol=1e-8, rtol=1e-10), 'paired identity')
    return row


def indices():
    for seed in SEEDS:
        for world in WORLDS:
            for stage in STAGES:
                for n in ([None] if stage in ('roundtrip', 'static') else (0, 1)):
                    for anchor in (SIDES if stage in ('last', 'stored') else [None]):
                        yield seed, world, stage, n, anchor


def compact(rows):
    out = {}
    for name in ('g', 'amplitude', 'cosine', 'orthogonal', 'credit'):
        values = [r[name] for r in rows if r[name] is not None]
        out[name] = float(np.mean(values)) if values else None
        out[name+'_n'] = len(values)
    out['count'] = len(rows)
    if 'base' in rows[0]:
        total = sum(r['base'] for r in rows)
        check(total > 0 and np.isfinite(total), 'zero denominator')
        for k in NAMES.values():
            out[k] = 1-sum(r[k] for r in rows)/total
        for k in ('global_max', 'token_max'):
            out[k] = sum(r[k] for r in rows)/total
        out['boost_wins'] = sum(r['predicted_boost_win'] for r in rows)
        out['base'] = total
    return out


def confidence(data, draws):
    if any(v is None for v in data):
        return None
    x = np.asarray(data, dtype=np.float64)
    check(x.shape == (12,) and np.isfinite(x).all(), 'layout comparison')
    return dict(mean=float(x.mean()), ci=np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist(),
                delete_one=((x.sum()-x)/11).tolist(), worst_seed=SEEDS[int(x.argmin())],
                positive=int((x > 0).sum()))


def summarize(rows):
    ordered = sorted(rows, key=lambda r: (r['seed'], WORLDS.index(r['world']),
                     STAGES.index(r['stage']), -1 if r['n'] is None else r['n'], r['anchor'] or ''))
    check([tuple(r[k] for k in ('seed', 'world', 'stage', 'n', 'anchor')) for r in ordered]
          == list(indices()), 'incomplete or repeated pair')
    draws = np.random.default_rng(442).integers(12, size=(10000, 12))
    report = {}
    for stage in STAGES:
        data = [r for r in ordered if r['stage'] == stage]
        for region in ('full', 'center'):
            by_layout = [dict(seed=s, **compact([r[region] for r in data if r['seed'] == s]))
                         for s in SEEDS]
            effects = {k: confidence([r[k] for r in by_layout], draws)
                       for k in by_layout[0] if k not in ('seed', 'count', 'base')
                       and not k.endswith('_n')}
            strata = {}
            for field in ('anchor', 'n', 'world'):
                for value in dict.fromkeys(r[field] for r in data if r[field] is not None):
                    stratum = [r for r in data if r[field] == value]
                    layouts = [compact([r[region] for r in stratum if r['seed'] == s]) for s in SEEDS]
                    strata[f'{field}_{value}'] = {
                        k: float(np.mean([r[k] for r in layouts])) for k in layouts[0]
                        if k != 'base' and all(r[k] is not None for r in layouts)}
            report[stage+'_'+region] = dict(pairs=len(data), wins=sum(r[region]['g'] > 0 for r in data),
                ties=sum(r[region]['g'] == 0 for r in data), layouts=by_layout, stats=effects, strata=strata)
    primary = report['last_full']
    g, boost = (primary['stats'][k] for k in ('g', 'boost'))
    positive = g['ci'][0] > 0 and g['mean'] < 1 and all(
        primary['strata'][a]['g'] > 0 for a in ('anchor_left', 'anchor_right', 'n_0', 'n_1'))
    enough = boost['mean'] >= .01 and boost['ci'][0] > 0 and min(boost['delete_one']) > 0
    upper = primary['stats']['token_max']['mean'] >= .01
    return dict(bootstrap_seed=442, draws=10000, layouts=12, effects=report,
                gates=dict(positive=positive, dose=enough, global_candidate=positive and enough,
                           local_ceiling=upper, local_candidate=positive and upper,
                           rgb=.9 <= report['roundtrip_full']['stats']['g']['mean'] <= 1.1))


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1])
    rows = list(map(json.loads, (root/'pairs.jsonl').read_text().splitlines()))
    report = summarize(rows)
    check(report == json.loads((root/'summary.json').read_text())['statistics'], 'summary mismatch')
    print(report['gates'])
