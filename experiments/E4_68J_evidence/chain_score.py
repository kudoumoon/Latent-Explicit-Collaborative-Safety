"""J5. Replay competing causes, test frozen composition before any retrained claim."""
import json
from pathlib import Path
import sys

import numpy as np

from . import evaluate as e
from .proof import (metrics, increment, flips, strata, contribution, changes, donor_effect,
                    OWNERS, KEYS, VARIANTS)
from .evaluate import check, save, seal, digest, score


def assemble(rows, delta, support, smooth, frozen=False):
    def merge(x, y):
        return x+(1.-x)*y if smooth else np.maximum(x, y)
    f, a = rows['fixed'], rows['active']
    raw = merge(f, a)
    if not frozen:
        check(np.allclose(rows['risk'], raw, rtol=0., atol=3.e-7), 'composition')
        raw = rows['risk']
    else:
        check((raw >= np.maximum(f, a)-1.e-14).all(), 'monotone')
    paid_a = e.update(a, np.broadcast_to(delta, a.shape))
    paid = merge(f, paid_a)
    data = dict(fixed=f, active=a, risk=raw, paid=paid, paid_active=paid_a)
    if not frozen:
        data.update(unpaired=rows['unpaired'], swapped=rows['swapped'])
    z = {k: np.concatenate([x, x.mean(0, keepdims=True)]) for k, x in data.items()}
    # Match the recorded float32 ensemble for the native eligibility test.
    if not frozen:
        z['risk'][-1] = z['risk'][-1].astype(np.float32)
    z['guard'] = (z['paid'] >= .5) | (support[None] & (z['risk'] >= .5))
    check((z['guard'] >= (z['fixed'] >= .5)).all(), 'fixed warning lost')
    return z


def load(folder, meta, mode):
    result = {}
    for i in e.SEEDS:
        p = folder/f'{mode}_{i}.npz'
        check(digest(p) == meta['files'][p.name], 'row digest')
        with np.load(p) as d:
            for name in KEYS:
                result.setdefault(name, []).append(d[name])
    z = {name: np.stack(values).astype(float) for name, values in result.items()}
    check(all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in z.values()),
          'forecast range')
    check(np.allclose(z['fixed'], z['fixed'][:, ::3].repeat(3, 1), atol=1.e-6, rtol=0.),
          'stationary drift')
    return z


def main(out, prep, target, mapped, h5, owners, old, fit, evaluation):
    check(digest(prep/'public.npz') == e.PUBLIC and digest(mapped/'learned.npz') == e.G4,
          'public and G4')
    act, support = e.geometry(prep/'public.npz')
    offsets, base, hit = e.frozen(h5)
    delta = increment(h5, offsets['paid'], base['g4'])
    meta = json.loads((fit/'done.json').read_bytes())
    g = json.loads((mapped/'done.json').read_bytes())
    g4 = e.forecasts(mapped, g['files'], 'learned', offsets, support)
    original = load(old, json.loads((old/'done.json').read_bytes()), 'source')
    bank = {'J3': assemble(original, delta, support, False),
            'frozen': assemble(original, delta, support, True, True)}
    for name in meta['modes']:
        bank[name] = assemble(load(fit, meta, name), delta, support, name != 'maskmax')
    private = save(out, 'private.npz', **{m+'__'+k: v for m, r in bank.items() for k, v in r.items()})

    check(digest(target) == e.TARGET and digest(owners/'owners.npz') == OWNERS, 'label pins')
    with np.load(target) as t, np.load(owners/'owners.npz') as z:
        truth = score.labels(t)
        fixed, active = (z[k][..., 1] < -.001 for k in ('fixed', 'active'))
    y, c = truth['y'], truth['contact']
    check(np.array_equal(y, fixed | active) and int((~fixed).sum()) == 1035, 'union label')
    groups = strata(fixed, active, c)
    _, focus, _ = e.cohorts(truth, base, hit)
    pairs = changes(y, act)
    rows = {}
    for name, pred in bank.items():
        rows[name] = {}
        for i, seed in enumerate(VARIANTS):
            x = {k: v[i] for k, v in pred.items()}
            prob = x['active']
            comp = score.comparisons(act, y, c, prob)
            r = dict(active_swap=comp['swap'], active_did=comp['did'],
                     conditional_brier=float(np.mean((prob[~fixed]-active[~fixed])**2)))
            for stage in ('risk', 'guard'):
                alarm = x[stage] >= .5
                p = x[stage if stage == 'risk' else 'paid']
                ref = g4[seed][1]['native' if stage == 'risk' else 'paid'][1]
                summary = metrics(p, alarm, y, c, act, focus)
                summary['vs_I'] = e.transitions(alarm, ref, y, c)
                summary['vs_J3'] = flips(alarm, bank['J3'][stage][i] >= .5, groups)
                summary['chain_vs_arm'] = flips(bank['chain'][stage][i] >= .5, alarm, groups)
                a = x['active' if stage == 'risk' else 'paid_active']
                merged = (p >= .5) & (x['fixed'] < .5) & (a < .5)
                summary['weak_pair'] = {key: int((merged & val).sum()) for key, val in groups.items()}
                r[stage] = summary
            if 'unpaired' in x:
                r['local_effect'] = contribution(x['risk'], x['unpaired'], pairs)
                r['donor'] = donor_effect(x['risk'], x['swapped'], pairs)
                for k in ('unpaired', 'swapped'):
                    r[k] = flips(x['risk'] >= .5, x[k] >= .5, groups)
            rows[name][seed] = r
    audit = json.loads((evaluation/'done.json').read_bytes())
    check(audit['fit'] == digest(fit/'done.json') and audit['h5'] == e.UPDATE and
          digest(evaluation/'private.npz') == audit['private'], 'forecast chain')
    with np.load(evaluation/'private.npz') as z:
        for name in meta['modes']:
            check(np.array_equal(z[name+'__mean_native_alarm'], bank[name]['risk'][-1] >= .5),
                  'native replay')
    seal(out, fit=digest(fit/'done.json'), old=digest(old/'done.json'), public=e.PUBLIC,
         evaluation=digest(evaluation/'done.json'), private=private, results=rows, extra_depth=66924,
         note='Conditional Brier uses 1035 non-fixed-penetrating actions. Flips [added,removed]. '
              'Guard transfers H5 paid-only term and protects original sphere eligibility. '
              'Weak pair before protection. Fixed-only is not all persistent alerts.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
