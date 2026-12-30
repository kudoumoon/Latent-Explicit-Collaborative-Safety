"""K5. Is classifying disagreements sufficient? Keep the two scorers fixed."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
import torch

from . import complement as c
from .final import AUDIT, COMBINE, SEEDS, loaded, measure, e

FINAL = '176db0ecd3f79a9c1bd763acf00e621d5213a5c6b9eda0fabefc64a82bcfbe70'
ARMS = ('scores', 'source', 'geo', 'roll', 'sever')


def disputed(prior, partner, floor):
    return ~floor & ((prior >= .5) != (partner >= .5))


def resolve(prior, partner, floor, forecast, protect):
    scope = disputed(prior, partner, floor)
    if protect:
        scope &= prior < .5
    score = np.where(scope, forecast, prior)
    return score, (score >= .5) | floor


def counts(mask, y):
    return dict(rows=int(mask.sum()), dangerous=int((mask & y).sum()),
                parents=np.flatnonzero(mask.reshape(13, -1).any(1)).tolist())


def design(offset, partner, additional):
    x = [np.ones_like(offset), offset, logit(partner)]
    if additional is not None:
        f, a, b, df, da, db = np.moveaxis(additional[..., 2:8], -1, 0)
        x.extend((f-a, b, df-da, db))
    return np.stack(x, -1)


def learn(public, book, signals, localized, base_risk, outer, labels, at_train, *, support):
    bank, offset, probs, fits, tx, y = c.build_bank(
        public, book, signals, localized, base_risk, outer, labels, at_train)
    prior, partner = expit(offset), probs['source']
    floor = (base_risk >= .5) & support
    mask = disputed(prior, partner, floor)
    mask[tx] = False
    e.check(mask.any() and np.unique(y[mask]).size == 2, 'unidentifiable dispute')
    record = dict(nested=fits, i_only=counts(mask & (prior >= .5), y),
                  k_only=counts(mask & (partner >= .5), y), coef={})
    out = dict(prior=prior[tx], partner=partner[tx], base=base_risk[tx])
    for mode in ARMS:
        x = design(offset, partner, None if mode == 'scores' else bank[mode])
        e.check(np.isfinite(x).all(), 'invalid score')
        beta, log = c.fit_extra(x[mask], np.zeros(mask.sum()), y[mask])
        record['coef'][mode] = dict(beta=beta.tolist(), trace=log)
        out[mode] = expit(x[tx] @ beta)
        out[mode+'_x'] = x[tx]
    return out, record


def main(out, prep, target, owners, h5, field, fit, audit, combine, final):
    e.check(e.digest(final/'done.json') == FINAL and e.digest(audit/'done.json') == AUDIT
            and e.digest(combine/'done.json') == COMBINE and e.digest(prep/'public.npz') == e.PUBLIC,
            'receipts')
    m, k = [json.loads((p/'done.json').read_bytes()) for p in (audit, combine)]
    action, support = e.geometry(prep/'public.npz')
    pred, files, logs = c.train(out, field, target, owners, h5, fit, partial(learn, support=support))
    old = loaded(audit/'alarms.npz', m, 'alarms')
    old_data = loaded(combine/'pred.npz', k['files'], 'pred.npz')
    for key in ('prior', 'partner'):
        e.check(np.allclose(pred[key], old_data[key], atol=1.e-9, rtol=0.), key)
    prior, partner, ref = old['I8_risk'], old['frozen_risk'], old['I8_alarm']
    _, base, _ = e.frozen(h5)
    floor = np.concatenate((pred['base'], base['g4'][None])) >= .5
    floor &= support[None]
    e.check(np.array_equal(ref, floor | (prior >= .5)), 'floor drift')
    scope = disputed(prior, partner, floor)
    estimates = {name: np.concatenate((pred[name], pred[name].mean(0, keepdims=True))) for name in ARMS}
    estimates.update(either=np.maximum(prior, partner), both=np.minimum(prior, partner),
                     average=(prior+partner)/2.)
    policies = {'I8': (prior, ref)}
    for mode, value in estimates.items():
        for rule in ('signed', 'positive'):
            score, alarm = resolve(prior, partner, floor, value, rule == 'positive')
            e.check(not ((alarm != ref) & ~scope).any(), 'off-scope edit')
            if rule == 'positive':
                e.check(not (ref & ~alarm).any(), 'withdrawal')
            policies[mode+'_'+rule] = score, alarm
    snapshot = {name+'_'+key: pair[i] for name,pair in policies.items()
                for i,key in enumerate(('risk','alarm'))}
    sealed = e.save(out, 'snapshot.npz', scope=scope, floor=floor, partner=partner, **snapshot)
    e.check(e.digest(target) == e.TARGET, 'target')
    z = loaded(audit/'truth.npz', m, 'truth')
    with np.load(target) as t:
        truth = e.score.labels(t)
    y = truth['y']
    stats, split = {}, {}
    for i, seed in enumerate([*map(str, SEEDS), 'mean']):
        split[seed] = {name:counts(scope[i] & bit,y)
                       for name,bit in (('i_only',ref[i]),('k_only',~ref[i]))}
        for name, (p, alarm) in policies.items():
            row = measure(p[i], alarm[i], truth, z['fixed'], z['active'], z['focus'], action, ref[i])
            row['active'] = e.score.coverage(z['rank_g4'][z['avail']], alarm[i][z['avail']])
            row['on_dispute'] = counts(scope[i] & alarm[i],y)
            stats.setdefault(name,{})[seed] = row
    lengths = {key: {k:v[k] for k in ('i_only','k_only')} for key,v in logs.items()}
    e.seal(out, scores=stats, snapshot=sealed, files=files, audit=AUDIT, combine=COMBINE,
           final=FINAL, train=lengths, test=split, seeds=SEEDS, extra_depth=66924,
           peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
