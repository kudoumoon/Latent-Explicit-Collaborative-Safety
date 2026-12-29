"""E4.68-C2b. Family-local budgets and single-command evidence triggers."""
import csv
from pathlib import Path
import sys

import numpy as np

from . import dispatch as d
from .dispatch import digest, dump, require, r, learn


def ranks(score, allow, family):
    """Every family orders only its eligible requests, never a cross-fitted score pool."""
    require(score.shape == allow.shape and len(family) == len(score)
            and np.isfinite(score[allow]).all(), 'family-local panel')
    order = np.zeros(score.shape, np.int32)
    for k in np.unique(family):
        mask = allow & (family == k).reshape(-1, 1, 1)
        idx = np.flatnonzero(mask)
        order.flat[idx[np.argsort(-score.flat[idx], kind='stable')]] = np.arange(1, len(idx)+1)
    return order


def triggers(pred, site):
    """First-support logit, masked to the proposed site and requested prefix."""
    raw = pred['neutral_source'][:, :, 0]
    logits = np.maximum.accumulate(raw, axis=1).reshape(*site.shape, 9)
    return np.take_along_axis(logits, site[..., None], axis=-1)[..., 0] >= 0.


def continuation(first, row, post, site):
    active = first[1] == 0
    q = active & (r.serve.pick(post['q'], site) >= .5)
    p = active & (post['risk'] >= .5)
    prior = active & (row['risk'] >= .5)
    return dict(prior=prior, post=p, q=q, union=p | q, prior_q=prior | q,
                stop_refute=(p | q) & (first[2] == 0))


def run(out, cache, seg, labels, models):
    meta = r.m.check(cache, r.serve.s.CACHE)
    require(digest(cache/'panel.npz') == meta['panel'], 'cache')
    with np.load(cache/'panel.npz', allow_pickle=False) as x:
        panel = {k: x[k] for k in ('base','ids','low','gap','RGB')}
    ids, base = panel['ids'], panel['base']
    family = r.c.old.FOLD
    allow = base == 'PASS'
    require(allow.sum() == 640 and np.array_equal(np.unique(family), np.arange(6)), 'panel')
    plans, static = d.initial(panel, models)
    priority, gates = {}, {}
    for name, (_, v) in static.items():
        priority[name] = (name, ranks(r.serve.pick(v, plans[name]), allow, family))
    for name, row in models.items():
        p = row['risk']
        site = plans[name]
        q = r.serve.pick(row['q'], site)
        support = triggers(row['pred'], site)
        gates[name] = dict(p=allow & (p >= .5), source=allow & support,
                           either=allow & (support | (p >= .5)))
        for key, v in [('risk', p), ('q', q), ('pq', p*q), ('risk_C16_RGB', p)]:
            who = 'C16_RGB' if key == 'risk_C16_RGB' else name
            priority[name+'__'+key] = who, ranks(v, allow, family)
    files = {}

    def seal(key, arrays):
        files[key] = r.d.seal(out/key, arrays)

    seal('options.npz', {**plans, **{'rank__'+k: a for k, (_, a) in priority.items()},
                         **{k+'__gate__'+m: a for k, g in gates.items() for m, a in g.items()}})
    info = r.m.check(seg, r.SEG)
    bank = r.m._npz(seg/'physical.npz', info['physical'], ('ids','counts','refuted'))
    require(info['cache'] == r.serve.s.CACHE and np.array_equal(ids, bank['ids']), 'bank binding')
    # Counterfactual full queues. No unpurchased row enters a priority or another query.
    paid = {k: r.pay(allow, v, bank) for k, v in plans.items()}
    first = paid['center']
    sites, masks = {}, {}
    for name, row in models.items():
        post = d.posterior(row['pred'], first, bank)
        sites[name] = d.choose(post['site'], first)
        masks[name] = continuation(first, row, post, sites[name])
    seal('alternative.npz', {**sites, **{k+'__buy__'+m: a for k, g in masks.items() for m, a in g.items()}})
    second = {k: r.pay(first[1] == 0, v, bank) for k, v in sites.items()}
    seal('replies.npz', {**paid, **{'again__'+k: v for k, v in second.items()}})
    y = learn.supplemental(labels, ids)
    require(np.array_equal(base, y['base']), 'baseline')
    danger = (y['truth'] == 'PENETRATION') & allow
    require(not any(((a[1] > 0) & ~danger).any() for a in [*paid.values(), *second.values()]),
            'unexpected new physical rejection on a legal movement')
    counts = [int(danger[family == k].sum()) for k in range(6)]
    report = dict(danger=counts, center_hits=int((first[1] > 0).sum()), local={}, gate={}, follow={})
    for key, (who, order) in priority.items():
        hits = paid[who][1] > 0
        require(all((order[family == k] == 12).sum() == 1 for k in range(6)), '12 per family')
        report['local'][key] = [[int(((order[family == k] <= n) & hits[family == k]).sum())
                                for k in range(6)] for n in range(1, 13)]
    for name in models:
        for kind, rules, reply in [('gate', gates, paid), ('follow', masks, second)]:
            for m, mask in rules[name].items():
                hit = mask & (reply[name][1] > 0)
                report[kind][name+'__'+m] = dict(calls=int(mask.sum()), hits=int(hit.sum()),
                    refuted_hits=int((hit & (first[2] == 1)).sum()) if kind == 'follow' else None)
    path = out/'choices.csv'
    with path.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('model family history side prefix rank_p rank_q rank_pq rank_p_rgb rank_geometry '
                   'tile count rgb_count geometry_count p source center_count refuted next_tile '
                   'next_count follow_p follow_q'.split())
        for name in models:
            for ix in zip(*np.where(danger)):
                i, s, j = ix
                a, b = paid[name], second[name]
                w.writerow([name, family[i], *ix, *[priority[name+'__'+k][1][ix]
                            for k in ('risk','q','pq','risk_C16_RGB')], priority['geometry'][1][ix],
                            ids[i,s,a[0][ix]], a[1][ix], paid['C16_RGB'][1][ix], paid['geometry'][1][ix],
                            int(gates[name]['p'][ix]), int(gates[name]['source'][ix]), first[1][ix],
                            first[2][ix], ids[i,s,b[0][ix]] if b[0][ix] >= 0 else '', b[1][ix],
                            int(masks[name]['post'][ix]), int(masks[name]['q'][ix])])
    files[path.name] = digest(path)
    files['summary.json'] = dump(out/'summary.json', report)
    return files


def main(out, root, cache, seg, labels, *pairs):
    models, pins = d.load(root, pairs)
    files = run(out, cache, seg, labels, models)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), files=files, models=pins,
                                                dispatch=digest(d.__file__))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
