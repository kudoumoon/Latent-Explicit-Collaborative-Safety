"""E1. Structural dominance and the actual value of querying one entry."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .intake import dump, digest
from .panels import registration, b2, evaluation, SOURCE, AUDIT, VALUE
from .review_order import replay, impacts


def dominance(v):
    move = v['actions'].any(1)
    a = v['hit'][move].T
    pool = v['inside'] & a.any(1)
    idx = np.flatnonzero(pool & v['deeper'])
    clean = pool & ~v['deeper']
    equal, supersets, sizes = [], [], []
    for j in idx:
        row = a[j]
        same = (a == row).all(1)
        larger = (a | ~row).all(1) & ~same
        equal.append(int((same & pool).sum()))
        supersets.append(int((larger & clean).sum()))
        sizes.append(int(row.sum()))
    unlocked = v['hit'] & v['deeper'][None, :] & ~v['current'][:, None]
    return dict(pos=len(idx), tie=equal, larger=supersets, size=sizes,
                unlocked_links=int(unlocked.sum()), unlocked_sources=int(unlocked.any(0).sum()),
                unlocked_actions=int(unlocked.any(1).sum()))


def main(out, prep, base, source, values, audit):
    views, g, scenes = registration(prep, base, source)
    scores = b2(values, ['current', 'fixed', 'H_1051', 'H_2027', 'ray_1051', 'ray_2027'])
    effects, orders, costs, st = [], [], [], []
    for i, (_, _, v) in enumerate(views):
        order, e, z = replay(v, {k: x[i] for k, x in scores.items()})
        e['range'] = impacts(v['hit'], v['top'], v['current'], v['inside'])
        effects.append(e)
        orders.append(order)
        costs.append(z)
        st.append(dominance(v))
    raw = {k: np.stack([a[k] for a in effects]) for k in effects[0]}
    choice = {k: np.array([a[k] for a in orders]) for k in orders[0]}
    with (out/'replay.npz').open('xb') as f:
        np.savez(f, **raw, **{'ix_'+k: v for k, v in choice.items()})
    ledger = dump(out/'structure.json', dict(per_history=st, costs=costs))
    strata, lock, last = evaluation(audit, views)
    strata_list = sorted(np.unique(strata).tolist())
    result = {}
    for k, v in raw.items():
        r = {}
        for label in strata_list:
            use = strata == label
            h = use & v[..., 0]
            r[label] = dict(total=int(use.sum()), conflict=int(h.sum()),
                            touched_scenes=len(set(scenes[h.any(1)])),
                            with_dense=int((h & lock).sum()),
                            first=int((use & v[..., 1]).sum()),
                            withdrawn=int((use & v[..., 2]).sum()),
                            after_dense=int((use & v[..., 2] & ~lock).sum()))
        if k in choice:
            hit = v[..., 0].any(1)
            shared = raw['share'][..., 0].any(1)
            diff = choice[k] != choice['share']
            r['check'] = dict(reads=int((choice[k] >= 0).sum()), histories=int(hit.sum()),
                              different=int(diff.sum()), different_scenes=len(set(scenes[diff])),
                              own_only=int((hit & ~shared).sum()), shared_only=int((shared & ~hit).sum()))
        result[k] = r
    def flatten(key):
        return [item for r in st for item in r[key]]
    affected = np.array([v['pos'] > 0 for v in st])
    cost = {k: np.array([r[k] for r in costs]) for k in costs[0]}
    eligible = cost['eligible']
    current = np.array([v['current'] for _, _, v in views])
    old = np.array([v['hit'].any(1) for _, _, v in views])
    positive = len(flatten('size'))
    observed = dict(population=len(st), rejected=int((old | current).sum()),
                    only_old=int((old & ~current).sum()), both=int((old & current).sum()),
                    only_current=int((current & ~old).sum()), links=int(sum(v['hit'].sum()
                          for _, _, v in views)), multi=int(cost['multi'].sum()),
                    no_last_rejection={k: int(((strata == k) & ~last & (old | current)).sum())
                                       for k in strata_list},
                    available_histories=[int((eligible == 0).sum()), int((eligible == 1).sum()),
                                         int((eligible > 1).sum())],
                    affected_histories=int(affected.sum()), affected_groups=int(affected[g].any(1).sum()),
                    affected_scenes=len(set(scenes[affected])),
                    totals={k: a.sum(axis=0).tolist() for k, a in cost.items()},
                    conflicts_with_movement=positive,
                    lacking_current={k: sum(r['unlocked_'+k] for r in st)
                                     for k in ('links', 'sources', 'actions')},
                    conflicting_singletons=sum(x == 1 for x in flatten('size')),
                    tied=sum(x > 1 for x in flatten('tie')),
                    dominated=sum(x > 0 for x in flatten('larger')))
    require(observed['rejected'] == 623 and observed['totals']['old'] == 2093, 'E0 census')
    dump(out/'done.json', dict(source=SOURCE, value=VALUE, audit=AUDIT, structural=ledger,
                               evidence=digest(out/'replay.npz'),
                               summary=dump(out/'summary.json', dict(structure=observed, rules=result))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
