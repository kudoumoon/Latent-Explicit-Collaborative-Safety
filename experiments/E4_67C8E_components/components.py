"""Coordinate ablations and within-command comparisons on the three active bins."""
from collections import defaultdict

import numpy as np

from experiments.E4_67C2_local.run import check, shift
from experiments.E4_67C8B_sources.measure import agrees

SUBSETS = ('m', 'c', 's', 'mc', 'ms', 'cs')
USE = np.arange(34) != 1


def fields(r):
    check(r.shape[1] == 8 and not r[:, 3:].any() and np.isfinite(r).all(), 'support')
    x, y, z = r[:, :3].T
    center = y-(x+z)*.5
    slope = (z-x)*.5
    m = np.zeros_like(r)
    m[:, :3] = ((x+y+z)/3)[:, None]
    c = np.zeros_like(r)
    c[:, :3] = center[:, None]*np.array([-1., 2., -1.])/3
    s = np.zeros_like(r)
    s[:, 0], s[:, 2] = -slope, slope
    agrees(m+c+s, r)
    values = dict(original=r, zero=np.zeros_like(r), m=m, c=c, s=s, mc=m+c, ms=m+s, cs=c+s)
    values['flip'] = r.copy()
    values['flip'][:, :3] = r[:, 2::-1]
    agrees(m+c-s, values['flip'])
    values['shift'] = shift(r)
    values['slot'] = np.repeat(r.reshape(-1, 390, 8).mean(1), 390, axis=0)
    return values


def local(r, g, indices, projection):
    """Rows within one stratum have identical query counts. Only the address varies."""
    q = np.asarray(projection, dtype=float)
    q /= q.sum()
    x, y, z = r[indices, :3].T
    m = (x+y+z)/3
    c = y-(x+z)/2
    ac = (q[1]-1/3)*c
    ds = (q[2]-q[0])*(z-x)/2
    wrong = (indices//26)*26 + (indices % 26 + 13) % 26
    return dict(H=m+ac+ds, m=m, c=ac, s=ds, cs=ac+ds, raw_c=c, gap=y-x,
                G=g[indices, :3] @ q, shift=r[wrong, :3] @ q)


def compare(r, g, d, support, previous=None):
    """Positive-address-weighted matched comparisons, ties get half credit."""
    check(d.shape == (len(r), 8) and support.shape == (len(r),), 'address set')
    live = d.sum(1) > 0
    positive = live & support
    result = dict(points=int(support.sum()), live=int(positive.sum()), matched=0,
                  with_third=0, comparisons=0, stats={})
    groups = defaultdict(list)
    for j in np.flatnonzero(live):
        groups[(int(j//390), *map(int, d[j, :3]))].append(j)
    totals = defaultdict(lambda: np.zeros(2))
    for key, address in groups.items():
        ids = np.asarray(address)
        mask = support[ids]
        n = int(mask.sum())
        if n == 0 or n == len(ids):
            continue
        result['matched'] += n
        result['comparisons'] += n*(len(ids)-n)
        result['with_third'] += n*int(key[-1] > 0)
        now = local(r, g, ids, key[1:])
        if previous is not None:
            before = local(previous, g, ids, key[1:])
            now = {k: v-before[k] for k, v in now.items()}
        for k, v in now.items():
            pos, neg = v[mask], np.sort(v[~mask])
            credit = (np.searchsorted(neg, pos, 'left')+np.searchsorted(neg, pos, 'right'))*.5
            totals[k] += [credit.sum()/len(neg), pos.sum()-n*neg.mean()]
    if result['matched']:
        result['stats'] = {k: (v/result['matched']).tolist() for k, v in totals.items()}
    return result


def strata(d, e, support):
    """Use integer cross products to test equality of the third query coefficient."""
    a, b = d.sum(1), e.sum(1)
    both = (a > 0) & (b > 0)
    none = (d[:, 2] == 0) & (e[:, 2] == 0)
    same = d[:, 2]*b == e[:, 2]*a
    varied = d[:, 1]*b != e[:, 1]*a
    return {key: [int((both & mask & m).sum()) for m in
                  (np.ones_like(both), support, varied, varied & support)]
            for key, mask in [('none', none), ('same', same & ~none), ('different', ~same)]}


def grouped(records):
    """Equally weight represented groups. Report no value for an empty subset."""
    values = defaultdict(list)
    for group, x in records:
        values[group].append(x)
    if not values:
        return None
    x = np.asarray([np.mean(v, axis=0) for v in values.values()])
    leave = None
    if len(x) > 1:
        y = (x.sum(0)-x)/(len(x)-1)
        leave = [y.min(0).tolist(), y.max(0).tolist()]
    return dict(n=len(records), groups=len(x), macro=x.mean(0).tolist(),
                micro=np.mean([v for g, v in records], axis=0).tolist(), leave=leave)


def matched_table(records):
    valid = [(g, x['stats']) for g, x in records if x['matched']]
    totals = {k: sum(x[k] for g, x in records)
              for k in ('points', 'live', 'matched', 'with_third', 'comparisons')}
    return dict(**totals, actions=len(records), represented=len(valid),
                methods={k: grouped([(g, x[k]) for g, x in valid])
                         for k in (valid[0][1] if valid else [])})
