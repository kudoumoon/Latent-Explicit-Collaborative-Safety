"""C13-D2. Join sealed action-time geometry with the frozen evaluation ledger."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from .oracle import T, TOL, CLOCK, KINDS

STATES = ('penetrating', 'clear', 'contact', 'unresolved')


def classify(lower, upper):
    require((lower <= upper).all(), 'bounds')
    return np.select([upper < -.001, lower > .001, (lower >= -.001) & (upper <= .001)],
                     [0, 1, 2], default=3)


def first(g, error):
    """First possible vs first proven strict crossing. -1 denotes no such sample."""
    confirmed = g+TOL < -.001
    possible = np.minimum(g[..., :-1], g[..., 1:])-error[..., None]-TOL < -.001
    return (np.where(possible.any(-1), possible.argmax(-1), -1),
            np.where(confirmed.any(-1), confirmed.argmax(-1), -1))


def bins(c):
    return {k: int((c == j).sum()) for j, k in enumerate(STATES)}


def quant(a):
    return np.quantile(a, [0., .25, .5, .75, 1.]).tolist() if len(a) else []


def count(x):
    return int(np.sum(x))


def pairs_report(index, c, actors, lo, hi, starts, ends, kinds, laws, source):
    """All positions are canonical. The main actor is always present."""
    left, right = index.T
    sample = c.reshape(3, -1)[:, index]
    require((sample[:2, :, 0] == sample[:2, :, 1]).all(), 'symmetric controls')
    p = actors[:, 0, 2].ravel()
    other = actors[:, 1, 2].ravel()
    require(np.array_equal(other[left], other[right]), 'second actor')
    definite = (p[left] == 0) & (p[right] == 1)
    separation = lo[:, 0, 2].ravel()[right]-hi[:, 0, 2].ravel()[left]
    t0, t1 = starts[:, 0, 2].ravel()[left], ends[:, 0, 2].ravel()[left]
    require(((t0[t1 >= 0] >= 0) & (t0[t1 >= 0] <= t1[t1 >= 0])).all(), 'first bracket')
    rigid = kinds[left//34, 0] == 1
    masks = dict(all=np.ones(len(index), bool), shared=source[:, 3] > 0,
                 absent=~source[:, :2].any(1), rigid=rigid, disc=~rigid)
    masks.update({law: laws[left//34] == law for law in np.unique(laws)})
    summary = {}
    for name, m in masks.items():
        confirmed = m & (t1 >= 0)
        summary[name] = dict(n=count(m), first_actor_block=bins(p[left[m]]),
                             first_actor_free=bins(p[right[m]]),
                             clear_second_or_absent=count(m & (other[left] == 1)),
                             contradictory=count(m & ((lo[:, 0, 2].ravel()[left] >= -.001)
                                                     | (other[left] == 0))),
                             both_certified=count(definite & m),
                             separated=count(m & (separation > 0)),
                             both_states=count(m & (sample[2, :, 0] == 0) & (sample[2, :, 1] == 1)),
                             static=bins(sample[0, m, 0]), linear=bins(sample[1, m, 0]),
                             first_by_node=quant(t1[confirmed]/120),
                             first_possible=quant(t0[confirmed]/120),
                             after_half=count(confirmed & (t0 >= 60)),
                             bracket=quant((t1[confirmed]-t0[confirmed])/120))
    return summary


def evidence(e, v, names, data, kinds, prep):
    from .oracle import align, PINS, CAL, _checked
    import json
    idx = (e[:, 0]*34+e[:, 1]).astype(int)
    have = kinds[idx//34] == 1
    require(np.array_equal(np.isfinite(v).all(-1), have), 'proxy presence')
    ref = check(prep, PINS['prep1'])
    pins = json.loads(_checked(prep/'geo/index.json', ref['geo']))
    expected = np.empty(len(e))
    for h in range(90):
        m = idx//34 == h
        key = f'{231+h:03d}'
        obs = _npz(prep/'geo'/(key+'.npz'), pins[key], (*CAL, 'actions_m', 'depth_m'))
        xyz = align(obs, e[m])
        a = obs['actions_m'][idx[m] % 34][:, [0, 2]]
        a2 = (a*a).sum(1)
        t = np.divide((a*xyz[:, :2]).sum(1), a2, out=np.zeros_like(a2), where=a2 > 0.)
        t = np.rint(np.clip(t, 0, 1)*120)/120
        dist = xyz[:, :2]-a*t[:, None]
        expected[m] = np.sqrt((dist*dist).sum(1)+np.maximum(abs(xyz[:, 2]-1.)-.3, 0.)**2)-.2
    err = abs(v[:, :, 1]-expected[:, None])[have]
    require(err.max() < 1.e-10, 'nearest-node reconstruction')
    d = v[..., 0]
    delta = abs(v[:, :, 1]-e[:, 9, None])[have]
    h = v[:, :, 1:]+d[:, :, None]+TOL < -.001
    proven = h.any(1)
    by_action = np.zeros((3060, 3), bool)
    np.logical_or.at(by_action, idx, proven)
    summary = {}
    for key in np.unique(names):
        sel = names.ravel() == key
        present = sel[idx]
        summary[key] = dict(candidate_with_current=len(np.unique(idx[present])), n=count(present),
                            mesh_proxy=count(present & have.any(1)),
                            distance=quant(d[present & have[:, 0], 0]),
                            two_rigid=count(present & have.all(1)),
                            edges=proven[present].sum(0).tolist(),
                            candidates=by_action[sel].sum(0).tolist())
    pairs, traces = [], []
    for i, j in data['rows']:
        def lookup(k):
            return {(e[r, 3], e[r, 4]): r for r in np.flatnonzero(idx == k)}
        left, right = lookup(i), lookup(j)
        common = sorted(left.keys() & right.keys())
        if not common:
            continue
        a = [left[k] for k in common]
        b = [right[k] for k in common]
        require(np.array_equal(d[a], d[b], equal_nan=True)
                and np.array_equal(h[a, :, :2], h[b, :, :2]), 'paired static proxy')
        r = h[a, 0].any(0)
        pairs.append([i, j, have[a[0], 0], *r, h[b, 0, 2].any(), h[b, 1, 2].any()])
        traces.extend(np.column_stack((a, b)))
    q = np.asarray(pairs)
    require(len(q) == 86, 'common support')
    summary['paired'] = dict(shared=len(q), point_pairs=len(traces),
                             rigid_primary=count(q[:, 2]), frozen=count(q[:, 3]),
                             linear=count(q[:, 4]), scheduled=count(q[:, 5]),
                             linear_lost=count((q[:, 4] == 1) & (q[:, 5] == 0)),
                             linear_gained=count((q[:, 4] == 0) & (q[:, 5] == 1)),
                             free_primary=count(q[:, 6]), free_secondary=count(q[:, 7]))
    summary['sampling'] = dict(n=len(delta), failed_old=count(delta > 1.e-5),
                               max_diff=float(delta.max()), reconstruction_error=float(err.max()))
    return summary, dict(guarantee=h, joint=q, traces=np.array(traces))


def main(out, folder, pin, clock, prep):
    meta = check(folder, pin)
    require(meta['clock'] == CLOCK and digest(folder/'sources.json') == meta['records'],
            'D1 registration')
    body = _npz(folder/'gaps.npz', meta['data'], ('gap', 'error', 'proxy', 'edges',
                                               'kinds', 'laws', 'speed'))
    q = _npz(clock/'pairs.npz', check(clock, CLOCK)['pairs'], ('rows', 'common', 'names'))
    names = q['names']
    g = body['gap']
    lower = g.min(-1)-body['error']-TOL
    upper = g.min(-1)+TOL
    actors = classify(lower, upper)
    combined = classify(lower.min(1), upper.min(1)).transpose(1, 0, 2)
    starts, ends = first(g, body['error'])
    grouped = {k: {label: bins(c[names == label]) for label in np.unique(names)}
               for k, c in zip(KINDS, combined, strict=True)}
    detail = pairs_report(q['rows'], combined, actors, lower, upper, starts, ends,
                          body['kinds'], body['laws'], q['common'])
    points, proofs = evidence(body['edges'], body['proxy'], names, q, body['kinds'], prep)
    issues = ((names == 'BLOCK') & (lower[:, :, 2].min(1) >= -.001)
              | (names == 'FREE') & (upper[:, :, 2].min(1) <= .001))
    conflict = dict(action=count(issues), pairs=detail['all']['contradictory'],
                    free_proof=points['FREE']['candidates'][-1])
    start = g[:, :, 2, :, 0].min(1)
    require(np.all(start == start[:, :1]), 'initial state')
    with (out/'private.npz').open('xb') as f:
        np.savez(f, states=combined, actors=actors, lo=lower, hi=upper, starts=starts, ends=ends,
                 issues=issues, **proofs)
    summary = dict(conflicts=conflict, evidence=points, population=grouped, paired=detail,
                   start=quant(start[:, 0]), starts_in_collision=count(start[:, 0] < -.001))
    dump(out/'done.json', dict(motion=pin, clock=CLOCK, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
