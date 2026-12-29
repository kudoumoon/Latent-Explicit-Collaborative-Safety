"""C22-D. Two-stage causal re-observation on the fixed clock."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.segment_certificate import brake_bound, select_boundary
from experiments.E4_67C11_value.intake import dump
from . import route as c, segment as b

V = b.b.V
F = b.expiry.FREE
HALF = b.expiry.HALF
DUE = .75
LAG = .125
ROUTES = ('near', 'H', 'E', 'opposite_H')
MODES = ('one', 'early', 'prior', 'renew')


def deadlines(grant, two, limit=.625):
    eligible = grant & (b.TICKS <= (limit if two else DUE))
    return select_boundary(eligible, b.TICKS, 'latest')


def allow_again(unknown, old, fresh, renew):
    return unknown and (old or (renew and fresh))


@lru_cache(None)
def mask(j, q, t, braking):
    if not braking:
        return b.necessary(j, q, t)
    x, y = b.expiry.masks()[:2]
    bound = brake_bound(x, y, b.d.LENGTHS[j], DUE, V, start=q)
    return bound+V*t <= F


@lru_cache(None)
def grid():
    return np.column_stack(b.expiry.masks()[:2])


def carry(j, q, t, previous, stamp, braking=False):
    first = previous & mask(j, q, stamp, braking)
    return c.reachable(grid(), first, mask(j, q, t, braking), (t-stamp)*V, HALF)


def choose(axis, active, focus, budget):
    intervals, missing = b.cover.endpoints(b.b.incidence(axis), active, b.ORDER)
    core = b.ORDER[b.cover.stab(intervals)]
    cols = c.plan_columns(core, missing, focus, budget)
    require(0 <= min(cols) and max(cols) < 832 and len(np.unique(cols)) == budget, 'quota')
    return cols, len(core), missing


def plans(start, a, pred, visible, tag, strategy, limit):
    rows = np.argwhere(start['initial'] == 'UNKNOWN')
    length = len(rows)
    require(length == 189, 'shared first decision')
    paired = strategy == 'two'
    size = 64 if paired else 128
    q = deadlines(start['grant'], strategy != 'one', limit)[tuple(rows.T)]
    require(((q >= .5) & (q <= (.625 if paired else .75))).all(), 'first authorization')
    if strategy != 'one' and limit == .5:
        require((q == limit).all(), 'no spare planning time')
    out = dict(rows=rows, q=q, t=q-LAG, columns=np.empty((length, size), int),
               cost=np.empty((length, 2), int))
    free, brake = [], []
    for r, (i, s, j) in enumerate(rows):
        ax = tuple(a['axes'][i, s])
        keep = b.possible(ax, start['cols'][i], visible[i])
        path = carry(j, q[r], q[r]-LAG, keep, 0.)
        halt = carry(j, q[r], q[r]-LAG, keep, 0., True) if paired else np.zeros_like(path)
        target = c.priority(a, pred, i, s, j, visible[i])[tag]
        cols, cost, missing = choose(ax, path | halt, target, size)
        out['columns'][r], out['cost'][r] = cols, (cost, missing)
        free.append(np.packbits(path))
        brake.append(np.packbits(halt))
    return dict(**out, path=np.stack(free), halt=np.stack(brake))


def first(a, plan, acquire):
    n, width = plan['columns'].shape
    out = dict(xyz=np.empty((n, width, 3)), state=np.empty(n, dtype='U7'),
               grant=np.zeros(n, bool), proof=np.empty((n, 3)), brake_missing=np.empty(n, int))
    for r, (i, s, j) in enumerate(plan['rows']):
        q, t, cols = plan['q'][r], plan['t'][r], plan['columns'][r]
        axis = tuple(a['axes'][i, s])
        xyz = acquire(i, t, cols)
        out['xyz'][r] = xyz
        out['state'][r], out['proof'][r] = b.verify(axis, j, q, t, cols, xyz, plan['path'][r])
        left = b.possible(axis, cols, xyz)
        halt = np.unpackbits(plan['halt'][r], count=len(left)).astype(bool)
        out['brake_missing'][r] = int((left & halt).sum())
        out['grant'][r] = width == 64 and out['brake_missing'][r] == 0
    return out


def follow(start, a, pred, tag, plan, first_read, renew):
    old = start['grant'][tuple(plan['rows'].T)][:, -1]
    used = np.array([allow_again(s == 'UNKNOWN', prior, new, renew) for s, prior, new in
                     zip(first_read['state'], old, first_read['grant'], strict=True)])
    index = np.flatnonzero(used)
    cols = np.empty((len(index), 64), int)
    targets = np.empty((len(index), plan['path'].shape[1]), 'u1')
    need = np.empty((len(index), 2), int)
    for k, r in enumerate(index):
        i, s, j = plan['rows'][r]
        axis = tuple(a['axes'][i, s])
        xyz = first_read['xyz'][r]
        t = plan['t'][r]
        require(t+LAG == plan['q'][r] <= DUE-LAG, 'second acquisition after receipt')
        residual = b.possible(axis, plan['columns'][r], xyz)
        residual &= np.unpackbits(plan['path'][r], count=len(residual)).astype(bool)
        path = carry(j, DUE, DUE-LAG, residual, t)
        targets[k] = np.packbits(path)
        focus = c.priority(a, pred, i, s, j, xyz)[tag]
        cols[k], price, missing = choose(axis, path, focus, 64)
        need[k] = price, missing
    return dict(index=index, columns=cols, path=targets, cost=need, old=old)


def finish(start, plan, first_read, second, acquire):
    state = start['initial'].copy()
    end = np.where(state == 'PASS', 1., -1.)
    actual = first_read['state'].copy()
    q = plan['q'].copy()
    if second is not None:
        rows = second['index']
        proof = np.empty((len(rows), 3))
        xyz = np.empty((len(rows), 64, 3))
        for k, r in enumerate(rows):
            i, s, j = plan['rows'][r]
            columns = second['columns'][k]
            require(actual[r] == 'UNKNOWN' and (second['old'][r] or first_read['grant'][r]),
                    'unauthorized extension')
            xyz[k] = acquire(i, DUE-LAG, columns)
            actual[r], proof[k] = b.verify(tuple(start['axes'][i, s]), j, DUE, DUE-LAG,
                                            columns, xyz[k], second['path'][k])
            q[r] = DUE
    idx = tuple(plan['rows'].T)
    state[idx] = actual
    end[idx] = np.where(actual == 'PASS', 1., q)
    result = dict(state=state, end=end, clock=q)
    if second is not None:
        result.update(xyz=xyz, proof=proof)
    return result

def score(start, plan, reply, again, result, truth, f):
    state, end, gap = result['state'], result['end'], truth['gap'][f]
    ix = tuple(plan['rows'].T)
    last = truth['last'][f][ix]
    require((result['clock'] <= last+1.e-10).all(), 'receipt past last brake')
    if plan['columns'].shape[1] == 64:
        safe = truth['stopped'][f, ..., -1][ix] >= -b.EPS
        require(not (reply['grant'] & ~safe).any(), 'invalid new authorization')
    full = end == 1.
    idx = np.where((end >= 0.) & ~full, np.searchsorted(b.TICKS, end)+1, 0)
    halt = np.take_along_axis(truth['stopped'][f], idx[..., None], -1)[..., 0]
    executed = np.where(full, gap, halt)
    require(not (executed < -b.EPS).any() and not ((state == 'REJECT') & (gap >= -b.EPS)).any(),
            'unsafe outcome')
    y = np.where(gap < -b.EPS, 'PENETRATION', np.where(gap > b.EPS, 'FREE', 'CONTACT'))
    fraction = np.where(full, 1., np.where(end >= 0, end+.125, 0.))
    row = dict(table=b.clearance.metrics(y, start['initial'], state)['table'],
               actual_min_gap=float(executed.min()), metres=float((fraction*b.d.LENGTHS).sum()),
               fraction=float(fraction.mean()), initial_rechecks=len(last),
               new_pass=int((state[ix] == 'PASS').sum()), new_reject=int((state[ix] == 'REJECT').sum()),
               pending_stop=int((state[ix] == 'UNKNOWN').sum()))
    paid = 416*648+plan['columns'].size
    if again is not None:
        r = again['index']
        new = r[~again['old'][r]]
        paid += again['columns'].size
        both = state[ix]
        row.update(second=len(r), extended=len(new), second_pass=int((both[r] == 'PASS').sum()),
                   second_reject=int((both[r] == 'REJECT').sum()),
                   extension_pass=int((both[new] == 'PASS').sum()),
                   extension_reject=int((both[new] == 'REJECT').sum()),
                   extension_stop=int((both[new] == 'UNKNOWN').sum()),
                   same_tick=int((plan['q'][r] == .625).sum()))
    require(paid <= 416*648+189*128, 'cap')
    return dict(**row, columns=paid), executed


def main(out, scored, fresh, past, earlier, limit=.625):
    from . import sensor
    a, pred, scan, start = b.baseline(scored, fresh, past, earlier)
    visible = np.take_along_axis(scan, start['cols'][..., None], axis=1)
    require(tuple(sensor.SCENARIOS) == b.timed.SCENARIOS and sensor.BRAKE == .25, 'registration')
    for i in range(108):
        for scene in sensor.SCENARIOS:
            require(np.allclose(sensor.observe(i, scene, 0.), scan[i], atol=1.e-10, rtol=0.),
                    'common prefix')
    parents = [b.value.SCORED, b.b.NEW, b.cover.B_PIN, b.D2]
    sealed = dict(parents=parents, start=b.d.seal(out/'start.npz', start))
    p = {tag+'_'+style: plans(start, a, pred, visible, tag, style, limit)
         for tag in ROUTES for style in ('one', 'early', 'two')}
    sealed['requests'] = b.d.seal(out/'requests.npz', b.flat(p))
    initial, followup, decisions = {}, {}, {}
    for scene in sensor.SCENARIOS:
        def acquire(i, t, columns):
            return sensor.observe(i, scene, t, columns)
        for key, plan in p.items():
            initial[scene+'_'+key] = first(a, plan, acquire)
        print('first', scene, flush=True)
    sealed['initial'] = b.d.seal(out/'initial.npz', b.flat(initial))
    for scene in sensor.SCENARIOS:
        for tag in ROUTES:
            key = tag+'_two'
            for mode in ('prior', 'renew'):
                followup[scene+'_'+tag+'_'+mode] = follow(
                    start, a, pred, tag, p[key], initial[scene+'_'+key], mode == 'renew')
    sealed['followup'] = b.d.seal(out/'followup.npz', b.flat(followup))
    refs = {}
    for scene in sensor.SCENARIOS:
        def acquire(i, t, columns):
            return sensor.observe(i, scene, t, columns)
        for tag in ROUTES:
            for mode in MODES:
                trial = scene+'_'+tag+'_'+mode
                key = tag+'_'+('two' if mode in ('prior', 'renew') else mode)
                data = p[key], initial[scene+'_'+key], followup.get(trial)
                decisions[trial] = finish(start, *data, acquire)
                refs[trial] = data
        print('second', scene, flush=True)
    sealed['decisions'] = b.d.seal(out/'decisions.npz', b.flat(decisions))
    truth = b.reference(past)
    require(not ((truth['stopped'][..., 1:] < -b.EPS) & start['grant']).any(), 'initial grants')
    report = {tag+'_'+mode: {} for tag in ROUTES for mode in MODES}
    scores = {}
    for f, scene in enumerate(sensor.SCENARIOS):
        for key, row in report.items():
            k = scene+'_'+key
            row[scene], scores[k] = score(start, *refs[k], decisions[k], truth, f)
    sealed['scores'] = b.d.seal(out/'scores.npz', {**truth, **scores})
    sealed['summary'] = dump(out/'summary.json', dict(policies=report, delay=LAG, second=DUE, first_limit=limit))
    dump(out/'done.json', sealed)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
