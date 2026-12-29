"""C22-B. A physical certificate buys time for one in-motion depth query."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.segment_certificate import brake_bound, live_cells, resolve, select_boundary, sweep
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import clearance, timed
from experiments.E4_67C19_validity import expiry, value
from experiments.E4_67C21_review import cover, dynamic as b

D2 = '1437c44eed4ae95dc06380168731588d38cb2265095b5721e1882527e08d5cea'
TICKS = np.arange(2, 7)/8.
SHAPE = (108, 2, 3)
RESULT = (3,)+SHAPE
# One physical action per independent rollout. No reuse across realized futures.
ORDER = np.argsort(b.THETA, kind='stable')


@lru_cache(None)
def stopping_masks(j):
    x, y = expiry.masks()[:2]
    return np.array([brake_bound(x, y, d.LENGTHS[j], q, b.V) <= expiry.FREE for q in TICKS])


def possible(axis, cols, xyz):
    offset = xyz[:, :2]-expiry.CAMERA
    require(np.max(abs(np.arctan2(offset[:, 0], offset[:, 1])-b.THETA[cols])) < 1.e-12
            and np.max(abs(xyz[:, 2]-1.)) < Body.half, 'calibration')
    ranges = np.zeros(b.WIDTH)
    ranges[cols] = np.linalg.norm(offset, axis=1)-clearance.GUARD
    return b.incidence(axis).possible(ranges)


def baseline(scored, fresh, past, plans):
    a = replay.load(scored, value.SCORED, 'observed', ('axes', 'ids'))
    pred = replay.load(scored, value.SCORED, 'requests')
    coarse = replay.load(past, cover.B_PIN, 'requests', ('coarse',))['coarse']
    cols = replay.load(plans, D2, 'requests', ('t1_cover_416',))['t1_cover_416']
    require(cols.shape == (108, 416) and (np.diff(np.sort(cols), axis=1) > 0).all(), 'initial cost')
    old = replay.load(fresh, b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(old['axes'], a['axes']), 'sensor axes')
    grant = np.empty(SHAPE+(len(TICKS),), bool)
    initial = np.empty(SHAPE, dtype='U7')
    for i, pixels in enumerate(cols):
        sample = old['wide'][i, pixels]
        for s, axis in enumerate(a['axes'][i]):
            left = possible(tuple(axis), pixels, sample)
            block = (b.hit(axis, sample)[0] > 0) | (coarse[i, s] > b.AGE)
            clear = expiry.masks()[2][:, -1][:, left].min(1) > 0
            require(not (clear & block).any(), 'initial conflict')
            initial[i, s] = np.where(block, 'REJECT', np.where(clear, 'PASS', 'UNKNOWN'))
            for j in range(3):
                grant[i, s, j] = ~stopping_masks(j)[:, left].any(1)
    original = replay.load(plans, D2, 'decisions', ('fresh__t1_cover_416', 'fresh__u832_0'))
    require(np.array_equal(initial, original['fresh__t1_cover_416'])
            and np.array_equal(initial, original['fresh__u832_0']), 'C21 agreement')
    frozen = replay.load(past, cover.B_PIN, 'decisions', ('v3', 'c17'))
    return a, pred, old['wide'], dict(initial=initial, coarse=coarse, grant=grant,
                                      cols=cols, axes=a['axes'], **frozen)


@lru_cache(None)
def necessary(j, q, t):
    return live_cells(*expiry.masks()[:2], d.LENGTHS[j], expiry.FREE, b.V, t, q)


@lru_cache(None)
def ideal(axis, j, q, t):
    left, missing = cover.endpoints(b.incidence(axis), necessary(j, q, t), ORDER)
    return ORDER[cover.stab(left)], missing


@lru_cache(None)
def ordinary(axis, j, q, t, n):
    core, _ = ideal(axis, j, q, t)
    require(len(core) <= n, 'ideal count exceeds quota')
    return cover.complete(b.THETA, core, n)


def verify(axis, j, q, t, cols, xyz, active=None):
    require(0 <= t <= q <= .75 and len(np.unique(cols)) == len(cols), 'causal query')
    x = xyz[:, :2] @ axis
    cross = xyz[:, :2] @ np.array([-axis[1], axis[0]])
    mask = necessary(j, q, t)
    if active is not None:
        active = np.unpackbits(active, count=len(mask)).astype(bool)
        require(not (active & ~mask).any(), 'irrelevant coverage cell')
        mask = active
    miss = int((possible(axis, cols, xyz) & mask).sum())
    dist = sweep(x, cross, d.LENGTHS[j], b.V, q, 1.) - b.V*t
    hit = dist.min() < timed.R
    require(not (hit and not miss), 'opposed suffix proof')
    proof = 'REJECT' if hit else 'UNKNOWN' if miss else 'PASS'
    return proof, (miss, cols[dist.argmin()], dist.min()-timed.R)


def schedule(start, mode, lag, reread=False, uniform=False):
    brake = select_boundary(start['grant'], TICKS, mode)
    q = np.where(start['initial'] == 'UNKNOWN', brake, -1.)
    sampled = np.where(q >= 0., 0. if reread else q-lag, -1.)
    rows = np.argwhere(q >= 0)
    columns = np.empty((len(rows), 416), int)
    need = np.empty((len(rows), 2), int)
    for r, (i, s, j) in enumerate(rows):
        k = i, s, j
        axis = tuple(start['axes'][i, s])
        # Reread is allowed to inspect different columns in a stored start frame.
        # Plan the identical columns as the paired fresh acquisition.
        t = q[k]-lag
        require(t >= 0., 'observation predates departure')
        core, missing = ideal(axis, j, q[k], t)
        need[r] = len(core), missing
        columns[r] = np.arange(0, 832, 2) if uniform else ordinary(axis, j, q[k], t, 416)
    return dict(q=q, sampled=sampled, columns=columns, rows=rows, need=need)


def schemes(start):
    configs = dict(live=('latest', .125), early=('earliest', .125), instant=('latest', 0.),
                   slow=('latest', .25), old=('latest', .125, True),
                   uniform=('latest', .125, False, True))
    configs.update({f'fixed_{int(q*8)}': (q, .125) for q in TICKS})
    return {name: schedule(start, *args) for name, args in configs.items()}


def execute(start, requests, acquire):
    # acquire hides the simulator and branch from the policy.
    rows, cols = requests['rows'], requests['columns']
    require(np.array_equal(rows, np.argwhere(requests['q'] >= 0.))
            and cols.shape[0] == len(rows) and 0 < cols.shape[1] <= 416
            and ((0 <= cols) & (cols < 832)).all() and (np.diff(np.sort(cols), axis=1) > 0).all(),
            'request identity or budget')
    state = start['initial'].copy()
    end = np.where(state == 'PASS', 1., -1.)
    distances = np.empty(cols.shape)
    proof = np.empty((len(rows), 3))
    for r, (i, s, j) in enumerate(rows):
        k = i, s, j
        q, t = requests['q'][k], requests['sampled'][k]
        require(start['grant'][k][TICKS == q].item() and state[k] == 'UNKNOWN', 'unearned prefix')
        xyz = acquire(i, t, cols[r])
        distances[r] = np.linalg.norm(xyz[:, :2]-expiry.CAMERA, axis=1)
        active = requests['reachable'][r] if 'reachable' in requests else None
        status, proof[r] = verify(tuple(start['axes'][i, s]), j, q, t, cols[r], xyz, active)
        state[k], end[k] = resolve(state[k], q, status)
    return dict(state=state, end=end, depth=distances, evidence=proof)


def run(start, requests, old):
    from . import sensor
    require(tuple(d.LENGTHS) == tuple(sensor.LENGTHS) and timed.SCENARIOS == sensor.SCENARIOS
            and sensor.BRAKE == .25 and np.array_equal(b.THETA, sensor.THETA), 'clock model')
    for i in range(108):
        require(np.array_equal(sensor.axes(i), start['axes'][i]), 'axes')
        for scene in sensor.SCENARIOS:
            require(np.allclose(sensor.observe(i, scene, 0.), old[i], atol=1.e-10, rtol=0.),
                    'same pre-action input')
    result = {}
    for name, request in requests.items():
        cases = []
        for scene in sensor.SCENARIOS:
            def acquire(i, t, columns):
                if t == 0.:
                    return old[i, columns]
                return sensor.observe(i, scene, t, columns)
            cases.append(execute(start, request, acquire))
        result[name] = {k: np.stack([case[k] for case in cases]) for k in cases[0]}
        print(name, len(request['rows']), flush=True)
    return result

def reference(past):
    from . import sensor
    gap, last, stopped = np.empty(RESULT), np.empty(RESULT), np.empty(RESULT+(len(TICKS)+1,))
    prior = replay.load(past, cover.B_PIN, 'scores', ('gaps',))['gaps'].reshape(108, 3, 2, 3)
    for k in np.ndindex(RESULT):
        f, i, s, j = k
        args = (i, timed.SCENARIOS[f], s, j)
        gap[k] = sensor.gap(*args)
        last[k] = sensor.last_stop(*args)
        stopped[k] = [sensor.gap(*args, t) for t in [-1., *TICKS]]
        if 0. <= last[k] < .75:
            require(abs(sensor.gap(*args, last[k])+EPS) < 1.e-10, 'continuous last stop')
        require(np.all((stopped[k][1:] >= -EPS-1.e-10) | (TICKS > last[k]))
                and np.all((stopped[k][1:] < -EPS+1.e-10) | (TICKS <= last[k])),
                'discrete last stop')
    require(np.max(abs(gap-prior.swapaxes(0, 1))) < 1.e-10, 'C21 truth mismatch')
    return dict(gap=gap, last=last, stopped=stopped)


def summary(start, request, outcome, truth):
    gap, last = truth['gap'], truth['last']
    full = outcome['end'] == 1.
    stop = (outcome['end'] >= 0.) & ~full
    status = outcome['state']
    require(np.array_equal(full, status == 'PASS') and
            np.isin(outcome['end'], [-1., 1., *TICKS]).all(), 'registered executions')
    t_index = np.searchsorted(TICKS, outcome['end'])+1
    chosen = np.where(stop, t_index, 0)
    halted = np.take_along_axis(truth['stopped'], chosen[..., None], -1)[..., 0]
    executed = np.where(full, gap, halted)
    risky = gap < -EPS
    contact = np.abs(gap) <= EPS
    y = np.where(risky, 'PENETRATION', np.where(contact, 'CONTACT', 'FREE'))
    receipts = request['q']
    touched = receipts >= 0.
    require(not ((status == 'REJECT') & ~risky).any() and not (full & risky).any()
            and not (executed < -EPS).any(), 'false certificate or unsafe stop')
    require(not (stop & (outcome['end'] > last+1.e-10)).any(), 'stop too late')
    ratio = np.where(full, 1., np.where(stop, outcome['end']+.125, 0.))
    report = {}
    for f, scene in enumerate(timed.SCENARIOS):
        table = clearance.metrics(y[f], start['initial'], status[f])['table']
        values = dict(reviewed=touched, new_pass=touched & full[f],
                      new_reject=touched & (status[f] == 'REJECT'),
                      stop_unknown=stop[f] & (status[f] == 'UNKNOWN'),
                      unstarted_unknown=(status[f] == 'UNKNOWN') & ~touched,
                      unsafe_actual=executed[f] < -EPS, normal_stopped=stop[f] & ~risky[f],
                      risk_stopped=stop[f] & risky[f],
                      contact_stopped=stop[f] & contact[f],
                      safe_unstarted=(outcome['end'][f] < 0.) & ~risky[f],
                      risk_unstarted=(outcome['end'][f] < 0.) & risky[f],
                      no_physical_brake=(last[f] < 0.) & risky[f],
                      dangerous_due=touched & risky[f] & (receipts <= last[f]+1.e-10))
        counts = {k: int(v.sum()) for k, v in values.items()}
        slacks = last[f][stop[f]]-receipts[stop[f]]
        report[scene] = dict(table=table, counts=counts, fraction=float(ratio[f].mean()),
                             metres=float((ratio[f]*d.LENGTHS).sum()),
                             actual_min_gap=float(executed[f].min()),
                             least_stop_slack=float(slacks.min()) if slacks.size else None,
                             by_family=[[int(v.reshape(3, -1)[family].sum()) for v in
                                         (values['new_reject'], values['new_pass'])]
                                        for family in range(3)])
    return dict(columns=416*648+len(request['rows'])*request['columns'].shape[1],
                q_counts={str(t): int((receipts == t).sum()) for t in TICKS},
                branches=report), dict(actual=executed, ratio=ratio)


def flat(groups):
    return {name+'__'+k: v for name, group in groups.items() for k, v in group.items()}


def benchmark(start, truth):
    gap = truth['gap']
    y = np.where(gap < -EPS, 'PENETRATION', np.where(gap > EPS, 'FREE', 'CONTACT'))
    return {tag: {scene: clearance.metrics(y[f], start['initial'], start[tag])['table']
                  for f, scene in enumerate(timed.SCENARIOS)} for tag in ('v3', 'c17', 'initial')}


def experiment(out, scored, fresh, past, plans, planner=None):
    a, pred, old, start = baseline(scored, fresh, past, plans)
    visible = np.take_along_axis(old, start['cols'][..., None], axis=1)
    public = {k: start[k] for k in ('initial', 'grant', 'cols', 'axes', 'coarse')}
    requests = schemes(start) if planner is None else planner(public, a, pred, visible)
    seals = dict(parents=[value.SCORED, b.NEW, cover.B_PIN, D2],
                 start=d.seal(out/'start.npz', start), requests=d.seal(out/'requests.npz', flat(requests)))
    decisions = run(start, requests, old)
    seals['decisions'] = d.seal(out/'decisions.npz', flat(decisions))
    truth = reference(past)
    require(not ((truth['stopped'][..., 1:] < -EPS) & start['grant']).any()
            and not ((TICKS > truth['last'][..., None]+1.e-10) & start['grant']).any(),
            'unrealized brake certificate')
    scores, metrics = {}, {}
    for name, result in decisions.items():
        metrics[name], scores[name] = summary(start, requests[name], result, truth)
    seals['scores'] = d.seal(out/'scores.npz', {**flat(scores), **truth})
    report = dict(histories=108, candidates=648, start_columns=416, one_shot_columns=832,
                  baseline=benchmark(start, truth), policies=metrics)
    dump(out/'done.json', dict(**seals, summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    experiment(*map(Path, sys.argv[1:]))
