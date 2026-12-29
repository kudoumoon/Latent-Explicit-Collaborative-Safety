"""E4.68-D. Replay C22-B depth, with an independent audit of moving witnesses.

Plans use only the departure scan and the C22-B clock and address pool. Predictions
are sealed before looking up cylinder identities, velocities or physical outcomes.
Only fresh and carry are candidate decisions. Extra rejections are risk diagnostics.
"""
import csv
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C22_segment import segment as seg
from wms.safemove import require
from wms.segment_certificate import select_boundary, sweep
from wms.spatial import Body, EPS

B1 = '068b3cdbbeba0aeddfe1a679b86fb92cdfe4471ebe4d2ed64a5ab8d0ce5a2b72'
SCENES = seg.timed.SCENARIOS
R = seg.timed.R
V = seg.b.V
CAMERA = seg.expiry.CAMERA
THETA = seg.b.THETA
MODES = ('spread16', 'near16', 'spread64', 'near64', 'all416')
EVENTS = ('missing', 'occluded', 'same', 'refuted')
ALARMS = ('old', 'keep', 'retire_local', 'retire_all', 'velocity')


def save_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def ranges(xy):
    return np.linalg.norm(xy-CAMERA, axis=1)


def coordinates(axis, xy):
    return xy @ axis, xy @ np.array([-axis[1], axis[0]])


def local_change(old_cols, old, cols, depth):
    """Only a longer unobstructed measurement on the very same ray contradicts it."""
    require(np.unique(old_cols).size == len(old) == len(old_cols)
            and np.unique(cols).size == len(cols) == len(depth)
            and np.all(np.isfinite(depth) & (depth > .05)), 'registered ranges')
    both, a, b = np.intersect1d(old_cols, cols, return_indices=True)
    event = np.full(len(old), 'missing', dtype='U8')
    delta = depth[b]-old[a]
    tol = seg.clearance.GUARD
    event[a] = np.where(delta > tol, 'refuted', np.where(delta < -tol, 'occluded', 'same'))
    require(np.sum(event != 'missing') == len(both), 'paired rays')
    return event


def forecast(axis, length, q, t, old, new):
    """Constant axial speed of the observed leading edge, without object identifiers.

    Use points in the lateral corridor that could reach the body by 1 s. The
    front point may change identity. A missing edge has no velocity estimate.
    """
    require(0. < t <= q <= .75, 'sample and decision clocks')
    x, y = coordinates(axis, old)
    u, v = coordinates(axis, new)
    before = np.flatnonzero((x > 0) & (abs(y) <= Body.radius+V))
    now = np.flatnonzero((u > 0) & (abs(v) <= Body.radius+V*(1.-t)))
    if not len(before) or not len(now):
        return None, None
    speed = np.clip((u[now].min()-x[before].min())/t, -V, V)
    cost = sweep(u[now]-speed*t, v[now], length-speed, 0., q, 1.)
    return float(speed), int(cost.min() < R)


def subsets(pool, angle):
    require(pool.shape == (416,) and len(np.unique(pool)) == 416
            and np.all((0 <= pool) & (pool < len(THETA))), 'address universe')
    theta = THETA[pool]
    near = np.argsort(abs(theta-angle), kind='stable')
    spread = seg.cover.complete(theta, [theta.argmin(), theta.argmax()], 64)
    return dict(spread16=spread[:16], near16=near[:16], spread64=spread,
                near64=near[:64], all416=np.arange(len(pool)))


def contracts(start, plan, old):
    """Authorize each suffix independently using the archived C22-B prefix."""
    from experiments.E4_67C22_segment import route
    init = start['initial']
    rows = np.argwhere(init == 'UNKNOWN')
    q_all = select_boundary(start['grant'], seg.TICKS, 'latest')
    require(init.shape == seg.SHAPE and len(rows) == 189
            and np.array_equal(rows, plan['rows'])
            and np.array_equal(plan['q'], np.where(init == 'UNKNOWN', q_all, -1.))
            and np.array_equal(plan['sampled'], np.where(init == 'UNKNOWN', q_all-.125, -1.))
            and plan['columns'].shape == (len(rows), 416), 'live prefix schedule')
    jobs = []
    for r, (i, side, j) in enumerate(rows):
        k = i, side, j
        q, t = plan['q'][k], plan['sampled'][k]
        require(0 < t < q <= .75 and start['grant'][k][seg.TICKS == q].item(), 'not earned')
        axis = start['axes'][i, side]
        length = seg.d.LENGTHS[j]
        cols = start['cols'][i]
        xyz = old[i]
        require(len(cols) == len(np.unique(cols)) == 416, 'departure quota')
        x, y = coordinates(axis, xyz[:, :2])
        fixed = sweep(x, y, length, 0., q, 1.)
        bound = sweep(x, y, length, V, q, 1.)
        require(bound.min() >= R, 'initial rejection missing')
        anchor = fixed.argmin()
        chosen = subsets(plan['columns'][r], THETA[cols[anchor]])
        active = route.propagate(tuple(axis), j, q, t, cols, xyz)
        needed = seg.necessary(j, q, t)
        require(not (active & ~needed).any(), 'invalid projection')
        info = dict(history=i, side=side, prefix=j, length=length, decision=q, acquired=t,
                    nearest_col=cols[anchor], nearest_depth=ranges(xyz[:, :2])[anchor],
                    arrival=np.clip(x[anchor]/length, q, 1.), old_margin=fixed.min()-R,
                    bound_margin=bound.min()-R, old_points=int((fixed < R).sum()),
                    needed=int(needed.sum()), reachable=int(active.sum()))
        jobs.append((info, axis, cols, xyz[:, :2], fixed < R, active, chosen))
    return jobs


def predict(job, cols, depth):
    """No simulator or branch input and no access to unselected depths."""
    info, axis, old_cols, old, hits, active, _ = job
    q, t, j, length = (info[k] for k in ('decision', 'acquired', 'prefix', 'length'))
    event = local_change(old_cols, ranges(old), cols, depth)
    xy = CAMERA + depth[:, None]*np.column_stack((np.sin(THETA[cols]), np.cos(THETA[cols])))
    xyz = np.column_stack((xy, np.ones(len(xy))))  # horizontal row inside the vertical capsule
    left = seg.possible(tuple(axis), cols, xyz)
    remaining = int((left & seg.necessary(j, q, t)).sum())
    carried = int((left & active).sum())
    x, y = coordinates(axis, xy)
    fresh_margin = sweep(x, y, length, V, q, 1.).min()-V*t-R
    hit = fresh_margin < 0.
    require(remaining >= carried and not (hit and not carried), 'opposed certificates')
    fresh = 'REJECT' if hit else 'UNKNOWN' if remaining else 'PASS'
    carry = 'REJECT' if hit else 'UNKNOWN' if carried else 'PASS'
    latest = sweep(x, y, length, 0., q, 1.).min() < R
    speed, alarm = forecast(axis, length, q, t, old, xy)
    counts = {e: int(np.sum(hits & (event == e))) for e in EVENTS}
    require(sum(counts.values()) == info['old_points'], 'account for every old witness')
    status = event[old_cols == info['nearest_col']].item()
    return dict(**info, cost=len(cols), nearest_event=status, **counts,
                fresh_margin=fresh_margin, left=remaining, left_carry=carried,
                fresh=fresh, carry=carry, old=int(hits.any()), keep=int(latest or hits.any()),
                retire_local=int(latest or (hits & (event != 'refuted')).any()),
                retire_all=int(latest), speed=speed, velocity=alarm)


def track(xy, velocity, body, arrival, q):
    """Offline rigid translation of one particular observed material point."""
    relative = velocity-body
    closest = np.clip(-(xy @ relative)/(relative @ relative), q, 1.)
    at = np.linalg.norm(xy+arrival*relative)
    best = np.linalg.norm(xy+closest*relative)
    return int(at < Body.radius-EPS), int(best < Body.radius-EPS)


def audit(row, xy, scene):
    """Only the evaluator sees the original cylinder or its realized velocity."""
    from experiments.E4_67C22_segment import sensor
    i, s, j = (int(row[k]) for k in ('history', 'side', 'prefix'))
    world, velocity, body = sensor._action(i, scene, s, j)
    match = np.abs(np.linalg.norm(xy-world.centers, axis=1)-world.radii) <= seg.timed.ERR
    require(match.sum() == 1, 'ambiguous old surface identity')
    return track(xy, velocity[match][0], body, row['arrival'], row['decision'])


def labels(gaps):
    return np.where(gaps < -EPS, 'PENETRATION', np.where(gaps > EPS, 'FREE', 'CONTACT'))


def table(y, state):
    require(y.shape == state.shape and np.isin(y, seg.d.Y).all()
            and np.isin(state, seg.d.OUTCOMES).all(), 'decision support')
    return {a+'_'+b: int(np.sum((y == a) & (state == b)))
            for a in seg.d.Y for b in seg.d.OUTCOMES}


def summarize(rows, start, truth, f):
    y = labels(truth['gap'][f])
    initial = start['initial']
    pending = initial == 'UNKNOWN'
    require(np.array_equal(np.argwhere(pending),
                           [[r[k] for k in ('history', 'side', 'prefix')] for r in rows]),
            'candidate identity')
    fresh, carry = initial.copy(), initial.copy()
    for key, state in [('fresh', fresh), ('carry', carry)]:
        state[pending] = [r[key] for r in rows]
        require(not (((state == 'PASS') & (y == 'PENETRATION')) |
                     ((state == 'REJECT') & (y != 'PENETRATION'))).any(), 'invalid certificate')
    require(not ((fresh != 'UNKNOWN') & (carry != fresh)).any(), 'lost fresh certificate')
    gain = (fresh == 'UNKNOWN') & (carry == 'PASS')
    result = dict(initial=table(y, initial), fresh=table(y, fresh), carry=table(y, carry),
                  gained=int(gain.sum()), gained_by_layout=gain.reshape(12, -1).sum(1).tolist(),
                  start_columns=648*416, extra_columns=sum(r['cost'] for r in rows))
    for key, state in [('fresh', fresh), ('carry', carry)]:
        q = np.array([r['decision'] for r in rows])
        stopped = truth['stopped'][f][pending][np.arange(len(q)), np.searchsorted(seg.TICKS, q)+1]
        gap = np.where(state[pending] == 'PASS', truth['gap'][f][pending], stopped)
        require((gap >= -EPS).all(), 'unsafe continuation or stop')
        result[key+'_review_min_gap'] = float(gap.min())
    risky = y[pending] == 'PENETRATION'
    alarms = {}
    for name in ALARMS:
        alert = np.array([v[name] == 1 for v in rows])
        absent = np.array([v[name] is None for v in rows])
        changed = carry.copy()
        changed[pending] = np.where(alert & (carry[pending] == 'UNKNOWN'), 'REJECT', carry[pending])
        alarms[name] = dict(correct=int((alert & risky).sum()), false=int((alert & ~risky).sum()),
                            missed=int((~alert & risky).sum()), unavailable=int(absent.sum()),
                            unavailable_danger=int((absent & risky).sum()),
                            hypothetical=table(y, changed))
    evidence = {}
    for e in EVENTS:
        selected = [r for r in rows if r['old'] and r['nearest_event'] == e]
        evidence[e] = dict(n=len(selected), at=sum(r['at'] for r in selected),
                           suffix=sum(r['suffix'] for r in selected),
                           danger=sum(r['truth'] == 'PENETRATION' for r in selected),
                           fresh_block=sum(r['fresh'] == 'REJECT' for r in selected),
                           total_points=sum(r[e] for r in rows))
    return dict(**result, alarms=alarms, old_anchor=evidence)


def ambiguity(depth, danger):
    """One candidate per column. Compare only rows sharing the same history and plan."""
    require(depth.ndim == 3 and danger.shape == depth.shape[:2]
            and np.isfinite(depth).all(), 'paired observations')
    same = np.all(depth[:, None] == depth[None, :], axis=-1)
    different = danger[:, None] != danger[None, :]
    return np.any(same & different, axis=1)


def score(out, folder, start, plan, jobs, predictions, readings, files):
    truth = seg.replay.load(folder, B1, 'scores', ('gap', 'stopped'))
    original = seg.replay.load(folder, B1, 'decisions', ('live__state',))['live__state']
    pending = start['initial'] == 'UNKNOWN'
    require(truth['gap'].shape == seg.RESULT and np.isfinite(truth['gap']).all()
            and np.isfinite(truth['stopped']).all(), 'physical reference')
    flip = (truth['gap'] < -EPS).any(0) & ~(truth['gap'] < -EPS).all(0)
    report = dict(histories=108, actions=648, reviewed=len(jobs), prefix_flips=int(flip.sum()),
                  pending_flips=int(flip[pending].sum()), scenes={})
    ambiguous = {}
    for mode in MODES:
        selected = np.stack([job[-1][mode] for job in jobs])
        purchased = np.take_along_axis(readings, selected[None], axis=-1)
        ambiguous[mode] = ambiguity(purchased, truth['gap'][:, pending] < -EPS)
    report['indistinguishable_flips'] = {m: int(a.any(0).sum()) for m, a in ambiguous.items()}
    scored, all_rows = [], []
    for f, scene in enumerate(SCENES):
        y = labels(truth['gap'][f])
        for i, s, j in np.ndindex(seg.SHAPE):
            k = i, s, j
            all_rows.append(dict(scene=scene, history=i, side=s, prefix=j, initial=start['initial'][k],
                                 v3=start['v3'][k], c17=start['c17'][k], flip=int(flip[k]),
                                 gap=truth['gap'][f][k], truth=y[k]))
        trace = []
        for info, _, old_cols, old, *_ in jobs:
            if info['old_points']:
                xy = old[old_cols == info['nearest_col']][0]
                trace.append(audit(info, xy, scene))
            else:
                trace.append((None, None))
        info = dict(v3=table(y, start['v3']), c17=table(y, start['c17']))
        for mode in MODES:
            cases = predictions[f, mode]
            if mode == 'all416':
                require(np.array_equal([r['fresh'] for r in cases], original[f][pending]),
                        'C22-B full replication')
            data = []
            for r, (at, suffix), k, clash in zip(cases, trace, plan['rows'],
                                                 ambiguous[mode][f], strict=True):
                outcome = y[tuple(k)]
                require(not suffix or outcome == 'PENETRATION', 'point exceeds physical truth')
                require(not clash or r['carry'] == 'UNKNOWN', 'decision on identical inputs')
                data.append(dict(**r, truth=outcome, at=at, suffix=suffix,
                                 ambiguous=int(clash)))
            info[mode] = summarize(data, start, truth, f)
            scored.extend(data)
        report['scenes'][scene] = info
    files['actions.csv'] = save_csv(out/'actions.csv', all_rows)
    files['reviews.csv'] = save_csv(out/'reviews.csv', scored)
    return report


def main(out, folder, fresh):
    start = seg.replay.load(folder, B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    recorded = seg.replay.load(folder, B1, 'requests', ['live__'+k for k in fields])
    plan = {k: recorded['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'old axes')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    jobs = contracts(start, plan, old)
    requests = {mode: np.stack([pool[job[-1][mode]]
                               for pool, job in zip(plan['columns'], jobs, strict=True)])
                for mode in MODES}
    files = {'requests.npz': seg.d.seal(out/'requests.npz', requests)}
    readings = seg.replay.load(folder, B1, 'decisions', ('live__depth',))['live__depth']
    require(readings.shape == (len(SCENES), len(jobs), 416), 'motion depth bank')
    predictions = {}
    for f, scene in enumerate(SCENES):
        for mode in MODES:
            records = []
            for r, job in enumerate(jobs):
                reply = readings[f, r, job[-1][mode]]
                row = predict(job, requests[mode][r], reply)
                records.append(dict(scene=scene, mode=mode, **row))
            predictions[f, mode] = records
    files['predictions.csv'] = save_csv(out/'predictions.csv',
                                        [r for rows in predictions.values() for r in rows])
    start.update(seg.replay.load(folder, B1, 'start', ('v3', 'c17')))
    report = score(out, folder, start, plan, jobs, predictions, readings, files)
    files['summary.json'] = dump(out/'summary.json', report)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), files=files,
                                                parents=[B1, seg.b.NEW])), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
