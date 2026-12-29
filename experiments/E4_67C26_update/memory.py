"""C26. V3 replay, then one measured record per independent C5 review.

C5's change ends before frame 8. The reviewed point is from frame 8, never
retimestamped as frame 12. No command is executed after the 13 logged poses.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_59_recheck.physical import K
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from wms.cover import LIMIT
from wms.directed import DirectedMemory
from wms.safemove import require
from wms.spatial import (Body, EPS, HEADER, Observation, SURF, _key, _target_cells,
                         distances)

PIN = '82d7adef13d8eb5103a5071d4446cc21a994e75d9db2553988b3ffb7cc17fe61'
READERS = ('early', 'roll', 'geo', 'geometry', 'C16_RGB', 'fixed')
ARMS = READERS + ('early_deepest', 'early_current')
MAX = max(d.LENGTHS)
SEGMENTS = 4
# SURF.pixel for high-resolution points is the row-major pixel plus 4800.
HIGH = 80*60


def history(depth, poses):
    """Replay the exact C5 frame clock. Only actual camera motion is committed."""
    require(depth.shape == (13, 60, 80) and poses.shape == (13, 4, 4)
            and np.isfinite(depth).all() and (depth > 0).all(), 'C5 input')
    mem = DirectedMemory('pose')
    events = []
    for tick, pose in enumerate(poses):
        if tick:
            executed = poses[tick-1:tick+1, :3, 3]
            mem.commit(str(tick), executed)
            u = executed[1]-executed[0]
        else:
            u = -pose[:3, 2]
        obs = Observation(tick, float(tick), depth[tick], np.ones((60, 80), bool),
                          K, pose, 1., 0., 'analytic-z-59', True)
        event = mem.update(obs, u/np.linalg.norm(u))
        snap = mem.snapshot()
        require(not snap.reason and snap.tick == tick and
                HEADER + snap.surface.nbytes + len(mem._data) == event['payload'] <= LIMIT,
                'V3 packed state')
        event.pop('update_ns')
        event.update(surface_written=int((snap.surface['t'] == tick).sum()),
                     free_written=int((snap.free['t'] == tick).sum()))
        events.append(event)
    return snap, events


def evidence(snap, path):
    """Segment-local coverage and exact marginal losses on the frozen snapshot.

    The target lattice is a sampled V3 criterion. Free records are unique by
    cell, so every covered target has one provider. Segment ends overlap.
    """
    a, b = path
    paths = [path] + [np.array([a+(b-a)*j/SEGMENTS, a+(b-a)*(j+1)/SEGMENTS])
                      for j in range(SEGMENTS)]
    free = snap.free
    keys = _key(free['cell'])
    order = keys.argsort()
    require(len(keys) and (np.diff(keys[order]) > 0).all(), 'duplicate or empty V3 free')
    result = []
    for line in paths:
        gap = distances(snap.surface['p'], line, Body.half)-Body.radius
        strict = np.flatnonzero(gap < -EPS)
        required = _key(_target_cells(line, Body(), snap.config.step))
        pos = order[np.searchsorted(keys[order], required).clip(max=len(keys)-1)]
        ids = pos[keys[pos] == required]
        result.append(dict(required=len(required), missing=len(required)-len(ids),
                           strict=strict.tolist(), free=ids.tolist(),
                           sole_surface=int(strict[0]) if len(strict) == 1 else None,
                           expired_free=int((snap.tick-free['t'][ids] > snap.config.ttl).sum()),
                           expired_strict=int((snap.tick-snap.surface['t'][strict] > snap.config.ttl).sum()),
                           prior_free=int((free['t'][ids] < snap.tick).sum()),
                           prior_strict=int((snap.surface['t'][strict] < snap.tick).sum())))
    return result


def review(old, fresh, pose, tile):
    """Only a newly paid tile is unprojected. No new free cells are inferred."""
    require(0 <= tile < 390 and old.shape == fresh.shape == (480, 832), 'C5 tile')
    y, x = divmod(tile, 26)
    v, u = np.indices((32, 32)).reshape(2, -1)
    v, u = v+32*y, u+32*x
    past, now = old[v, u].astype(float), fresh[v, u].astype(float)
    require(np.isfinite([past, now]).all() and min(past.min(), now.min()) > 0,
            'invalid C5 measurement')
    points = np.empty(1024, SURF)
    points['p'] = d.unproject(u, v, now, pose)
    points['t'], points['pixel'], points['error'] = 8, HIGH+v*832+u, 0.
    return points, d.unproject(u, v, past, pose), now-past


def first_entry(points, axis):
    """Infimum of horizontal distance before each point becomes a strict witness."""
    along = points[:, :2] @ axis
    cross = points[:, 0]*axis[1]-points[:, 1]*axis[0]
    height = np.maximum(abs(points[:, 2]-1.)-Body.half, 0.)
    square = (Body.radius-EPS)**2 - cross**2 - height**2
    span = np.sqrt(np.maximum(0., square))
    return np.where((square > 0) & (along+span > 0),
                    np.maximum(0., along-span), np.inf)


def compare_segments(past, current, delta, axis, length):
    """The old ray losing support does not demonstrate free space elsewhere."""
    start, end = d.path(axis, length)
    result = []
    for j in range(SEGMENTS):
        path = np.array([start+(end-start)*k/SEGMENTS for k in (j, j+1)])
        old = distances(past, path, Body.half)-Body.radius < -EPS
        now = distances(current, path, Body.half)-Body.radius < -EPS
        result.append(dict(old=int(old.sum()), fresh=int(now.sum()),
                           contradicted=int((old & (delta > EPS)).sum()),
                           occluded=int((old & (delta < -EPS)).sum()),
                           within_tolerance=int((old & (abs(delta) <= EPS)).sum())))
    return result


def retain(snap, points, axis, length, rule):
    """Choose one record before learning any replacement request.

    All actions here start at (0,0,1) and have range <= MAX. A removed point
    outside the reachable volume cannot be a contact or penetration witness.
    """
    require(tuple(snap.origin) == (0., 0., 1.) and rule in ('entry', 'deepest', 'current')
            and length in d.LENGTHS and np.isclose(axis @ axis, 1.), 'C5 action')
    p = points['p']
    direct = distances(p, d.path(axis, length), Body.half)-Body.radius
    candidates = np.flatnonzero(d.support(p, axis, MAX if rule != 'current' else length))
    if not len(candidates):
        return snap, None, None
    if rule == 'deepest':
        best = candidates[direct[candidates].argmin()]
    else:
        best = candidates[first_entry(p[candidates], axis).argmin()]
    # Horizontal distance alone supplies a conservative lower bound.
    radius = np.linalg.norm(snap.surface['p'][:, :2], axis=1)
    victim = int(radius.argmax())
    if radius[victim] <= MAX+Body.radius+EPS:
        return snap, None, 'no_unreachable_victim'
    records = snap.surface.copy()
    records[victim] = points[best]
    records.flags.writeable = False
    return replace(snap, surface=records), victim, None


def receipts(folder):
    meta = check(folder, PIN)
    require(meta['inputs']['sources'] == {k: list(v) for k, v in d.RUNS.items()}
            and digest(folder/'decisions.npz') == meta['decisions'], 'C25 receipt')
    with np.load(folder/'decisions.npz', allow_pickle=False) as f:
        rows = {m: (f[m+'_position'][0], f[m+'_points'][0]) for m in READERS}
    for pos, count in rows.values():
        require(pos.shape == count.shape == (d.N, 2, 3)
                and np.array_equal(pos < 0, count < 0)
                and pos.min() >= -1 and pos.max() < 9
                and count.min() >= -1 and count.max() <= 1024, 'C25 query receipt')
    return rows, meta


def trace(snap, events, axes, expected):
    """All IDs in candidate lists refer to the decoded terminal snapshot only."""
    base = np.empty((2, 3), '<U7')
    reports = []
    for s, j in np.ndindex((2, 3)):
        length = d.LENGTHS[j]
        line = d.path(axes[s], length)
        q = snap.query(f'{s}-{length}', line)
        ref = expected[s][j]
        for key in ('decision', 'required', 'missing', 'physical', 'source'):
            require(q[key] == ref[key], 'V3 reconstruction drift '+key)
        require(abs(q['gap']-ref['gap']) <= 1e-12, 'V3 gap drift')
        base[s, j] = q['decision']
        full, *segments = evidence(snap, line)
        require((full['missing'], full['required']) == (q['missing'], q['required'])
                and bool(full['strict']) == (q['decision'] == 'REJECT'), 'coverage drift')
        reports.append(dict(side=s, length=length, decision=q['decision'],
                            full=full, segments=segments))
    return base, dict(events=events, candidates=reports,
                      surface=snap.surface.tolist(), free=snap.free.tolist())


def trials(i, snap, obs, cam, base, readers, panel):
    """Counterfactual branches start from the same immutable V3 state."""
    ids = np.stack([d.slate(idx) for idx in obs['loc']])
    pose = cam['camera_cv'][8]
    require(np.array_equal(pose, cam['camera_cv'][4]) and np.array_equal(cam['K_rgb'], d.K)
            and np.array_equal(cam['t_s'], np.arange(13)/24), 'registration')
    fresh = None
    rows = []
    before = snap.digest()
    for arm in ARMS:
        source = arm.split('_', 1)[0] if arm.startswith('early_') else arm
        rule = arm[6:] if arm.startswith('early_') else 'entry'
        for s, j in np.ndindex((2, 3)):
            length, axis = d.LENGTHS[j], obs['axes'][s]
            pos, expected = (int(a[i, s, j]) for a in readers[source])
            require((pos >= 0) == (base[s, j] != 'REJECT'), 'wrong purchase')
            row = dict(arm=arm, side=s, request=j, tile=None, written=None, victim=None,
                       blocked=None, after=base[s].tolist(), proof=None)
            if pos >= 0:
                if fresh is None:
                    fresh = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
                tile = int(ids[s, pos])
                paid, past, delta = review(obs['old'], fresh, pose, tile)
                old = d.support(past, axis, length)
                updated, victim, reason = retain(snap, paid, axis, length, rule)
                require(updated.surface.nbytes == snap.surface.nbytes
                        and updated.free is snap.free, 'payload drift')
                # The alternative requests and paid-tile audit run only after retention.
                proof, after = [], []
                for l in d.LENGTHS:
                    proof.append(int(d.support(paid['p'], axis, l).sum()))
                    after.append(updated.query('read_only', d.path(axis, l))['decision'])
                require(proof[j] == expected, 'paid point count drift')
                row.update(tile=tile, victim=victim, blocked=reason, after=after,
                           segments=compare_segments(past, paid['p'], delta, axis, length),
                           proof=proof, old=int(old.sum()), farther=int((old & (delta > EPS)).sum()),
                           nearer=int((old & (delta < -EPS)).sum()))
                if victim is not None:
                    r = updated.surface[victim]
                    row['written'] = [r['p'].tolist(), int(r['t']), int(r['pixel'])]
            rows.append(row)
    require(snap.digest() == before, 'candidate mutated V3')
    return rows


def score(base, truth, rows):
    """Evaluate all ordered same-side request pairs. Never pool their purchases."""
    result = dict(V3=d.counts(truth, base, base))
    for arm in ARMS:
        by_history = [[r for r in history if r['arm'] == arm] for history in rows]
        records = [r for group in by_history for r in group]
        after = np.array([r['after'] for r in records]).reshape(d.N, 2, 3, 3)
        proof = np.array([r['proof'] if r['proof'] is not None else [-1]*3
                          for r in records]).reshape(after.shape)
        item = dict(reads=sum(r['tile'] is not None for r in records),
                    written=sum(r['written'] is not None for r in records),
                    blocked=sum(r['blocked'] is not None for r in records),
                    old_refuted=sum(r.get('old', 0) > 0 and r['old'] == r['farther']
                                    and not r['proof'][r['request']] for r in records),
                    requests=d.counts(truth, base, after.diagonal(axis1=2, axis2=3)),
                    ordered={})
        for j, k in np.ndindex((3, 3)):
            b, y, a = base[:, :, k], truth[:, :, k], after[:, :, j, k]
            changed = (b == 'PASS') & (a == 'REJECT')
            available = (b == 'PASS') & (proof[:, :, j, k] > 0)
            require(not (changed & ~available).any(), 'unsupported rejection')
            item['ordered'][str(j)+'_'+str(k)] = dict(
                **d.counts(y, b, a), unique_new=int(changed.sum()),
                purchase=int((proof[:, :, j, k] >= 0).sum()),
                lost_paid_proof=int((available & ~changed).sum()),
                affected=np.argwhere(changed).tolist(),
                still_missed=np.argwhere((y == 'PENETRATION') & (a == 'PASS')).tolist())
        result[arm] = item
    return result


def main(out, root, chosen):
    readers, meta = receipts(chosen)
    panel = d.Archive(root, 'panel')
    frozen = json.loads(d.Archive(root, 'geo').read('features.json'))
    require(len(frozen) == d.N, 'C5 count')
    aggregate, bases, rows, ids = {}, [], [], []
    with (out/'history.jsonl').open('x') as log:
        for i in range(d.N):
            name = f'{i:03d}.npz'
            cam = panel.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
            obs = panel.numeric(name, ('dep', 'old', 'axes', 'loc'))
            poses = cam['camera_cv'] @ np.diag([1., -1., -1., 1.])
            snap, events = history(obs['dep'], poses)
            base, record = trace(snap, events, obs['axes'], frozen[i]['query'])
            bases.append(base)
            ids.append(np.stack([d.slate(idx) for idx in obs['loc']]))
            log.write(json.dumps(record, allow_nan=False, default=lambda x: x.tolist())+'\n')
            rows.append(trials(i, snap, obs, cam, base, readers, panel))
            for event in events:
                for key in ('surface_written', 'free_written', 'invalidated', 'blocked_free',
                            'expired', 'lost_view', 'outside', 'free_exit', 'cap_surface'):
                    aggregate[key] = aggregate.get(key, 0)+int(event[key])
                aggregate['peak_bytes'] = max(aggregate.get('peak_bytes', 0), event['payload'])
            for r in record['candidates']:
                f = r['full']
                for key, n in [('sole_strict', f['sole_surface'] is not None),
                               ('missing', f['missing']), ('prior_strict', f['prior_strict']),
                               ('dependent_on_prior_free', r['decision'] == 'PASS' and f['prior_free'] > 0),
                               ('only_prior_strict', bool(f['strict']) and len(f['strict']) == f['prior_strict']),
                               ('prior_free', f['prior_free']),
                               ('pass_critical_cells', len(f['free']) if r['decision'] == 'PASS' else 0)]:
                    aggregate[key] = aggregate.get(key, 0)+n
            print(i, flush=True)
    history_pin = digest(out/'history.jsonl')
    update_pin = dump(out/'updates.json', rows)
    # Independent reference opened after all policies and traces are sealed.
    labels = _npz(chosen/'private.npz', meta['private'], ('base', 'truth', 'event', 'ids'))
    base = np.stack(bases)
    require(np.array_equal(base, labels['base']) and np.array_equal(np.stack(ids), labels['ids'])
            and labels['truth'].shape == base.shape
            and np.isin(labels['truth'], d.Y).all(), 'reference mismatch')
    summary = score(base, labels['truth'], rows)
    summary.update(V3_trace=aggregate, lengths=d.LENGTHS, limit=LIMIT, point_bytes=SURF.itemsize,
                   histories=d.N, segments=SEGMENTS,
                   scope='Fixed timestamp, same direction only. No actual execution or new clearance.')
    dump(out/'done.json', dict(script=digest(__file__), chosen=PIN, sources=d.RUNS,
                               history=history_pin, updates=update_pin,
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
