"""Paired synthetic prefixes. No online access to geometry, labels or probes."""
import csv
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_08_memory.scenes import _render, _commands, _evaluate, _ROUTES
from wms.spatial import (Body, Config, SpatialMemory, distances, observe, _key,
                         _target_cells, _frame, EPS)

SEEDS = list(range(213001, 213013))
BUDGETS = dict(normal=(256, 1600), tight=(96, 800), large=(8192, 16384))
# First-frame domain, priority. All later updates use FAN.
ARMS = dict(base=('ball', 'near'), sweep_near=('move', 'near'),
            rank=('ball', 'move'), sweep=('move', 'move'),
            opposite_domain=('reverse', 'move'), wrong=('reverse', 'reverse'),
            view=('view', 'view'), fan=('ball', 'fan'), wide=('wide', 'move'),
            wide_fan=('wide', 'fan'), current=('ball', 'fan'))


def routes(eye, sign):
    return {k: eye + (v - eye) * [sign, 1, 1]
            for k, v in _commands(eye, _ROUTES).items()}


def intervention(frame, command, arm):
    pose = frame['camera_to_world']
    eye = pose[:3, 3]
    domain, order = ARMS[arm]
    paths = {k: np.array([eye, eye + .9 * v]) for k, v in
             [('move', command), ('reverse', -command), ('view', -pose[:3, 2])]}
    if order == 'fan':
        offers = {(s, k): v for s in (-1, 1) for k, v in routes(eye, s).items()}
    elif order == 'near':
        offers = {}
    else:
        offers = {order: paths[order]}
    return dict(offers=offers, domain_path=paths.get(domain),
                radius=3. if domain == 'wide' else 2.25,
                rank='near' if order == 'near' else 'movement')


def fingerprint(frame):
    h = hashlib.sha256()
    for name, a in sorted(frame.items()):
        h.update(repr((name, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def paired(seed, steps):
    rng = np.random.default_rng(seed)
    sign, turn = map(int, rng.choice([-1, 1], 2))
    thick, w, y, top = rng.uniform([.1, .13, -.055, 1.51], [.23, .21, .055, 2.04])
    x1, x2 = sorted((sign * .95, sign * (.95 + thick)))
    box = (x1, y - w, 0., x2, y + w, top)
    poses = [(.30 * (t - steps) * sign, 0.,
              90 * (1 - sign) + turn * [25, 65, 90][min(t, 2)])
             for t in range(steps + 1)]
    queries = routes(np.array([0., 0., 1.]), sign)
    pair = {}
    for world, solids in [('wall', [box]), ('open', [])]:
        frames = _render(poses, solids, {})
        labels, clearance = _evaluate(poses, {steps: queries}, solids, {}, world)
        pair[world] = frames, labels[str(steps)], dict(
            frames=list(map(fingerprint, frames)), prefix_min=clearance,
            poses=poses, solids=solids, sign=sign, turn=turn)
    a, b = (v[2]['frames'] for v in pair.values())
    assert a[0] != b[0] and a[1:] == b[1:], (seed, steps, a, b)
    return pair, np.array([sign, 0., 0.]), queries


def measurement(frame, t):
    return observe(frame, tick=t, seconds=t / 5, meters_per_unit=1.,
                   source='TinyRenderer', error_m=0., pose_ok=True)


def replay(frames, command, arm, slots, events):
    stream = frames[-1:] if arm == 'current' else frames
    memory = SpatialMemory(Config(slots=slots[0], free_slots=slots[1]))
    states = []
    for t, f in enumerate(stream):
        if t:
            actual = [p['camera_to_world'][:3, 3] for p in stream[t-1:t+1]]
            memory.commit('script', actual)
        start = clock()
        e = memory.update(measurement(f, t), **intervention(f, command, 'fan' if t else arm))
        elapsed = clock() - start
        assert 'invalid' not in e
        snap = memory.snapshot()
        states.append(snap)
        events.append(dict(**e, update_ns=elapsed, digest=snap.digest(), limit=snap.config.limit))
    return states


def ranked_first(frame, command, arm):
    audit = SpatialMemory(Config(slots=100000, free_slots=100000))
    e = audit.update(measurement(frame, 0), **intervention(frame, command, arm))
    assert e['cap_surface'] == e['cap_free'] == 0
    return audit.snapshot()


def evidence(state, path, needed):
    s, f = state.surface, state.free
    points = distances(s['p'], path, .30) - .20 < -EPS
    cells = _key(f['cell'])
    available = np.isin(cells, needed)
    return (set(s['pixel'][points & (s['t'] == 0)].tolist()),
            set(cells[available & (f['t'] == 0)].tolist()),
            np.flatnonzero(points), np.flatnonzero(available))


def trace(states, ranked, histories, path, raw):
    baseline = histories['rank']
    needed = _target_cells(path, Body(), .15)
    surface, project = raw
    pts = surface['p']
    _, ok, _, delta = project(needed * .15)
    keys = _key(needed)
    _, _, hits, free = evidence(ranked, path, keys)
    data = dict(raw_hits=int((distances(pts, path, .30) - .20 < -EPS).sum()),
                raw_supported=int((ok & (delta >= .01)).sum()),
                first_hit_rank=int(hits[0]) + 1 if len(hits) else None,
                eligible_free=len(free), last_available_rank=int(free[-1]) + 1 if len(free) else None)
    for name, i in [('start', 0), ('second', 1), ('end', -1)]:
        s, f, _, _ = evidence(states[i], path, keys)
        b, g, _, _ = evidence(baseline[i], path, keys)
        data.update({name + '_hits': len(s), name + '_cells': len(f),
                     name + '_exclusive_hits': len(s - b), name + '_exclusive_cells': len(f - g)})
        if name == 'start':
            initial_s, initial_f = s, f
    for arm in ('rank', 'fan'):
        bs, bf, _, _ = evidence(histories[arm][0], path, keys)
        data[arm + '_surviving_unique_hits'] = len((initial_s - bs) & s)
        data[arm + '_surviving_unique_cells'] = len((initial_f - bf) & f)
    return data


def classify(gap):
    return 'PENETRATION' if gap < -EPS else 'CONTACT' if gap <= EPS else 'FREE'


def evaluate(out, emit, record):
    manifest = []
    for seed in SEEDS:
        print('layout', seed, flush=True)
        for panel, steps in [('far', 5), ('near', 2)]:
            pair, command, queries = paired(seed, steps)
            for world, (frames, labels, meta) in pair.items():
                case = dict(seed=seed, panel=panel, world=world)
                manifest.append(dict(**case, **meta))
                assert {k for k, v in labels.items() if classify(v) == 'PENETRATION'} == (
                    {'line_b', 'line_c'} if world == 'wall' else set())
                assert {k for k, v in labels.items() if classify(v) == 'CONTACT'} == (
                    {'line_a'} if world == 'wall' else set())
                raw = _frame(measurement(frames[0], 0), Config())
                ranks = {a: ranked_first(frames[0], command, a) for a in ARMS if a != 'current'}
                for budget, slots in BUDGETS.items():
                    histories = {}
                    for arm in ARMS:
                        events = []
                        histories[arm] = replay(frames, command, arm, slots, events)
                        for e in events:
                            record(dict(**case, arm=arm, budget=budget, **e))
                    for arm, states in histories.items():
                        s = states[-1]
                        before = s.digest()
                        answers = {}
                        if arm != 'current':
                            cap = ranks[arm]
                            for pool, n in zip(('surface', 'free'), slots):
                                assert np.array_equal(getattr(states[0], pool), getattr(cap, pool)[:n])
                        for cid, path in queries.items():
                            start = clock()
                            answer = s.query(cid, path)
                            ns = clock() - start
                            answers[cid] = answer
                            audit = {} if arm == 'current' else trace(
                                states, ranks[arm], histories, path, raw)
                            source = answer['source']
                            emit(dict(**case, budget=budget, arm=arm, cid=cid, ref=labels[cid],
                                      truth=classify(labels[cid]), query_ns=ns,
                                      source_tick=source['tick'] if source else None,
                                      source_pixel=source['pixel'] if source else None,
                                      **{k: answer[k] for k in ('physical', 'gap', 'decision',
                                         'reason', 'required', 'missing', 'sufficient')}, **audit))
                        for cid in reversed(queries):
                            assert answers[cid] == s.query(cid, queries[cid])
                        assert before == s.digest()
                assert meta['frames'] == list(map(fingerprint, frames))
    save(out / 'inputs.json', manifest)


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def stream(f):
    writer = None

    def write(row):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)

    return write


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('assertions required')
    root = Path(sys.argv[1])
    save(root / 'config.json', dict(arms=ARMS, budgets=BUDGETS, seeds=SEEDS,
                                    hz=5, weights=None, executed_candidates=0))
    with (root / 'results.csv').open('x') as r, (root / 'events.csv').open('x') as e:
        evaluate(root, stream(r), stream(e))
    print('process peak RSS KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
