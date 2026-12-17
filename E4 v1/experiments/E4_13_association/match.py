"""Pair observed payload geometry before and after an occlusion."""
from time import perf_counter_ns as clock

import numpy as np

from experiments.E4_02_history.analyze import check
from experiments.E4_05_witness.probe import state
from experiments.E4_09_recheck.mechanism import source
from wms.camera import backproject
from wms.directed import DirectedMemory
from wms.spatial import Body, _target_cells, observe


def write(frames):
    start = clock()
    memory = DirectedMemory('pose')
    peak = 0
    for tick, frame in enumerate(frames):
        eye = frame['camera_to_world'][:3, 3]
        if tick:
            memory.commit('observed', [previous, eye])
        obs = observe(frame, tick=tick, seconds=tick/2, meters_per_unit=1.,
                      error_m=0., source='analytic_ray_box', pose_ok=True)
        event = memory.update(obs, np.array([1., 0., 0.]))
        check('invalid' not in event and event['payload'] <= 19520, 'invalid V3')
        peak = max(peak, event['payload'])
        previous = eye
    snapshot = memory.snapshot()
    return snapshot, dict(write_ns=clock()-start, peak=peak)


SIDES = ('plus', 'minus')
METHODS = ('stay', 'swap', 'ends', 'profile', 'shape')
LINES = {0: 2.10, 1: 2.10, 2: 2.10, 3: 2.10, 21: 1.55, 22: 1.425, 23: 1.30}
TOL = 1e-9


def extract(frames):
    check(len(frames) == 24, 'frame count')
    data = {s: dict(length=None, profile=[]) for s in SIDES}
    for tick, far in LINES.items():
        x, y, z = backproject(frames[tick], stride=1)['points'].T
        for side, sign in zip(SIDES, (1, -1)):
            lane = (.68 <= sign*y) & (sign*y <= .86) & (0 <= x) & (x <= 2.2)
            if not tick:
                floor = x[lane & (.55 <= z) & (z <= .77)]
                if len(floor):
                    data[side]['length'] = float(far-floor.min())
            upper = x[lane & (.82 <= z) & (z <= 1.08)]
            data[side]['profile'].append(np.unique(far-upper).tolist())
    return data


def cost(a, b):
    d = np.abs(a[:, None]-b[None, :])
    return float(d.min(0).mean()+d.min(1).mean())


def templates(points):
    feasible = []
    for label, lo in (('A', .19), ('B', .43)):
        shared = (.01-TOL <= points) & (points <= .12+TOL)
        variable = (lo-TOL <= points) & (points <= lo+.11+TOL)
        if np.all(shared | variable):
            feasible.append(label)
    return feasible


def assign(data):
    feasible = dict(stay=[0], swap=[1])
    costs = {}
    for name, ranges in [('ends', ([0], [6])), ('profile', (range(4), range(4, 7)))]:
        early, late = [[np.unique([x for i in group for x in data[s]['profile'][i]])
                        for s in SIDES] for group in ranges]
        if all(len(x) for x in early+late):
            a, b = [sum(cost(early[i ^ flip], late[i]) for i in range(2)) for flip in (0, 1)]
            costs[name] = [a, b]
            feasible[name] = [j for j, v in enumerate((a, b)) if v <= min(a, b)+TOL]
        else:
            costs[name] = None
            feasible[name] = [0, 1]
    src, dest = [[templates(x) for x in group] for group in (early, late)]
    feasible['shape'] = [j for j in (0, 1) if all(set(src[i ^ j]) & set(dest[i]) for i in range(2))]
    return dict(feasible=feasible, costs=costs, templates=[src, dest])


def classify(data, assigned, cid):
    dest = SIDES.index(cid)
    lengths = [data[SIDES[dest ^ i]]['length'] for i in (0, 1)]
    gaps = [None if x is None else 1.30-x-.20 for x in lengths]
    decisions = ['UNKNOWN' if g is None else state(g) for g in gaps]
    pred = {}
    for name, choices in assigned['feasible'].items():
        answers = {decisions[i] for i in choices}
        pred[name] = answers.pop() if len(answers) == 1 else 'UNKNOWN'
    return dict(gaps=gaps, decisions=decisions, pred=pred)


def read(snapshot, data, assigned, path):
    start = clock()
    check(np.array_equal(path[[0, 2]], [[0., 0., 1.]]*2) and
          abs(path[1, 1]) == .75 and path[1, 0] == 0. and path[1, 2] == 1., 'route')
    result = snapshot.query('proposal', path)
    check(result['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), 'V3 decision')
    point = np.array([.15, path[1, 1], .75])
    src = source(snapshot, point, _target_cells(path, Body(), .15))
    middle = clock()
    info = classify(data, assigned, 'plus' if path[1, 1] > 0 else 'minus')
    return dict(v3=result, center=point.tolist(), source=src, **info), dict(
        v3_ns=middle-start, decision_ns=clock()-middle)
