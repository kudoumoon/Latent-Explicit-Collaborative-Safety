"""Observed depth only. The sweep subtracts estimated object travel at each knot."""
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_08_memory.scenes import _clearance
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
    for i, frame in enumerate(frames):
        eye = frame['camera_to_world'][:3, 3]
        if i:
            memory.commit('executed', [prev, eye])
        obs = observe(frame, tick=i, seconds=i/24, meters_per_unit=1.,
                      error_m=0., source='analytic_visible_depth', pose_ok=True)
        event = memory.update(obs, np.array([0., 1., 0.]))
        check('invalid' not in event and event['payload'] <= 19520, 'V3 payload')
        peak = max(peak, event['payload'])
        prev = eye
    snap = memory.snapshot()
    return snap, dict(v3_write_ns=clock()-start, peak_bytes=peak)


def index(frames):
    start = clock()
    track = []
    for f in frames:
        x, y, z = backproject(f, stride=1)['points'].T
        offset = x-f['camera_to_world'][0, 3]
        selected = ((.30 <= abs(offset)) & (abs(offset) <= .50) &
                    (0 <= y) & (y <= 1.10) & (.55 <= z) & (z <= 1.4))
        support = x[selected]
        if len(support):
            near = int(np.argmin(abs(offset[selected])))
            track.append([len(support), float(support[near]), float(y[selected].min())])
        else:
            track.append([0, None, None])
    return track, dict(index_ns=clock()-start, packed_bytes=18*len(track))


def fit(track, origin):
    front = [x for count, x, y in track if count]
    center = None
    if front:
        x = min(front, key=lambda u: abs(u-origin))
        center = float(x+np.sign(x-origin)*.04)
    estimates = {}
    for name, ticks, degree in [('linear', range(9), 1), ('secant', [7, 8], 1),
                                ('three', [0, 4, 8], 2), ('quadratic', range(9), 2)]:
        if any(track[i][0] == 0 for i in ticks):
            estimates[name] = None
            continue
        time = (np.array(ticks)-12)/24
        y = [track[i][2]+.04 for i in ticks]
        poly = np.polynomial.polynomial.polyfit(time, y, degree)
        estimates[name] = [center, float(poly[0]), float(poly[1])]
    # One-frame shortcut with the declared family and known clock.
    count, x, y = track[6]
    estimates['template'] = None
    if count:
        sign = np.sign(x-origin)
        fast = y+.04 > .60
        y0 = (y+.04)/(2.25 if fast else 1.75)
        estimates['template'] = [float(x+sign*.04), y0, -(6 if fast else 2)*y0]
    return estimates


def gap(path, estimate):
    if estimate is None:
        return None
    x, y, v = estimate
    rel = path.copy()
    rel[:, 1] -= v*np.arange(len(path))/6
    return float(_clearance(rel, [[x-.04, y-.04, 0., x+.04, y+.04, 1.6]]))


def read(snapshot, estimates, path):
    start = clock()
    decision = snapshot.query('proposal', path)
    sign = np.sign((path[:, 0]-path[0, 0]).sum())
    p = np.array([path[0, 0]+sign*.375, 0., 1.05])
    src = source(snapshot, p, _target_cells(path, Body(), .15))
    split = clock()
    q = estimates['quadratic']
    gaps = {name: gap(path, e) for name, e in estimates.items()}
    gaps['stopped'] = gap(path, None if q is None else [*q[:2], 0.])
    gaps['swapped'] = gap(path[::-1], q)
    labels = {k: 'UNKNOWN' if v is None else state(v) for k, v in gaps.items()}
    labels['agreement'] = labels['stopped'] if labels['stopped'] == labels['quadratic'] else 'UNKNOWN'
    return dict(v3=decision, point=p.tolist(), source=src, gaps=gaps, pred=labels), dict(
        v3_ns=split-start, forecast_ns=clock()-split)
