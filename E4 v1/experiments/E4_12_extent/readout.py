"""Read two metric depths for each lane. No world keys, outcome bits or object IDs."""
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
        obs = observe(frame, tick=tick, seconds=tick/5, meters_per_unit=1.,
                      error_m=0., source='analytic_ray_box', pose_ok=True)
        event = memory.update(obs, np.array([1., 0., 0.]))
        check('invalid' not in event and event['payload'] <= 19520, 'invalid V3')
        peak = max(peak, event['payload'])
        previous = eye
    snapshot = memory.snapshot()
    return snapshot, dict(write_ns=clock()-start, peak=peak)


def measure(frame, sign, initial):
    cloud = backproject(frame, stride=1)
    x, y, z = cloud['points'].T
    keep = np.where((.68 <= sign*y) & (sign*y <= .86) & (.6 <= z) & (z <= 1.1)
                    & (x >= 0) & (x <= 2.2))[0]
    if not len(keep):
        return None
    i = keep[np.argmin(x[keep]) if initial else np.argmax(x[keep])]
    u, v = map(int, cloud['pixels'][i])
    f, cx = frame['K'][0, (0, 2)]
    if not initial:
        check(abs(u-cx) > .5 and frame['camera_to_world'][0, 3] == 0., 'edge bearing')
        check(frame['valid'][v, u+sign] and frame['depth'][v, u+sign] > x[i], 'edge background')
    value = 2.10 - x[i] if initial else abs(y[i])*f/(abs(u-cx)-.5)
    check(np.isfinite(value), 'nonfinite estimate')
    return dict(value=float(value), xyz=cloud['points'][i].tolist(), pixel=[u, v], count=len(keep))


def index(frames):
    start = clock()
    index = {sign: [measure(frames[0], sign, True), measure(frames[-1], sign, False)]
             for sign in (1, -1)}
    return index, clock()-start


def estimate(data, calibrated):
    if any(v is None for v in data):
        return dict(gap=None, prediction='UNKNOWN')
    length, far = [v['value'] for v in data]
    if calibrated:
        stops = np.array([1.30, 1.38, 1.50])
        error = abs(stops-far)
        best = stops[error == error.min()]
        if len(best) != 1:
            return dict(gap=None, prediction='UNKNOWN')
        far = float(best[0])
    gap = far-length-.20
    return dict(gap=gap, prediction=state(gap))


def read(snapshot, index, path):
    start = clock()
    check(np.array_equal(path[[0, 2]], [[0., 0., 1.]]*2) and
          abs(path[1, 1]) == .75 and path[1, 0] == 0. and path[1, 2] == 1., 'route')
    result = snapshot.query('proposal', path)
    check(result['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), 'V3 decision')
    point = np.array([.15, path[1, 1], 1.05])
    src = source(snapshot, point, _target_cells(path, Body(), .15))
    middle = clock()
    data = index[int(np.sign(path[1, 1]))]
    pred = dict(v3=result, center=point.tolist(), source=src, measurements=data,
                continuous=estimate(data, False), calibrated=estimate(data, True))
    return pred, dict(v3_ns=middle-start, estimates_ns=clock()-middle)
