"""A motion-conditioned index of previously free cells. No simulator geometry inputs."""
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_15_cover.run import observations
from experiments.E4_02_history.analyze import check
from wms.camera import backproject
from wms.directed import DirectedMemory
from wms.spatial import _target_cells, Body


def write(frames):
    memory = DirectedMemory('pose')
    command = np.array([1., 0., 0.])
    peak = 0
    start = clock()
    for obs in observations(memory, frames):
        eye = obs.camera_to_world[:3, 3]
        if obs.tick and not np.array_equal(eye, previous):
            command = (eye-previous)/np.linalg.norm(eye-previous)
        event = memory.update(obs, command)
        check('invalid' not in event and event['payload'] <= 19520, 'V3 state')
        peak = max(peak, event['payload'])
        previous = eye
    snapshot = memory.snapshot()
    elapsed = clock()-start
    return snapshot, dict(v3_peak=peak, v3_write_ns=elapsed)


def build_index(frames):
    """Known four-track prior. Retain only a count and one FP64 distance per time and track."""
    start = clock()
    features = np.zeros((13, 2, 2), dtype=[('n', '<u2'), ('distance', '<f8')])
    check(len(frames) == 13, 'prefix length')
    for t, frame in enumerate(frames):
        xyz = backproject(frame, stride=1)['points']
        check(np.isfinite(xyz).all(), 'depth projection')
        x, y, z = xyz.T
        band = (.55 <= z) & (z <= 1.10) & (np.abs(y) <= 1.65)
        for j, center in enumerate((.45, .90)):
            for i, sign in enumerate((1, -1)):
                keep = band & (sign*y > 0) & (np.abs(x-center) <= .07)
                if keep.any():
                    features[t, j, i] = keep.sum(), np.abs(y[keep]).min()
    features.setflags(write=False)
    return features, dict(index_bytes=features.nbytes, index_write_ns=clock()-start)


def track(values):
    ticks = np.flatnonzero(values['n'])
    distances = values['distance'][ticks]
    check(np.isfinite(distances).all(), 'track')
    speed = None
    if len(ticks) >= 2:
        x = ticks/5
        x -= x.mean()
        speed = float(-np.dot(x, distances-distances.mean()) / (x@x))
    ok = ticks <= 8
    t, y = ticks[ok]/5, distances[ok]

    def residual(lo, hi):
        return float((np.maximum(np.maximum(lo-y, y-hi), 0.)**2).sum())

    fixed = residual(.69, .81)
    incoming = residual(.30+.48*(2.3-t)-.06, .30+.52*(2.3-t)+.06)
    return dict(speed=speed, slope=int(speed is not None and speed > .25),
                model=int(incoming < fixed), samples=len(ticks), early=len(t),
                fixed=fixed, incoming=incoming,
                per_frame=[int(v['n'] > 0 and v['distance'] > 1.10) for v in values])


def source(snapshot, p, needed):
    cell = np.rint(p/.15).astype(int)
    check(np.allclose(cell*.15, p) and np.any((needed == cell).all(axis=1)), 'off path')
    rows = snapshot.free[np.all(snapshot.free['cell'] == cell, axis=1)]
    check(len(rows) <= 1, 'multiple sources')
    if not len(rows):
        return None
    return dict(tick=int(rows[0]['t']), pixel=int(rows[0]['pixel']))


def predict(snapshot, index, path):
    start = clock()
    v3 = snapshot.query('proposal', path)
    check(v3['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), 'decision')
    needed = _target_cells(path, Body(), .15)
    check(len(needed) == v3['required'], 'support mismatch')
    points = snapshot.surface['p']
    points = points[(points[:, 2] >= .55) & (points[:, 2] <= 1.10)]
    check(path.shape == (4, 3) and np.allclose(path[1:3, 0], [.45, .90]) and
          path[1, 1] == path[2, 1] and abs(path[1, 1]) == .30, 'path contract')
    centers = path[1:3].copy()
    centers[:, 2] = 1.05
    sources = [source(snapshot, p, needed) for p in centers]
    age = [None if s is None else snapshot.tick-s['tick'] for s in sources]
    surface = [float(-np.linalg.norm(points[:, :2]-p[:2], axis=1).min())
               if len(points) else None for p in centers]
    middle = clock()
    tracks = [track(index[:, j, int(p[1]<0)]) for j, p in enumerate(centers)]
    alarms = {f'frame_{t}': [r['per_frame'][t] for r in tracks] for t in range(13)}
    alarms.update({k: [r[k] for r in tracks] for k in ('model', 'slope')})
    row = dict(v3=v3, centers=centers.tolist(), sources=sources, surface=surface, age=age,
               tracks=tracks, alarms=alarms)
    return row, dict(v3_and_lookup_ns=middle-start, readout_ns=clock()-middle)
