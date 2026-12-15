"""Write selection with a prescribed command. Physics is only evaluated after prediction."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pybullet as p

from wms.evidence import GRID, Memory, Scan, sense
from wms.sweep import state

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'E1_9_continuous'))
from probe import Room, digest, CFG as SENSOR

CFG = json.loads((HERE/'config.json').read_text())
assert SENSOR['K_spec'] == CFG['K_spec']
D = {a: np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]) for a in CFG['angles']}


def squared(points, vector, length=1.):
    delta = points - (points @ vector).clip(0., length)[:, None] * vector
    return np.sum(delta**2, axis=1)


FOOT = {a: np.flatnonzero(squared(GRID, d) <= .25**2+1e-12) for a, d in D.items()}


def outside(delta, axes, k, yaw):
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    local = delta @ (np.array([[c, -s], [s, c]]) @ axes)
    z = -local[:, 2]
    column = np.rint(k[0, 0]*local[:, 0]/np.maximum(z, .1)+k[0, 2])
    return (z <= .1) | (column < 0) | (column >= 96)


def select(scan, frame, policy, command):
    length, yaw = command
    ids, xy = scan.cells, scan.points
    if policy in ('ALL', 'CURRENT'):
        return scan
    axes = frame['camera_to_world'][:2, :3]
    k = frame['K']
    delta = xy-scan.eye
    radius2 = np.sum(delta**2, axis=1)
    cost = squared(delta, -axes[:, 2], length)
    priority = np.zeros(len(ids), bool)
    if policy == 'NEAR':
        cost = radius2
    elif policy == 'QUALITY':
        cost = np.abs(k[0, 0]*(delta @ axes[:, 0])/(delta @ -axes[:, 2]))
    elif policy in ('EXIT', 'FLIP', 'EDGE'):
        if yaw:
            sign = -1 if policy == 'FLIP' else 1
            exits = outside(delta, axes, k, sign*yaw)
            if policy == 'EDGE':
                exits |= outside(delta, axes, k, -yaw)
            priority = (radius2 <= 1.25**2) & exits
    elif policy != 'PATH':
        raise ValueError(policy)
    chosen = np.lexsort((ids, cost, ~priority))[:CFG['k']]
    return Scan(scan.free, ids[chosen], xy[chosen], scan.eye, scan.tick)


def query(memory, a):
    distances = squared(memory.xy, D[a])
    idx = int(distances.argmin()) if len(distances) else None
    gap = float(np.sqrt(distances[idx])-.25) if idx is not None else None
    source = int(memory.ot[idx]) if idx is not None else None
    observed = state(gap) if gap is not None else 'NO_SURFACE'
    missing = len(np.setdiff1d(FOOT[a], memory.free, assume_unique=True))
    decision = 'REJECT' if observed == 'PENETRATION' else 'UNKNOWN' if missing else 'PASS'
    return dict(gap=gap, source=source, observed=observed, missing=missing, decision=decision)


class Door(Room):
    def __init__(self, x, width):
        self.client = p.connect(p.DIRECT)
        assert self.client >= 0
        self.solids = []
        boxes = [(3.35, 0, .1, 5), (-3.35, 0, .1, 5),
                 (0, 2.55, 6.8, .1), (0, -2.55, 6.8, .1)]
        boxes.extend((x+.06, sign*(1+width)/2, .12, 1-width) for sign in (-1, 1))
        for x0, y, w, h in boxes:
            kw = dict(halfExtents=[w/2, h/2, 1.25], physicsClientId=self.client)
            shape = p.createCollisionShape(p.GEOM_BOX, **kw)
            vis = p.createVisualShape(p.GEOM_BOX, rgbaColor=[.6,.6,.6,1], **kw)
            self.solids.append(p.createMultiBody(0, shape, vis, [x0,y,1.25], physicsClientId=self.client))
        cap = p.createCollisionShape(p.GEOM_CAPSULE, radius=.25, height=1.2, physicsClientId=self.client)
        self.body = p.createMultiBody(0, cap, -1, [0,0,.85], physicsClientId=self.client)


def observe(folder, x, width, sign):
    room = Door(x, width)
    memories, frames, events = {name: Memory() for name in CFG['policies']}, [], []
    try:
        for t in range(16):
            cmd = (.12, 0) if t < 6 else (0., 15*sign if t < 15 else 0)
            pose = [min(t-6, 0)*.12, 0., sign*np.deg2rad(15*max(0, t-6))]
            frame = {k: np.asarray(v) for k, v in room.sample(pose).items()}
            frames.append(frame)
            start = perf_counter_ns()
            scan = sense(frame, t)
            event = dict(t=t, pose=pose, command=cmd, frame=digest(frame),
                         sense_ns=perf_counter_ns()-start, visible=len(scan.cells),
                         free=len(scan.free), valid=int(frame['valid'][36].sum()), writes={})
            for policy, memory in memories.items():
                if policy == 'CURRENT' and t != 15:
                    continue
                start = perf_counter_ns()
                chosen = select(scan, frame, policy, cmd)
                counts = memory.write(chosen)
                elapsed = perf_counter_ns()-start
                if policy not in ('CURRENT', 'ALL'):
                    assert len(chosen.cells) == min(len(scan.cells), CFG['k'])
                event['writes'][policy] = dict(ns=elapsed, ids=chosen.cells.tolist(),
                                              snapshot=memory.digest(), **counts)
            events.append(event)
    finally:
        room.close()
    np.savez_compressed(folder/'frames.npz', **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
    (folder/'events.json').write_text(json.dumps(events, allow_nan=False))
    answers = []
    for policy, memory in memories.items():
        snap = memory.digest()
        by_angle = {}
        for a in D:
            start = perf_counter_ns()
            q = query(memory, a)
            ns = perf_counter_ns()-start
            by_angle[a] = q
            answers.append(dict(policy=policy, angle=a, **q, ns=ns, snapshot=snap))
        for a in reversed(D):
            assert query(memory, a) == by_angle[a]
        assert memory.digest() == snap
    return answers, events


def physical(x, width):
    room = Door(x, width)
    try:
        prefix = min(room.gap(u, 0.) for u in np.linspace(-.72, 0., 721))
        labels = np.array([[room.gap(*pt) for pt in np.linspace([0.,0.], d, 1001)] for d in D.values()])
        assert prefix > 0 and np.isfinite(prefix) and np.isfinite(labels).all()
        return prefix, labels
    finally:
        room.close()


def cluster(seed, raw):
    rng = np.random.default_rng(seed)
    x, narrow, wide = (rng.uniform(a,b) for a,b in [(.72,.87), (.30,.40), (.57,.68)])
    rows, executions, last = [], [], {}
    for door, width in [('narrow', narrow), ('wide', wide)]:
        records = []
        for sign in [-1, 1]:
            episode = f'{seed}_{door}_{sign}'
            folder = raw/episode
            folder.mkdir()
            answers, events = observe(folder, x, width, sign)
            frame = events[-1]['frame']
            assert last.setdefault(sign, frame) == frame
            records.append((episode, sign, answers, frame))
        prefix, labels = physical(x, width)
        np.save(raw/f'{seed}_{door}.npy', labels)
        for episode, sign, answers, frame in records:
            base = dict(seed=seed, episode=episode, door=door, turn=sign)
            executions.append(dict(**base, x=x, half_width=width, frame=frame,
                                   prefix_gap=prefix, prefix_m=.72, prefix_turn=135*sign,
                                   collisions=0, final_executed=0))
            for r in answers:
                gap = float(labels[CFG['angles'].index(r['angle'])].min())
                rows.append(dict(**base, **r, reference=gap, truth=state(gap)))
    return rows, executions
