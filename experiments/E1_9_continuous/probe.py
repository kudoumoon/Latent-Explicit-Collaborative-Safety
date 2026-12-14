"""Controlled sensor generator, read-only decisions and offline physical reference."""
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pybullet as p

from wms.camera import capture
from wms.evidence import Memory, sense
from wms.sweep import state

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text())
LENGTHS = CFG['lengths']
POLICIES = ['CURRENT', 'KEY', 'HISTORY', 'DROP', 'SWAP']


def params(seed):
    rng = np.random.default_rng(seed)
    d, c, b, y = [rng.uniform(*x) for x in [(.60, .98), (-.22, .22), (.25, 1.45), (-.4, .4)]]
    return dict(d={11: .75, 12: .61, 13: .97}.get(seed, d), c=c, b=b, y=y,
                s=int(rng.choice([-1, 1])))


def poses(y, s):
    for i in range(12):
        yield [-1.1+i*.1, y*(11-i)/11, 0.]
    for i in range(1, 19):
        yield [0., 0., s*math.pi*i/18]
    for i in (1, 2):
        yield [-.075*i, 0., s*math.pi]


class Room:
    def __init__(self, layout, blocked):
        self.client = p.connect(p.DIRECT)
        assert self.client >= 0
        self.solids = []
        boxes = [(3.35, 0, .1, 5), (-3.35, 0, .1, 5),
                 (0, 2.55, 6.8, .1), (0, -2.55, 6.8, .1),
                 (layout['b']+.06, layout['s']*1.18, .12, .3)]
        if blocked:
            boxes.append((layout['d']+.06, layout['c'], .12, 1.2))
        for x, y, w, h in boxes:
            kw = dict(halfExtents=[w/2, h/2, 1.25], physicsClientId=self.client)
            col = p.createCollisionShape(p.GEOM_BOX, **kw)
            vis = p.createVisualShape(p.GEOM_BOX, rgbaColor=[.6,.6,.6,1], **kw)
            self.solids.append(p.createMultiBody(0, col, vis, [x,y,1.25], physicsClientId=self.client))
        cap = p.createCollisionShape(p.GEOM_CAPSULE, radius=.25, height=1.2,
                                     physicsClientId=self.client)
        self.body = p.createMultiBody(0, cap, -1, [0,0,.85], physicsClientId=self.client)

    def move(self, x, y, yaw):
        q = p.getQuaternionFromEuler([0,0,yaw])
        p.resetBasePositionAndOrientation(self.body, [x,y,.85], q, physicsClientId=self.client)
        return p.getBasePositionAndOrientation(self.body, physicsClientId=self.client)

    def sample(self, pose):
        eye, q = self.move(*pose)
        forward = np.array(p.getMatrixFromQuaternion(q)).reshape(3,3)[:,0]
        return capture(self.client, eye, np.array(eye)+forward, *CFG['K_spec'])

    def gap(self, x, y):
        self.move(x, y, 0.)
        return min(p.getClosestPoints(self.body, j, 20., physicsClientId=self.client)[0][8]
                   for j in self.solids)

    def close(self):
        p.disconnect(self.client)


def truth(layout, blocked, path):
    room = Room(layout, blocked)
    try:
        prefix = [room.gap(*a) for x,y in zip(path,path[1:])
                  for a in np.linspace(x[:2], y[:2], 102)]
        start = path[-1][0]
        gaps = np.array([room.gap(start+i*.001, 0.) for i in range(1051)])
        return min(prefix), gaps
    finally:
        room.close()


def digest(raw):
    h = hashlib.sha256()
    for v in raw.values():
        h.update(v.tobytes())
    return h.hexdigest()


def collect(layout, blocked, folder):
    room = Room(layout, blocked)
    mem = Memory()
    key = Memory()
    frames, events, path = [], [], list(poses(layout['y'], layout['s']))
    try:
        for t, pose in enumerate(path):
            start = perf_counter_ns()
            frame = room.sample(pose)
            end = perf_counter_ns()
            scan = sense(frame, t)
            if t == 31:
                import copy
                drop = copy.deepcopy(mem)
                drop.write(scan, drop=True)
                current = Memory()
                current.write(scan)
            mark = perf_counter_ns()
            counts = mem.write(scan)
            stop = perf_counter_ns()
            if t in (0, 31):
                key.write(scan)
            raw = {k:frame[k] for k in ['rgb','depth','valid','K','camera_to_world','eye']}
            frames.append(raw)
            events.append(dict(t=t, time=t*.2, pose=pose,
                               delta=(np.array(pose)-path[max(t-1,0)]).tolist(),
                               raw=digest(raw), snapshot=mem.digest(), counts=counts,
                               render_ns=end-start, sense_ns=mark-end if t!=31 else None,
                               write_ns=stop-mark))
        arrays = {k:np.stack([f[k] for f in frames]) for k in raw}
        np.savez_compressed(folder/'frames.npz', **arrays)
        (folder/'events.json').write_text(json.dumps(events))
        return dict(CURRENT=current, KEY=key, HISTORY=mem, DROP=drop), events, path
    finally:
        room.close()


def pair(seed, out):
    layout = params(seed)
    episodes = {}
    rows, executions = [], []
    for blocked in (0,1):
        folder = out/f'{seed}_{blocked}'
        folder.mkdir()
        episodes[blocked] = collect(layout, blocked, folder)
    assert episodes[0][1][-1]['raw'] == episodes[1][1][-1]['raw']
    assert episodes[0][2] == episodes[1][2]
    for blocked, (methods, events, path) in episodes.items():
        folder = out/f'{seed}_{blocked}'
        methods['SWAP'] = episodes[1-blocked][0]['HISTORY']
        before = {k:m.digest() for k,m in methods.items()}
        start = np.array(path[-1][:2])
        for policy, mem in methods.items():
            np.savez_compressed(folder/(policy+'.npz'), **vars(mem))
            for length in LENGTHS:
                then = perf_counter_ns()
                ans = mem.query(start, length)
                elapsed = perf_counter_ns()-then
                rows.append(dict(seed=seed, blocked=blocked, tick=31, policy=policy,
                                 length=length, **ans, query_ns=elapsed, snapshot=before[policy],
                                 payload=sum(a.nbytes for a in vars(mem).values())))
            for length, r in zip(reversed(LENGTHS), reversed(rows[-4:])):
                assert all(r[k]==v for k,v in mem.query(start,length).items())
        assert before == {k:m.digest() for k,m in methods.items()}
        # Offline from here. No simulator scene handle available to the query.
        prefix, gaps = truth(layout, blocked, path)
        np.save(folder/'reference.npy', gaps)
        assert prefix >= -.001
        executions.append(dict(seed=seed, blocked=blocked, steps=len(path)-1,
                               distance=math.hypot(1.1,layout['y'])+.15,
                               min_m=prefix, collisions=0, current=events[-1]['raw'],
                               target_d=layout['d'], center_y=layout['c']))
        m = methods['HISTORY']
        x,y = m.xy.T
        witness = np.flatnonzero((m.ot<=11) & (np.abs(x-layout['d'])<=.03) &
                                 (np.abs(y-layout['c'])<=.6) &
                                 (np.hypot(x-np.clip(x,-.15,.90), y)-.25 < -.001))
        for r in rows[-20:]:
            d = float(gaps[:round(r['length']*1000)+1].min())
            r.update(reference=state(d), min_m=d, stable=state(d-.0005)==state(d),
                     witnesses=len(witness) if blocked else 0)
    return rows, executions


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        wr = csv.DictWriter(handle, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
