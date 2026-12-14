"""Two-view necessity probe. Full-world structures never passed to mapping or decisions."""
import copy
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pybullet as p

from wms.evidence import GRID, Memory, Scan, sense
from wms.sweep import state
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'E1_9_continuous'))
from probe import Room, digest, write_csv

POLICIES = ('CURRENT','FIRST','TWO','LAST','ALL','AX','AY','FX','FY','SWAP')
SINGLES = [f'S{t:02d}' for t in range(42)]


def layout(seed):
    rng = np.random.default_rng(seed)
    return dict(zip(['dx','dy','cx','cy','a','b'],
                    np.r_[rng.uniform(.72,.96,2),rng.uniform(-.08,.08,2),rng.uniform(.60,.78,2)]))


def route(a,b):
    return np.array([[-a+i*a/6,0.,0.] for i in range(6)] +
                    [[0.,0.,i*np.pi/18] for i in range(10)] +
                    [[0.,-b*i/6,np.pi/2] for i in range(1,7)] +
                    [[0.,-b+i*b/6,np.pi/2] for i in range(1,6)] +
                    [[0.,0.,np.pi/2+i*np.pi/20] for i in range(16)])


class CrossRoom(Room):
    def __init__(self, scene, bits):
        self.client = p.connect(p.DIRECT)
        assert self.client >= 0
        self.solids = []
        boxes = [(3.35,0,.1,5),(-3.35,0,.1,5),(0,2.55,6.8,.1),(0,-2.55,6.8,.1)]
        if bits[0]=='1':
            boxes.append((scene['dx']+.06,scene['cx'],.12,.8))
        if bits[1]=='1':
            boxes.append((scene['cy'],scene['dy']+.06,.8,.12))
        for x,y,w,h in boxes:
            kw = dict(halfExtents=[w/2,h/2,1.25],physicsClientId=self.client)
            col = p.createCollisionShape(p.GEOM_BOX,**kw)
            vis = p.createVisualShape(p.GEOM_BOX,rgbaColor=[.6,.6,.6,1],**kw)
            self.solids.append(p.createMultiBody(0,col,vis,[x,y,1.25],physicsClientId=self.client))
        col=p.createCollisionShape(p.GEOM_CAPSULE,radius=.25,height=1.2,physicsClientId=self.client)
        self.body=p.createMultiBody(0,col,-1,[0.,0.,.85],physicsClientId=self.client)


def reference(scene,bits,path):
    room = CrossRoom(scene,bits)
    try:
        prefix = [room.gap(*pt) for a,b in zip(path,path[1:]) for pt in np.linspace(a[:2],b[:2],141)]
        gaps = [[room.gap(*(d*i*.001)) for i in range(1051)] for d in np.eye(2)]
        return min(prefix),np.array(gaps)
    finally:
        room.close()


def sqdist(points,axis):
    z = points[:,axis]
    return (z-z.clip(0,1.05))**2+points[:,1-axis]**2


FOOT = [np.flatnonzero(sqdist(GRID,i)<=.25**2+1e-12) for i in (0,1)]


def query(mem,axis):
    d = sqdist(mem.xy,axis)
    gap = float(np.sqrt(d.min())-.25) if len(d) else None
    source = int(mem.ot[d.argmin()]) if len(d) else None
    obs = state(gap) if gap is not None else 'NO_SURFACE'
    missing = len(np.setdiff1d(FOOT[axis],mem.free,assume_unique=True))
    decision = 'REJECT' if obs=='PENETRATION' else 'UNKNOWN' if missing else 'PASS'
    return dict(decision=decision,gap=gap,source=source,missing=missing,observed=obs)


def lesion(m,policy):
    out = copy.deepcopy(m)
    occ = policy[0]=='A'
    xy = m.xy if occ else GRID[m.free]
    axis = int(policy[1]=='Y')
    keep = ~((xy[:,axis]>.50)&(abs(xy[:,1-axis])<.49)&((m.ot if occ else m.ft)<42))
    for k in (('cells','xy','ot') if occ else ('free','ft')):
        setattr(out,k,getattr(out,k)[keep])
    return out


def oracle(scan, scans):
    # Offline single-frame control. Keep only entries within radius at every
    # intervening step. Squared distance is convex along each straight leg.
    m = Memory()
    m.write(scan)
    for i in [6,21,27]:
        if scan.tick<i:
            m.write(Scan(np.empty(0,int),np.empty(0,int),np.empty((0,2)),scans[i].eye,i))
    m.write(scans[-1])
    return m


def collect(scene,bits,path,folder):
    methods = {k:Memory() for k in POLICIES[:5]}
    views = dict(CURRENT=[],FIRST=[0],LAST=[21],TWO=[0,21],ALL=range(43))
    room = CrossRoom(scene,bits)
    events,frames,scans=[],[],[]
    try:
        for tick,pose in enumerate(path):
            start=perf_counter_ns()
            f=room.sample(pose)
            render=perf_counter_ns()
            scan=sense(f,tick)
            end=perf_counter_ns()
            scans.append(scan)
            frames.append({k:f[k] for k in ['rgb','depth','valid','K','camera_to_world','eye']})
            empty=Scan(np.empty(0,int),np.empty(0,int),np.empty((0,2)),scan.eye,tick)
            updates={}
            for k,m in methods.items():
                a=perf_counter_ns()
                stats=m.write(scan if tick==42 or tick in views[k] else empty)
                updates[k]=dict(ns=perf_counter_ns()-a,digest=m.digest(),**stats)
            events.append(dict(t=tick,time=tick*.2,pose=pose.tolist(),
                               move=(pose-path[max(tick-1,0)]).tolist(),frame=digest(frames[-1]),
                               render_ns=render-start,sense_ns=end-render,updates=updates))
    finally:
        room.close()
    np.savez_compressed(folder/'frames.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    return methods,events,scans


def predict(m):
    before=m.digest()
    answers=[]
    for axis in range(2):
        begin=perf_counter_ns()
        result=query(m,axis)
        answers.append(dict(axis=axis,**result,ns=perf_counter_ns()-begin,
                            payload=sum(a.nbytes for a in vars(m).values()),snapshot=before))
    for axis in (1,0):
        assert all(answers[axis][k]==v for k,v in query(m,axis).items())
    assert before==m.digest()
    return answers


def cluster(seed,raw):
    import json
    scene=layout(seed)
    path=route(scene['a'],scene['b'])
    assert len(path)==43
    worlds={}
    actions=[]
    for bits in ('00','01','10','11'):
        folder=raw/f'{seed}_{bits}'
        folder.mkdir()
        worlds[bits]=collect(scene,bits,path,folder)
        (folder/'events.json').write_text(json.dumps(worlds[bits][1]))
    assert len({w[1][-1]['frame'] for w in worlds.values()})==1
    rows=[]
    for bits,(maps,events,scans) in worlds.items():
        folder=raw/f'{seed}_{bits}'
        for policy in POLICIES[5:9]:
            maps[policy]=lesion(maps['ALL'],policy)
        maps['SWAP']=worlds[bits.translate(str.maketrans('01','10'))][0]['ALL']
        for policy in list(POLICIES)+SINGLES:
            m=maps[policy] if policy in maps else oracle(scans[int(policy[1:])],scans)
            if policy in maps:
                np.savez_compressed(folder/(policy+'.npz'),**vars(m))
            rows.extend(dict(seed=seed,bits=bits,policy=policy,**x) for x in predict(m))
    for bits in worlds:
        prefix,gaps=reference(scene,bits,path)
        assert prefix>0 and np.isfinite(gaps).all()
        np.save(raw/f'{seed}_{bits}'/'gaps.npy',gaps)
        actions.append(dict(seed=seed,bits=bits,steps=42,meters=scene['a']+2*scene['b'],
                            prefix_gap=prefix,collisions=0,current=worlds[bits][1][-1]['frame']))
        for r in rows:
            if r['bits']!=bits:
                continue
            g=float(gaps[r['axis']].min())
            assert state(g)==('PENETRATION' if bits[r['axis']]=='1' else 'FREE')
            r.update(reference=state(g),min_m=g,stable=state(g)==state(g-.0005))
    return rows,actions
