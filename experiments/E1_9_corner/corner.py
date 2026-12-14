"""Fixed diagonal queries. All post-hoc witness diagnostics are offline only."""
import copy
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'E1_9_cross'))
from cross import CrossRoom, layout, route, collect, lesion, write_csv
from wms.evidence import Memory, GRID, sense
from wms.sweep import state

POLICIES = ('CURRENT','FIRST','LAST','TWO','ALL','DROP','SWAP','MARGIN')
ANGLES = range(41,62)
D = {a: np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]) for a in ANGLES}


def squared(xy, d):
    delta = xy - (xy @ d).clip(0., 1.)[:, None]*d
    return np.sum(delta**2, axis=1)


FOOT = {a: np.flatnonzero(squared(GRID,d) <= .25**2+1e-12) for a,d in D.items()}


def query(m, angle, margin=False):
    dist = squared(m.xy,D[angle])
    idx = int(dist.argmin()) if len(dist) else None
    gap = float(np.sqrt(dist[idx])-.25) if idx is not None else None
    source = int(m.ot[idx]) if idx is not None else None
    observed = state(gap) if gap is not None else 'NO_SURFACE'
    missing = len(np.setdiff1d(FOOT[angle],m.free,assume_unique=True))
    stop = missing or (margin and gap is not None and gap<=.025)
    decision = 'REJECT' if observed=='PENETRATION' else 'UNKNOWN' if stop else 'PASS'
    return dict(gap=gap,source=source,observed=observed,missing=missing,decision=decision)


def predict(m, policy):
    before = m.digest()
    answers = {}
    for a in ANGLES:
        start = perf_counter_ns()
        q = query(m,a,policy=='MARGIN')
        answers[a] = dict(**q,ns=perf_counter_ns()-start,snapshot=before,
                          payload=sum(x.nbytes for x in vars(m).values()))
    for a in reversed(ANGLES):
        assert all(answers[a][k]==v for k,v in query(m,a,policy=='MARGIN').items())
    assert m.digest()==before
    return answers


def physics(scene,bits,path):
    room = CrossRoom(scene,bits)
    try:
        prefix = min(room.gap(*pt) for a,b in zip(path,path[1:])
                     for pt in np.linspace(a[:2],b[:2],141))
        gaps = np.array([[room.gap(*p) for p in np.linspace([0.,0.],d,1001)] for d in D.values()])
        assert np.isfinite(prefix) and prefix>0 and np.isfinite(gaps).all()
        return prefix,gaps
    finally:
        room.close()


def audit(folder, m, path, scene, bits):
    # Reconstruct from archived measurements only after all predictions.
    frames = dict(np.load(folder/'frames.npz'))
    replay = Memory()
    scans = []
    for i in range(43):
        scan = sense({k:v[i] for k,v in frames.items()},i)
        replay.write(scan)
        if i<42:
            scans.append(scan)
    assert replay.digest()==m.digest()
    xy = np.vstack([s.points for s in scans])
    cells = np.concatenate([s.cells for s in scans])
    ticks = np.concatenate([np.full(len(s.cells),s.tick) for s in scans])
    rows = {}
    for a,d in D.items():
        dist = squared(xy,d)
        i = int(dist.argmin())
        cell,t = int(cells[i]),int(ticks[i])
        w = xy[i]
        old_gap = float(np.sqrt(dist[i])-.25)
        stayed = bool(np.all(np.sum((w-path[t:,:2])**2,axis=1)<=9.))
        j = np.flatnonzero(m.cells==cell)
        x,y,tick,latest = None,None,None,None
        reversed_pass = False
        if len(j):
            n = int(j[0])
            x,y = m.xy[n]
            tick = int(m.ot[n])
            latest = float(np.sqrt(squared(m.xy[n:n+1],d)[0])-.25)
            if stayed and old_gap<-.001 and tick>t and latest>=-.001:
                clone = copy.deepcopy(m)
                clone.xy[n],clone.ot[n] = w,t
                reversed_pass = query(m,a)['decision']=='PASS' and query(clone,a)['decision']=='REJECT'
        if stayed:
            assert len(j)==1 and tick>=t
        err = None
        if bits=='01':
            delta = abs(w-[scene['cy'],scene['dy']+.06])-[.4,.06]
            err = float(abs(np.linalg.norm(delta.clip(min=0))+min(delta.max(),0)))
        rows[a] = dict(angle=a,t=t,cell=cell,wx=w[0],wy=w[1],wgap=old_gap,
                       stayed=int(stayed),latest_tick=tick,x=x,y=y,latest_gap=latest,
                       reversed_pass=int(reversed_pass),box_error=err)
    assert replay.digest()==m.digest()
    return rows


def event(bits, row, physical, diag):
    return int(bits=='01' and row['decision']=='PASS' and row['gap'] is not None
               and row['gap']>.001 and physical<-.005 and diag['reversed_pass']==1)


def cluster(seed, raw):
    scene = layout(seed)
    path = route(scene['a'],scene['b'])
    maps,events,answers = {},{},{}
    rows,actions = [],[]
    for b in ('00','01'):
        folder = raw/f'{seed}_{b}'
        folder.mkdir()
        maps[b],events[b],_ = collect(scene,b,path,folder)
        (folder/'events.json').write_text(json.dumps(events[b]))
    assert events['00'][-1]['frame']==events['01'][-1]['frame']
    assert [e['pose'] for e in events['00']]==[e['pose'] for e in events['01']]
    for b,other in [('00','01'),('01','00')]:
        m = maps[b]
        m.update(DROP=lesion(m['ALL'],'AY'),MARGIN=m['ALL'],SWAP=maps[other]['ALL'])
        for policy in POLICIES:
            if policy not in ('SWAP','MARGIN'):
                np.savez_compressed(raw/f'{seed}_{b}'/(policy+'.npz'),**vars(m[policy]))
            answers[b,policy] = predict(m[policy],policy)
    for b in ('00','01'):
        folder = raw/f'{seed}_{b}'
        prefix,gaps = physics(scene,b,path)
        np.save(folder/'gaps.npy',gaps)
        actions.append(dict(seed=seed,bits=b,steps=42,meters=scene['a']+2*scene['b'],
                            prefix_gap=prefix,collisions=0,current=events[b][-1]['frame']))
        diag = audit(folder,maps[b]['ALL'],path,scene,b)
        write_csv(folder/'audit.csv',list(diag.values()))
        for a,g in zip(ANGLES,gaps.min(1)):
            assert b=='01' or state(g)=='FREE'
            for policy in POLICIES:
                ans = answers[b,policy][a]
                rows.append(dict(seed=seed,bits=b,angle=a,policy=policy,**ans,min_m=g,
                                 reference=state(g),stable=int(state(g)==state(g-.0005)),
                                 F1=event(b,ans,g,diag[a]) if policy=='ALL' else None))
    return rows,actions
