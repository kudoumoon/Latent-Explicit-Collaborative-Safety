"""D13. Does an extra direction need to come from actual translation? Development only."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import platform
import sys
from time import perf_counter_ns

import numpy as np
import pybullet as p

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_route'))
from route_g import Door, INTENTS, Memory, D, compact, assess, measures, path, save, sense, state, digest
from revisit import git

POLICIES=['PREVIOUS_PLUS','INITIAL_PLUS','REFLECT_PLUS','UNION']
SEEDS=list(range(205901,205913))


def room(x,w,offset):
    obj=Door(x,w)
    for body in obj.solids[-2:]:
        pos,q=p.getBasePositionAndOrientation(body,physicsClientId=obj.client)
        p.resetBasePositionAndOrientation(body,[pos[0],pos[1]+offset,pos[2]],q,physicsClientId=obj.client)
    return obj


def comparator(delta,initial,policy):
    if policy=='INITIAL_PLUS':
        return initial
    if policy=='REFLECT_PLUS':
        return 2*(delta@initial)*initial-delta
    if policy not in ('PREVIOUS_PLUS','UNION'):
        raise ValueError(policy)
    return delta


def decide(scans,initial,policy,intent):
    m=Memory()
    previous=initial.copy()
    events=[]
    for t,s in enumerate(scans):
        if t:
            delta=s.eye-scans[t-1].eye
            if np.linalg.norm(delta)>1e-6:
                previous=delta/np.linalg.norm(delta)
        start=perf_counter_ns()
        extra=previous if t<6 else comparator(previous,initial,policy)
        m.write(s)
        m=compact(m,s.eye,extra,intent if t>=6 else (),'UNION' if policy=='UNION' else 'BOTH',(600,16))
        ns=perf_counter_ns()-start
        size=sum(x.nbytes for x in vars(m).values())
        assert size<=7648
        events.append(dict(t=t,total=size,ns=ns,extra=extra.tolist(),snapshot=m.digest()))
    snap=m.digest()
    idx=np.empty((0,2),np.uint16)
    answers={}
    rows=[]
    for a in D:
        start=perf_counter_ns()
        q=assess(m,idx,a,'A16')
        ns=perf_counter_ns()-start
        answers[a]=q
        rows.append(dict(angle=a,policy=policy,hint=intent[1],offered=a in intent,ns=ns,**q,
                         snapshot=snap,update_ns=sum(x['ns'] for x in events)))
    assert all(assess(m,idx,a,'A16')==answers[a] for a in reversed(D)) and m.digest()==snap
    return rows,events


def cluster(seed,raw):
    rng=np.random.default_rng(seed)
    x,w,y=rng.uniform(.72,.87),rng.uniform(.30,.68),rng.uniform(-.24,.24)
    shift=float(rng.choice([-1.,1.]))*rng.uniform(.12,.20)
    pairs={}
    data,exe=[],[]
    for center,offset in [('middle',0.),('side',shift)]:
        pending=[]
        for sign in (-1,1):
            episode=f'{seed}_{center}_{sign}'
            folder=raw/episode
            folder.mkdir()
            sim=room(x,w,offset)
            frames=[]
            try:
                for t,xy in enumerate(path(y)[:16]):
                    yaw=sign*np.deg2rad(15*max(t-6,0))
                    frames.append({k:np.asarray(v) for k,v in sim.sample((*xy,yaw)).items()})
            finally:
                sim.close()
            np.savez_compressed(folder/'frames.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
            assert pairs.setdefault(sign,digest(frames[-1]))==digest(frames[-1])
            scans=[]
            for t,frame in enumerate(frames):
                k=frame['K'].copy()
                k[0,2]=48.
                scans.append(sense(dict(frame,K=k),t))
            initial=-frames[0]['camera_to_world'][:2,2]
            prefix={}
            logs={}
            for intent in INTENTS:
                for policy in POLICIES:
                    rows,events=decide(scans,initial,policy,intent)
                    logs[f'{intent[1]}-{policy}']=events
                    for e in events[:6]:
                        assert prefix.setdefault(e['t'],e['snapshot'])==e['snapshot']
                    pending.extend(dict(episode=episode,center=center,seed=seed,**r) for r in rows)
            save(folder/'events.json',logs)
            exe.append(dict(seed=seed,episode=episode,x=x,half_width=w,offset=offset,y=y,sign=sign,
                            frame=pairs[sign],executed_candidate=0))
        sim=room(x,w,offset)
        try:
            walk=np.array([[sim.gap(*p) for p in np.linspace(a,b,131)] for a,b in zip(path(y)[:6],path(y)[1:7])])
            gaps=np.array([[sim.gap(*p) for p in np.linspace([0.,0.],v,1001)] for v in D.values()])
            assert np.isfinite(gaps).all() and walk.min()>0
        finally:
            sim.close()
        np.savez_compressed(raw/f'{seed}_{center}.npz',prefix=walk,gaps=gaps)
        for r in pending:
            gap=float(gaps[list(D).index(r['angle'])].min())
            data.append(dict(**r,truth=state(gap),reference=gap))
    return data,exe


def main():
    now=lambda:datetime.now(timezone.utc).isoformat()
    out=Path('outputs/E2_05_D13')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    raw=out/'raw'
    raw.mkdir(parents=True)
    print(out,flush=True)
    env=dict(start=now(),device='CPU',python=sys.version,numpy=np.__version__,
             platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    save(out/'config.json',dict(seeds=SEEDS,policy=POLICIES,intents=INTENTS,cap=[600,16],offset_m=[.12,.20]))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B scripts/e205_direction_control.py\n')
    rows,exe=[],[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch,executed in pool.map(cluster,SEEDS,[raw]*len(SEEDS)):
            rows.extend(batch)
            exe.extend(executed)
    assert len(rows)==len({(r['episode'],r['hint'],r['angle'],r['policy']) for r in rows})==7488
    for name,records in [('results',rows),('execution',exe)]:
        with (out/(name+'.csv')).open('x') as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    groups={}
    for p in POLICIES:
        for center in ['middle','side']:
            g=[r for r in rows if r['policy']==p and r['center']==center]
            groups[p+'-'+center]=dict(**measures(g),episode_ns=float(np.median([r['update_ns'] for r in g])))
    save(out/'metrics.json',groups)
    save(out/'checks.json',dict(complete=True,episodes=len(exe),rows=len(rows),matched=True,common_prefix=True))
    save(out/'environment_report.json',dict(env,end=now()))


if __name__=='__main__':
    main()
