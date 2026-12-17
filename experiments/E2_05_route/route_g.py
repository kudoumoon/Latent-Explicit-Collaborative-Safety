"""E2.05-G1. Inputs to the online loop are measurements and proposed directions only."""
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'E2_05_keep'))
from revisit import Door, D, INTENTS, Memory, assess, compact, update, save, sense, measures
from door import digest, state
from score import interval

CFG=json.loads((HERE/'config.json').read_text())
POLICIES=CFG['policies']
BASELINES=('PREVIOUS','UNION')


def simulate(scans, policy, intent, episode):
    memory,index=Memory(),np.empty((0,2),np.uint16)
    previous=np.array([1.,0.])
    records,events=[],[]
    for t,scan in enumerate(scans):
        if t:
            delta=scan.eye-scans[t-1].eye
            if np.linalg.norm(delta)>1e-6:
                previous=delta/np.linalg.norm(delta)
        proposal=intent if t>=6 else ()
        start=perf_counter_ns()
        if policy in ('CLEAR','NEAR_INDEX','BOTH','ORIGINAL'):
            mode='A16' if policy in ('BOTH','ORIGINAL') else policy
            memory,index=update(memory,index,scan,mode,previous,proposal)
        else:
            memory.write(scan)
            memory=compact(memory,scan.eye,previous,proposal,policy,(600,16))
        ns=perf_counter_ns()-start
        total=sum(v.nbytes for v in vars(memory).values())+index.nbytes
        assert total<=7648
        events.append(dict(t=t,policy=policy,hint=intent[1],ns=ns,total=total,
                           snapshot=memory.digest(),keys=index.tolist()))
        if t not in (15,24):
            continue
        before=memory.digest(),index.tobytes()
        mode='C12' if policy=='NEAR_INDEX' else 'A16'
        result={}
        for a in D:
            start=perf_counter_ns()
            q=assess(memory,index,a,mode)
            ns=perf_counter_ns()-start
            result[a]=q
            records.append(dict(episode=episode,hint=intent[1],angle=a,offered=a in intent,t=t,
                                policy=policy,ns=ns,snapshot=before[0],**q))
        assert all(result[a]==assess(memory,index,a,mode) for a in reversed(D))
        assert before==(memory.digest(),index.tobytes())
    return records,events


def path(y):
    return [(min(0,t-6)*.12,y*(max(0,6-t)/6)) for t in range(25)]


def observe(x,width,y,sign,folder):
    room=Door(x,width)
    frames=[]
    try:
        for t,xy in enumerate(path(y)):
            yaw=sign*np.deg2rad(15*max(0,min(t-6,24-t)))
            frames.append({k:np.asarray(v) for k,v in room.sample((*xy,yaw)).items()})
    finally:
        room.close()
    np.savez_compressed(folder/'frames.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    old=[sense(f,t) for t,f in enumerate(frames)]
    calibrated=[]
    for t,f in enumerate(frames):
        k=f['K'].copy()
        k[0,2]=48.
        calibrated.append(sense(dict(f,K=k),t))
    return old,calibrated,digest(frames[15])


def labels(x,width,y):
    room=Door(x,width)
    try:
        prefix=np.array([[room.gap(*pt) for pt in np.linspace(a,b,131)] for a,b in zip(path(y)[:6],path(y)[1:7])])
        gaps=np.array([[room.gap(*pt) for pt in np.linspace([0.,0.],d,1001)] for d in D.values()])
        assert prefix.min()>0 and np.isfinite(prefix).all() and np.isfinite(gaps).all()
        return prefix,gaps
    finally:
        room.close()


def compare(a,b):
    assert a.keys()==b.keys()
    harm,gain,stops,released=0,0,0,0
    for k,r in a.items():
        alt=b[k]
        assert r['reference']==alt['reference']
        allow=r['decision']=='PASS'
        other=alt['decision']=='PASS'
        if r['truth']=='PENETRATION':
            harm+=int(allow and not other)
            gain+=int(not allow and other)
        else:
            stops+=int(other and not allow)
            released+=int(allow and not other)
    return dict(new_leak=harm,saved=gain,new_stop=stops,released=released,
                net=released-stops,hit=int(not harm and released-stops>=2))


def layout(seed,rows):
    data={}
    for r in rows:
        data.setdefault((r['policy'],r['t']),{})[r['episode'],r['hint'],r['angle']]=r
    assert len(data)==14 and all(len(x)==156 for x in data.values())
    result=dict(seed=seed)
    for p in POLICIES:
        for a,b in [('BOTH',p),(p,'BOTH')]:
            if a==b:
                continue
            for name,value in compare(data[a,15],data[b,15]).items():
                result[f'{a}_{b}_{name}']=value
        for name,value in compare(data[p,24],data[p,15]).items():
            result[f'{p}_rescan_{name}']=value
    result['event']=int(all(result[f'BOTH_{b}_hit'] for b in BASELINES))
    result['reverse']=int(all(result[f'{b}_BOTH_hit'] for b in BASELINES))
    return result


def aggregate(rows,clusters,formal):
    paired={k:sum(r[k] for r in clusters) for k in clusters[0] if k!='seed'}
    k=paired['event']
    lo,hi=interval(k,len(clusters))
    outcome='SUPPORTED' if lo>.1 else 'REFUTED' if hi<.1 else 'INCONCLUSIVE'
    bygroup={}
    for r in rows:
        key=f"{r['policy']}-{r['t']}-{r['offered']}"
        bygroup.setdefault(key,[]).append(r)
    groups={key:dict(**measures(g),peak=max(r['peak'] for r in g),
                     update_episode_ns=median(r['update_ns'] for r in g)) for key,g in bygroup.items()}
    return dict(hypotheses=dict(G1=dict(hits=k,n=len(clusters),ci=[lo,hi],
                     outcome=outcome if formal else 'DEVELOPMENT')),paired=paired,groups=groups)


def cluster(seed,raw,dev):
    rng=np.random.default_rng(seed)
    x,narrow,wide=(rng.uniform(a,b) for a,b in [(.72,.87),(.30,.40),(.57,.68)])
    y=0. if dev else rng.uniform(-.24,.24)
    matched={}
    executions,rows=[],[]
    for door,width in [('narrow',narrow),('wide',wide)]:
        cases=[]
        for sign in [-1,1]:
            episode=f'{seed}_{door}_{sign}'
            folder=raw/episode
            folder.mkdir()
            old,new,frame=observe(x,width,y,sign,folder)
            assert matched.setdefault(sign,frame)==frame
            events,records=[],[]
            for p in POLICIES:
                prefixes={}
                scans=old if p=='ORIGINAL' else new
                for intent in INTENTS:
                    batch,steps=simulate(scans,p,intent,episode)
                    for e in steps[:6]:
                        initial=e['snapshot'],e['keys']
                        assert prefixes.setdefault(e['t'],initial)==initial
                    if dev:
                        check,history=simulate(scans,p,(intent[2],intent[1],intent[0],intent[1]),episode)
                        assert [{k:v for k,v in e.items() if k!='ns'} for e in batch+steps]==[
                               {k:v for k,v in e.items() if k!='ns'} for e in check+history]
                    peak=max(e['total'] for e in steps)
                    records.extend(dict(seed=seed,**r,peak=peak,update_ns=sum(e['ns'] for e in steps)) for r in batch)
                    events.extend(steps)
            save(folder/'events.json',events)
            cases.append((episode,frame,sign,records))
        prefix,gaps=labels(x,width,y)
        np.savez_compressed(raw/f'{seed}_{door}.npz',prefix=prefix,labels=gaps)
        for episode,frame,sign,records in cases:
            executions.append(dict(seed=seed,episode=episode,x=x,half_width=width,y=y,sign=sign,
                frame15=frame,prefix_gap=float(prefix.min()),prefix_m=float(np.hypot(.72,y)),turn=135*sign,
                rescan=-135*sign,rescan_seconds=1.8,collisions=0,executed_candidate=0))
            for r in records:
                ref=float(gaps[CFG['angle'].index(r['angle'])].min())
                rows.append(dict(**r,reference=ref,truth=state(ref)))
    return rows,executions,layout(seed,rows)
