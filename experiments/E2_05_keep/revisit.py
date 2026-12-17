"""Bounded deletion and coarse warnings. Test at turn completion and after a real rescan."""
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from archive import CFG, D, INTENTS, Memory, assess, compact, git, measures, payload, replay, save, sense
from door import Door, GRID

OPTIONS = {'A16':16, 'CLEAR':16, 'A12':12, 'NEAR_INDEX':12}


def nearby(index, dropped, times, eye):
    cells = np.rint(dropped/.1).astype(int)+50
    assert np.all((cells>=0)&(cells<101))
    ids = np.r_[index[:,0], cells[:,0]*101+cells[:,1]]
    ticks = np.r_[index[:,1], times]
    keys, inv = np.unique(ids,return_inverse=True)
    stamps = np.zeros(len(keys),int)
    np.maximum.at(stamps,inv,ticks)
    centers = (np.stack((keys//101,keys%101),axis=1)-50)*.1
    cost = np.sum((centers-eye)**2,axis=1)
    keep = np.lexsort((keys,-stamps,cost))[:28]
    return np.stack((keys[keep],stamps[keep]),axis=1).astype(np.uint16)


def withdraw(reduced, dropped):
    # A discarded observation should not leave an unsupported free corridor.
    # Flag cell centers up to one grid diagonal away. No persistent tombstones.
    offsets = np.stack(np.meshgrid(np.arange(-1,2),np.arange(-1,2)),axis=-1).reshape(9,2)
    cells = np.rint(dropped/.05).astype(int)+90
    candidates = cells[:,None,:]+offsets
    assert np.all((candidates>=0)&(candidates<181))
    ids = candidates[:,:,0]*181+candidates[:,:,1]
    mask = np.sum((GRID[ids]-dropped[:,None,:])**2,axis=2)<=.005+1e-12
    valid = ~np.isin(reduced.free,ids[mask])
    reduced.free,reduced.ft = reduced.free[valid], reduced.ft[valid]


def update(m,index,scan,mode,previous,intent):
    m.write(scan)
    out = compact(m,scan.eye,previous,intent,'BOTH',(600,OPTIONS[mode]))
    if mode in ('CLEAR','NEAR_INDEX'):
        lost = ~np.isin(m.cells,out.cells)
        if mode=='CLEAR':
            withdraw(out,m.xy[lost])
        else:
            index = nearby(index,m.xy[lost],m.ot[lost],scan.eye)
    assert payload(out)+index.nbytes<=7648
    return out,index


def rescan(params, folder):
    # Offline generator only. No dimensions or scene IDs enter online update or query.
    room = Door(float(params['x']),float(params['half_width']))
    frames = []
    try:
        sign = int(params['turn'])
        room.move(0.,0.,sign*np.deg2rad(135))
        for i in range(8,-1,-1):
            frame = {k:np.asarray(v) for k,v in room.sample((0.,0.,sign*np.deg2rad(15*i))).items()}
            frames.append(frame)
    finally:
        room.close()
    np.savez_compressed(folder,**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    return [sense(f,16+t) for t,f in enumerate(frames)]


def evaluate(scans, intent, mode, episode):
    m,index = Memory(),np.empty((0,2),np.uint16)
    previous = np.array([1.,0.])
    rows, events = [], []
    for t,s in enumerate(scans):
        if t:
            delta = s.eye-scans[t-1].eye
            if np.linalg.norm(delta)>1e-6:
                previous = delta/np.linalg.norm(delta)
        start = perf_counter_ns()
        m,index = update(m,index,s,mode,previous,intent if t>=6 else ())
        ns = perf_counter_ns()-start
        events.append(dict(episode=episode,hint=intent[1],policy=mode,t=t,ns=ns,free=len(m.free),
                           surface=len(m.cells),hints=len(index),total=payload(m)+index.nbytes,
                           snapshot=m.digest(),keys=index.tolist()))
        if t not in (15,24):
            continue
        before = m.digest(),index.tobytes()
        answers = {}
        method = 'C12' if mode=='NEAR_INDEX' else 'A16'
        for a in D:
            start = perf_counter_ns()
            q = assess(m,index,a,method)
            ns = perf_counter_ns()-start
            answers[a] = q
            rows.append(dict(episode=episode,hint=intent[1],angle=a,offered=a in intent,t=t,
                             policy=mode,ns=ns,snapshot=before[0],**q))
        assert all(assess(m,index,a,method)==answers[a] for a in reversed(D))
        assert before==(m.digest(),index.tobytes())
    return rows,events


def run(src, reference):
    now = lambda: datetime.now(timezone.utc)
    assert __debug__ and json.loads((src/'input_manifest.json').read_text())['seeds']==CFG['dev']
    out = Path('outputs/E2_05_D07')/now().strftime('run_%Y%m%d_%H%M%S_%f')
    env = dict(start=now().isoformat(), device='CPU', python=sys.version, numpy=np.__version__,
               platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    raw = out/'raw'
    raw.mkdir(parents=True)
    print(out,flush=True)
    save(out/'config.json',dict(source=str(src),reference=str(reference),free=600,options=OPTIONS,
                                hint_grid=.1,clear_radius2=.005,rule='BOTH',issue=6,intents=INTENTS,
                                seeds=CFG['dev'],rescan_degrees=135,frames_added=9))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B experiments/E2_05_keep/revisit.py '+str(src)+' '+str(reference)+'\n')
    rows,steps = [],[]
    params = list(csv.DictReader(open(src/'execution.csv')))
    paths = []
    for scene in params:
        episode = scene['episode']
        p = src/'raw'/episode
        paths.extend([p/'frames.npz',p/'events.json'])
        scans = replay(p)+rescan(scene,raw/(episode+'.npz'))
        for intent in INTENTS:
            for policy in OPTIONS:
                batch,events = evaluate(scans,intent,policy,episode)
                rows.extend(batch)
                steps.extend(events)
    old = {(r['episode'],int(r['hint']),int(r['angle']),r['policy']):r
           for r in csv.DictReader(open(reference/'results.csv'))}
    assert len(rows)==len({(r['episode'],r['hint'],r['angle'],r['policy'],r['t']) for r in rows})==3744
    for r in rows:
        k = (r['episode'],r['hint'],r['angle'])
        paired = old[(*k,'A16')]
        if r['t']==15 and r['policy'] in ['A16','A12']:
            base = old[(*k,r['policy'])]
            assert r['decision']==base['decision'] and r['snapshot']==base['snapshot']
        r.update(reference=float(paired['reference']),truth=paired['truth'],full=paired['full'])
    with (out/'results.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    scores = {}
    for policy in OPTIONS:
        logs = [s for s in steps if s['policy']==policy]
        for t in (15,24):
            for offered in (True,False):
                rs = [r for r in rows if r['policy']==policy and r['offered']==offered and r['t']==t]
                scores[f'{policy}-{t}-{offered}'] = dict(**measures(rs),triggers=sum(r['trigger'] for r in rs),
                    peak=max(s['total'] for s in logs),update_ns=float(np.median([s['ns'] for s in logs])))
    save(out/'metrics.json',scores)
    save(raw/'steps.json',steps)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),episodes=12,unique=True,order_invariant=True,
                                d06_reproduced=936,additional_frames=108))
    save(out/'input_manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [reference/'results.csv',src/'execution.csv']+paths})
    save(out/'environment_report.json',dict(env,end=now().isoformat()))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
