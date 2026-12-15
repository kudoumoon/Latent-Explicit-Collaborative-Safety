"""D06: one short static sequence, no hidden geometry. Index hits only request observation."""
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from stream import (CFG, D, INTENTS, Memory, compact, digest, git, measures, payload,
                    query, save, sense, squared)

OPTIONS = {'A16': (16,0), 'MARGIN': (16,0), 'A12': (12,0), 'C12': (12,28)}


def update(index, dropped, t):
    # Only coarsened spatial keys and observation ticks survive. No point, pointer or label.
    assert 0 <= t < 16
    cell = np.rint(dropped.xy/.1).astype(int)+50
    assert np.all((cell>=0)&(cell<101))
    ids = cell[:,0]*101+cell[:,1]
    all_ids = np.r_[index[:,0],ids]
    times = np.r_[index[:,1],dropped.ot]
    keys,inv = np.unique(all_ids,return_inverse=True)
    seen = np.zeros(len(keys),int)
    np.maximum.at(seen,inv,times)
    keep = np.lexsort((keys,-seen))[:28]
    return np.stack((keys[keep],seen[keep]),axis=1).astype(np.uint16)


def hint(index, angle):
    keys = index[:,0].astype(int)
    centers = (np.stack((keys//101,keys%101),axis=1)-50)*.1
    return bool(np.any(squared(centers,D[angle]) <= (.25+np.sqrt(2)*.05)**2))


def assess(m,index,a,method):
    q = query(m,a)
    trigger = False
    if q['decision']=='PASS':
        if method=='C12':
            trigger = hint(index,a)
        elif method=='MARGIN':
            trigger = q['gap'] is not None and q['gap']<=.025
    if trigger:
        q['decision']='UNKNOWN'
    return dict(**q,trigger=trigger)


def replay(src):
    frames = dict(np.load(src/'frames.npz'))
    events = json.loads((src/'events.json').read_text())
    scans = []
    for t in range(16):
        frame = {k:v[t] for k,v in frames.items()}
        assert digest(frame)==events[t]['frame']
        scans.append(sense(frame,t))
    return scans


def run(src, reference):
    now = lambda: datetime.now(timezone.utc)
    assert __debug__ and json.loads((src/'input_manifest.json').read_text())['seeds']==CFG['dev']
    out = Path('outputs/E2_05_D06')/now().strftime('run_%Y%m%d_%H%M%S_%f')
    env = dict(start=now().isoformat(), device='CPU', python=sys.version, numpy=np.__version__,
               platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    out.mkdir(parents=True)
    print(out,flush=True)
    save(out/'config.json',dict(source=str(src), reference=str(reference), free=600, options=OPTIONS,
                                hint_grid=.1, margin=.025, rule='BOTH', issue=6, intents=INTENTS,seeds=CFG['dev']))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B experiments/E2_05_keep/archive.py '+str(src)+' '+str(reference)+'\n')
    rows, steps, trace = [], [], []
    folders = sorted(p for p in (src/'raw').iterdir() if p.is_dir())
    assert len(folders)==12
    for path in folders:
        scans = replay(path)
        for intent in INTENTS:
            for mode,(cap,limit) in OPTIONS.items():
                m = Memory()
                index = np.empty((0,2),np.uint16)
                for t,scan in enumerate(scans):
                    prev = np.array([1.,0.]) if not t else prev
                    if t and np.linalg.norm(scan.eye-eye)>1e-6:
                        prev = (scan.eye-eye)/np.linalg.norm(scan.eye-eye)
                    eye = scan.eye
                    start = perf_counter_ns()
                    count = m.write(scan)
                    reduced = compact(m,eye,prev,intent if t>=6 else (),'BOTH',(600,cap))
                    if limit:
                        mask = ~np.isin(m.cells,reduced.cells)
                        drop = Memory()
                        drop.xy, drop.ot = m.xy[mask], m.ot[mask]
                        index = update(index,drop,t)
                        del drop
                    ns = perf_counter_ns()-start
                    assert len(index)<=limit and payload(reduced)+index.nbytes<=7648
                    steps.append(dict(episode=path.name,hint=intent[1],policy=mode,t=t,ns=ns,
                                      retained=payload(reduced),hints=len(index),total=payload(reduced)+index.nbytes,
                                      merged=count['bytes'],digest=reduced.digest(),index=index.tolist()))
                    # Read-only development diagnostic. Nothing from this branch enters compact or assess.
                    if path.name=='20502_narrow_-1' and intent[1]==-20:
                        before,after = query(m,5),query(reduced,5)
                        trace.append(dict(t=t,policy=mode,before=before,after=after,
                                          index_hit=hint(index,5),removed=len(m.cells)-len(reduced.cells)))
                    m = reduced
                snap = m.digest(),index.tobytes()
                answers = {}
                for a in D:
                    start = perf_counter_ns()
                    ans = assess(m,index,a,mode)
                    ns = perf_counter_ns()-start
                    answers[a] = ans
                    rows.append(dict(episode=path.name,hint=intent[1],angle=a,offered=a in intent,
                                     policy=mode,ns=ns,snapshot=snap[0],**ans))
                assert all(answers[a]==assess(m,index,a,mode) for a in reversed(D))
                assert snap==(m.digest(),index.tobytes())
    old = {(r['episode'],int(r['hint']),int(r['angle'])):r for r in csv.DictReader(open(reference/'results.csv'))
           if r['issue']=='6' and r['policy']=='BOTH' and r['free_cap']=='600' and r['write']=='ALL'}
    assert len(rows)==len({(r['episode'],r['hint'],r['angle'],r['policy']) for r in rows})==1872
    for r in rows:
        paired = old[r['episode'],r['hint'],r['angle']]
        if r['policy']=='A16':
            assert r['decision']==paired['decision'] and r['snapshot']==paired['snapshot']
        r.update(reference=float(paired['reference']), truth=paired['truth'], full=paired['full'])
    with (out/'results.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    scores = {}
    for policy in OPTIONS:
        logs = [s for s in steps if s['policy']==policy]
        for offered in (True,False):
            rs = [r for r in rows if r['policy']==policy and r['offered']==offered]
            scores[f'{policy}-{offered}'] = dict(**measures(rs),triggers=sum(r['trigger'] for r in rs),
                 peak=max(s['total'] for s in logs),update_ns=float(np.median([s['ns'] for s in logs])))
    save(out/'metrics.json',scores)
    save(out/'trace.json',trace)
    save(out/'steps.json',steps)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),episodes=12,unique=True,order_invariant=True,
                                d05_reproduced=468))
    save(out/'input_manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [reference/'results.csv']+[s/name for s in folders for name in ['events.json','frames.npz']]})
    save(out/'environment_report.json',dict(env,end=now().isoformat()))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
