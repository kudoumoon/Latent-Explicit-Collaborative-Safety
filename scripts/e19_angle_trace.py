"""Post-search diagnostic, no changes to decisions. Inputs are development data.
Usage: PYTHONPATH=src:experiments/E1_9_cross python scripts/e19_angle_trace.py RUN
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from cross import CrossRoom, layout
from wms.camera import backproject
from wms.evidence import GRID, Memory, sense
from wms.sweep import state

run=Path(sys.argv[1])
out=run/'trace'
out.mkdir()
src=Path(json.loads((run/'job.json').read_text())['root'])/'raw'


def save(name,rows):
    with (out/name).open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def gaps(points,d,length):
    return np.linalg.norm(points-(points@d).clip(0,length)[:,None]*d,axis=1)-.25


def best(points,d,length):
    if not len(points):
        return np.inf
    return gaps(points,d,length).min()


traces=[]
summaries=[]
for row in csv.DictReader((run/'cpu_check/selected.csv').open()):
    key=row['key']
    seed,bits,policy=key.split('_')
    raw=src/f'{seed}_{bits}'
    length=float(row['length'])
    d=np.array([float(row['x']),float(row['y'])])/length
    frames=dict(np.load(raw/'frames.npz'))
    m=Memory()
    before=[]
    kept=[]
    for i in range(43):
        frame={k:v[i] for k,v in frames.items()}
        scan=sense(frame,i)
        mask=np.zeros_like(frame['valid'])
        mask[36]=frame['valid'][36]
        points=backproject(dict(frame,valid=mask),stride=1)['points'][:,:2]
        points=points[np.linalg.norm(points-scan.eye,axis=1)<=3.]
        if policy=='TWO' and i not in [0,21,42]:
            scan=type(scan)(np.empty(0,int),np.empty(0,int),np.empty((0,2)),scan.eye,i)
            points=points[:0]
        stats=m.write(scan)
        before.append(best(points,d,length))
        kept.append(best(scan.points,d,length))
        traces.append(dict(key=key,t=i,before_cell=before[-1],within_frame=kept[-1],
                           accumulated=best(m.xy,d,length),removed=stats['cells']['removed']))
    with np.load(raw/(policy+'.npz')) as archived:
        assert all(np.array_equal(x,archived[k]) for k,x in vars(m).items())
    final=best(m.xy,d,length)
    assert abs(final-float(row['observed']))<1e-10
    summaries.append(dict(key=key,reference=row['reference'],raw=min(before),raw_tick=np.argmin(before),
                          scan=min(kept),scan_tick=np.argmin(kept),final=final,
                          final_tick=m.ot[gaps(m.xy,d,length).argmin()]))
save('stages.csv',summaries)
save('frames.csv',traces)
room=CrossRoom(layout(403),'01')
checks=[]
try:
    m=dict(np.load(src/'403_01/ALL.npz'))
    for angle in [50.,50.5,50.9,51.,51.5,52.]:
        d=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        for length in [.95,.975,1.,1.01,1.025,1.05]:
            observed=best(m['xy'],d,length)
            missing=np.setdiff1d(np.flatnonzero(gaps(GRID,d,length)<=2e-12),m['free'])
            decision='REJECT' if state(observed)=='PENETRATION' else ('UNKNOWN' if len(missing) else 'PASS')
            physical=min(room.gap(*(u*d)) for u in np.linspace(0,length,int(np.ceil(length/.00025))+1))
            checks.append(dict(angle=angle,length=length,observed=observed,missing=len(missing),
                               decision=decision,physical=physical,reference=state(physical)))
finally:
    room.close()
save('neighborhood.csv',checks)
print('penetrations among selected cases',sum(x['reference']=='PENETRATION' for x in summaries))
print('neighborhood leaks',sum(x['decision']=='PASS' and x['reference']=='PENETRATION' for x in checks))
