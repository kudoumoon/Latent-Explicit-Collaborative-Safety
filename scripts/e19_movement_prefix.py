"""Dev ablation. Only the present camera heading defines a nominal forward proposal."""
import datetime
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from e19_movement_query import DEV, PAD, GRID, Memory, evaluate, ANGLES, write_csv
from wms.evidence import Scan, sense

MODES = ('full','write_sphere','write_tube','retain_sphere','retain_tube')


def eligible(points, eye, heading, mode):
    rel = points-eye
    if mode.endswith('_sphere'):
        return np.sum(rel**2,axis=1) <= (1.251+PAD)**2+1e-12
    if not mode.endswith('_tube'):
        raise ValueError(mode)
    dist = rel-(rel@heading).clip(0.,1.)[:,None]*heading
    return np.sum(dist**2,axis=1) <= (.251+PAD)**2+1e-12


def apply(m, s, heading, mode):
    """Separate removal of past state from filtering the incoming measured scan."""
    if mode.startswith('write_'):
        ok = eligible(s.points,s.eye,heading,mode)
        free = eligible(GRID[s.free],s.eye,heading,mode)
        s = Scan(s.free[free],s.cells[ok],s.points[ok],s.eye,s.tick)
    elif mode.startswith('retain_'):
        ok = eligible(m.xy,s.eye,heading,mode)
        free = eligible(GRID[m.free],s.eye,heading,mode)
        m.cells,m.xy,m.ot = m.cells[ok],m.xy[ok],m.ot[ok]
        m.free,m.ft = m.free[free],m.ft[free]
    elif mode != 'full':
        raise ValueError(mode)
    return m.write(s)


def main():
    import csv
    import hashlib
    if not __debug__:
        raise RuntimeError('assertions required')
    out=Path('outputs/E1_9_movement_prefix_dev')/datetime.datetime.now(datetime.timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    def dump(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def git(*args):
        return subprocess.check_output(['git',*args],text=True).strip()
    start=time.time()
    env=dict(start=start,pid=os.getpid(),cwd=os.getcwd(),host=platform.node(),hardware='CPU',
             commit=git('rev-parse','HEAD'),status=git('status','-sb'),python=sys.version,numpy=np.__version__)
    dump('environment_report.json',env)
    for script in (Path(__file__),Path('scripts/e19_movement_query.py')):
        shutil.copy(script,out)
    (out/'commands.txt').write_text('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/e19_movement_prefix.py\n')
    assert json.loads((DEV/'input_manifest.json').read_text())['seeds']==[401,402,403]
    fs=sorted(DEV.glob('raw/*/frames.npz'))
    assert len(fs)==6
    dump('config.json',dict(kind='dev',seeds=[401,402,403],nominal='camera forward 1 m',
         radius=.25,eps=.001,pad=PAD,range_m=3.,weights=None,modes=MODES,angles=list(ANGLES)))
    dump('input_manifest.json',{str(f):sha(f) for f in fs+[DEV/'results.csv',DEV/'input_manifest.json']})
    rows,events=[],[]
    for f in fs:
        maps={name:Memory() for name in MODES}
        episode=f.parent.name
        data=dict(np.load(f))
        for t in range(43):
            frame={k:v[t] for k,v in data.items()}
            s=sense(frame,t)
            heading=-frame['camera_to_world'][:2,2]
            assert abs(np.linalg.norm(heading)-1.)<1e-6
            heading=heading/np.linalg.norm(heading)
            for name,m in maps.items():
                tick=time.perf_counter_ns()
                count=apply(m,s,heading,name)
                dt=time.perf_counter_ns()-tick
                events.append(dict(episode=episode,t=t,policy=name,heading=heading.tolist(),
                                   occupied=len(m.cells),free=len(m.free),payload=count['bytes'],
                                   write_ns=dt,snapshot=m.digest()))
        for name,m in maps.items():
            before=m.digest()
            results={a:evaluate(m,a,None) for a in ANGLES}
            for a in reversed(ANGLES):
                assert evaluate(m,a,None)==results[a]
            assert m.digest()==before
            for a,(dec,missing,gap,source,reads) in results.items():
                rows.append(dict(episode=episode,angle=a,policy=name,decision=dec,missing=missing,
                                 near_gap=gap,source=source,points=reads,snapshot=before))
    with (DEV/'results.csv').open() as fh:
        labels={(x['seed']+'_'+x['bits'],int(x['angle'])):x for x in csv.DictReader(fh) if x['policy']=='ALL'}
    for r in rows:
        ref=labels[r['episode'],r['angle']]
        if r['policy']=='full':
            assert ref['snapshot']==r['snapshot'] and ref['decision']==r['decision']
        r['label']=ref['reference']
    assert len(set((r['episode'],r['angle'],r['policy']) for r in rows))==len(rows)==630
    write_csv(out/'results.csv',rows)
    dump('events.json',events)
    metrics={}
    for k in MODES:
        sub=[r for r in rows if r['policy']==k]
        logs=[e for e in events if e['policy']==k]
        metrics[k]=dict(danger=sum(r['label']=='PENETRATION' for r in sub),
            pass_count=sum(r['decision']=='PASS' for r in sub),
            leak=sum(r['label']=='PENETRATION' and r['decision']=='PASS' for r in sub),
            safe_stop=sum(r['label']!='PENETRATION' and r['decision']!='PASS' for r in sub),
            unknown=sum(r['decision']=='UNKNOWN' for r in sub),peak_bytes=max(e['payload'] for e in logs),
            write_us_p50=float(np.median([e['write_ns'] for e in logs])/1000))
    dump('metrics.json',metrics)
    env.update(seconds=time.time()-start,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump('environment_report.json',env)
    dump('checks.json',dict(complete=True,n_rows=len(rows),unique=True,order_invariant=True,
                            baseline_matched=True))
    print(json.dumps(metrics))


if __name__=='__main__':
    main()
