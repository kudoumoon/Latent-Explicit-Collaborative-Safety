"""Development only. Fixed P3 maps, isolate query footprint from writing/retention."""
import csv
import datetime
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/E1_9_corner'))
from corner import ANGLES, D, GRID, Memory, query, squared, write_csv
from wms.evidence import STEP

DEV = Path('outputs/E1_9_corner_dev/run_20261214_192507_531257')
REACH = .25 + .001
PAD = STEP / np.sqrt(2)
METHODS = ('full','sphere','tube','unpadded')


def select(angle, method):
    """IDs are sorted. For a point rounded to nearest grid centre, error <= half diagonal."""
    if method == 'full':
        return None
    if method == 'sphere':
        return np.flatnonzero(np.sum(GRID**2,axis=1) <= (1.+REACH+PAD)**2+1e-12)
    if method not in ('tube','unpadded'):
        raise ValueError(method)
    radius = REACH + (PAD if method == 'tube' else 0.)
    return np.flatnonzero(squared(GRID,D[angle]) <= radius**2+1e-12)


def restricted(m, keys):
    if keys is None:
        return m
    pos = np.searchsorted(m.cells,keys)
    valid = pos < len(m.cells)
    take = pos[valid]
    take = take[m.cells[take] == keys[valid]]
    view = Memory()
    view.free,view.ft = m.free,m.ft
    view.cells,view.xy,view.ot = m.cells[take],m.xy[take],m.ot[take]
    return view


def evaluate(m, angle, keys):
    v = restricted(m,keys)
    q = query(v,angle)
    # Far distances are censored, never promoted to a measured clearance.
    hit = q['gap'] is not None and q['gap'] <= .001
    return (q['decision'],q['missing'],q['gap'] if hit else None,
            q['source'] if hit else None,len(v.cells))


def summarize(rows):
    def stats(part):
        return dict(queries=len(part),occupied_reads=sum(x['reads'] for x in part),
                    threshold_mismatch=sum(x['mismatch'] for x in part),
                    decision_mismatch=sum(x['changed'] for x in part),
                    dangerous_pass=sum(x['danger'] and x['decision']=='PASS' for x in part),
                    safe_stop=sum(not x['danger'] and x['decision']!='PASS' for x in part),
                    median_us=float(np.median([x['ns'] for x in part])/1000))
    return {method:stats([r for r in rows if r['method']==method]) for method in METHODS}


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    start=time.monotonic()
    out=Path('outputs/E1_9_movement_query_dev')/datetime.datetime.now(datetime.timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    shutil.copy(__file__,out)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    def dump(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def git(*args):
        return subprocess.check_output(['git',*args],text=True).strip()
    env=dict(commit=git('rev-parse','HEAD'),status=git('status','-sb'),host=platform.node(),
             python=sys.version,numpy=np.__version__,device='CPU',pid=os.getpid(),weights=None,
             cwd=os.getcwd(),start=time.time(),source=sha(Path(__file__)))
    dump('environment_report.json',env)
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/e19_movement_query.py\n')
    assert json.loads((DEV/'input_manifest.json').read_text())['seeds']==[401,402,403]
    files=sorted(DEV.glob('raw/*/ALL.npz'))
    assert len(files)==6
    dump('input_manifest.json',{str(f):sha(f) for f in files+[DEV/'results.csv',DEV/'input_manifest.json']})
    dump('config.json',dict(seeds=[401,402,403],methods=METHODS,angles=list(ANGLES),pad_m=PAD,
                            reach_m=REACH,grid_m=STEP,length_m=1.,kind='development',loops=11))
    pre=time.perf_counter_ns()
    sphere=select(41,'sphere')
    keys={(a,k):sphere if k=='sphere' else select(a,k) for a in ANGLES for k in METHODS}
    setup=time.perf_counter_ns()-pre
    rows=[]
    for f in files:
        m=Memory()
        with np.load(f) as z:
            for name in vars(m):
                setattr(m,name,z[name])
        before=m.digest()
        assert np.all(np.diff(m.cells)>0)
        assert np.all(np.abs(m.xy-GRID[m.cells])<=STEP/2+1e-12)
        answers={}
        for a in ANGLES:
            for k in METHODS:
                answers[a,k]=evaluate(m,a,keys[a,k])
        for a in reversed(ANGLES):
            for k in reversed(METHODS):
                assert answers[a,k]==evaluate(m,a,keys[a,k])
        timings={k:[] for k in answers}
        for i in range(11):
            for a in ANGLES:
                for j in range(len(METHODS)):
                    k=METHODS[(i+j+a)%len(METHODS)]
                    t=time.perf_counter_ns()
                    evaluate(m,a,keys[a,k])
                    timings[a,k].append(time.perf_counter_ns()-t)
        assert m.digest()==before
        for (a,k),ans in answers.items():
            ref=answers[a,'full']
            rows.append(dict(episode=f.parent.name,angle=a,method=k,decision=ans[0],missing=ans[1],
                             near_gap=ans[2],source=ans[3],reads=ans[4],mismatch=int(ans[:4]!=ref[:4]),
                             changed=int(ans[0]!=ref[0]),snapshot=before,ns=int(np.median(timings[a,k]))))
    # Evaluate labels only after all predictions are final.
    with (DEV/'results.csv').open() as fh:
        labels={(x['seed']+'_'+x['bits'],int(x['angle'])):x for x in csv.DictReader(fh) if x['policy']=='ALL'}
    assert len(labels)==126
    for row in rows:
        x=labels[row['episode'],row['angle']]
        assert x['snapshot']==row['snapshot']
        if row['method']=='full':
            assert x['decision']==row['decision']
        row['danger']=int(x['reference']=='PENETRATION')
    write_csv(out/'results.csv',rows)
    metrics=summarize(rows)
    info=dict(methods=metrics,setup_ns=setup,extra_table_bytes={k:sum(v.nbytes for v in
              {id(v):v for (a,name),v in keys.items() if k==name and v is not None}.values()) for k in METHODS})
    dump('metrics.json',info)
    env.update(seconds=time.monotonic()-start,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump('environment_report.json',env)
    dump('checks.json',dict(complete=len(rows)==504,order_invariant=True,archive_match=True))
    print(json.dumps(info))


if __name__=='__main__':
    main()
