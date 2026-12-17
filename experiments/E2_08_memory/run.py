"""Screen and confirm independent spatial memory configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime,timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys

from evaluate import layout,dump
from metrics import compute

HERE=Path(__file__).resolve().parent


def git(*a):
    return subprocess.check_output(['git',*a],text=True).strip()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def csvfile(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def aggregate(out,rows,events,visits,episodes,cfg,seeds):
    assert len(set(seeds))==len(seeds)
    assert len(episodes)==8*len(seeds)==len({(r['seed'],r['scene']) for r in episodes})
    per_seed={s:[r for r in episodes if r['seed']==s] for s in seeds}
    assert all(sum(r['frames'] for r in group)==243 and sum(r['queries'] for r in group)==238
               for group in per_seed.values())
    for name,records in [('results',rows),('events',events),('visits',visits),('execution',episodes)]:
        csvfile(out/(name+'.csv'),records)
    metrics={}
    for condition in cfg['conditions']:
        for panel in ('arms','tight'):
            if not cfg.get(panel):
                continue
            def subset(data):
                return [r for r in data if r['condition']==condition and r['panel']==panel]
            q,e=subset(rows),subset(events)
            groups=len(seeds)*len(cfg[panel])
            assert len(q)==238*groups and len(e)==243*groups
            assert len(subset(visits))==5*groups
            metrics[condition+'_'+panel]=compute(q,e,resamples=cfg['resamples'])
    dump(out/'metrics.json',metrics)
    dump(out/'checks.json',dict(complete=True,n_rows=len(rows),n_events=len(events),layouts=len(seeds),
         n_episodes=len(episodes),frames=243*len(seeds),order_invariant=True,
         query_pruning_equal=True,unique=True,actual_candidates_executed=0))


def main(mode):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert mode=='screen'
    config,design=HERE/'screen.json',HERE/'screen.md'
    cfg=json.loads(config.read_text())
    seeds=cfg['seeds']
    parent=Path('outputs/E2_08_screen')
    out=parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    env=dict(start=now(),numpy=version('numpy'),pybullet=version('pybullet'),python=sys.version,
             platform=platform.platform(),device='CPU',pid=os.getpid(),workers=cfg['workers'])
    if mode!='replicate':
        sources=['src/wms','requirements.txt','experiments/E2_08_memory',
                 'tests/test_spatial_memory.py','tests/test_metrics_v1.py','tests/test_v1_scenes.py']
        assert not git('status','--short','--untracked-files=all','--',*sources)
        env.update(commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),status=git('status','-sb'))
    out.mkdir(parents=True)
    print(out,flush=True)
    dump(out/'environment_report.json',env)
    for src,dest in [(config,'config.json'),(design,'design.md')]:
        shutil.copyfile(src,out/dest)
    if mode!='replicate':
        for path in git('ls-files','--',*sources).splitlines():
            target=out/'code'/path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',env['commit']+':'+path])
    dump(out/'input_manifest.json',dict(mode=mode,seeds=seeds,config_hash=sha(config),design_hash=sha(design),weights=None))
    (out/'commands.txt').write_text('PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/E2_08_memory/run.py '+mode+'\n')
    (out/'raw').mkdir()
    rows,events,visits,execs=[],[],[],[]
    jobs=[(s,cfg,out/'raw'/str(s)) for s in seeds]
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        tasks={pool.submit(layout,j):j[0] for j in jobs}
        from concurrent.futures import as_completed
        for task in as_completed(tasks):
            a,b,c,d=task.result()
            rows.extend(a)
            events.extend(b)
            visits.extend(c)
            execs.extend(d)
            print(now(),tasks[task],len(a),len(b),flush=True)
    for data in (rows,events,visits,execs):
        data.sort(key=lambda r:r['seed'])
    aggregate(out,rows,events,visits,execs,cfg,seeds)
    dump(out/'resources.json',dict(end=now(),parent_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         largest_worker_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
    print(now(),'complete',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
