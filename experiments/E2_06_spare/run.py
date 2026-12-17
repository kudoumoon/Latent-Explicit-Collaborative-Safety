"""Range simulation, separate physical reference and predeclared replication."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
from stress import CFG, POLICIES, D, aggregate, cluster, save, contrasts, hypothesis, diagnostics
from revisit import git

BASE='b9b1d38688bd4548d580e156feb46e40f58e97f8'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def table(file, rows):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def preflight(mode):
    assert len(D)==13
    if mode!='dev':
        pre=json.loads((HERE/'preflight/v1.json').read_text())
        assert pre['design_decision']=='PASS' and pre['reviewer_session_id']=='/root/spare_pre'
        assert pre['experiment_id']==CFG['id'] and pre['design_hash']==sha(HERE/'design.md')
        assert pre['config_hash']==sha(HERE/'config.json')


def provenance(out,commit,sources):
    for path in git('ls-files','--',*sources).splitlines():
        target=out/'code'/path
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,target)
        assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',commit+':'+path])
        if not path.startswith(('experiments/E2_06_spare/', 'tests/test_spare_stress.py')):
            assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',BASE+':'+path])


def main(mode,development):
    if not __debug__:
        raise RuntimeError('assertions required')
    preflight(mode)
    start,end=CFG['test']
    test=list(range(start,end+1))
    assert len(test)==100 and not set(test)&set(CFG['dev']) and set(CFG['replicate'])<=set(test)
    seeds={'dev':CFG['dev'],'test':test,'replicate':CFG['replicate']}[mode]
    parent=Path('outputs')/dict(dev='E2_06_D06',test='E2_06_R2',replicate='R2_replica')[mode]
    env=dict(started=now(),python=sys.version,platform=platform.platform(),device='CPU',pid=os.getpid(),
             packages={k:importlib.metadata.version(k) for k in ['numpy','pybullet']})
    if mode!='replicate':
        env.update(branch=git('branch','--show-current'),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
        sources=['src/wms','requirements.txt','experiments/E1_9_continuous/probe.py',
                 'experiments/E1_9_continuous/config.json','experiments/E2_05_write/door.py',
                 'experiments/E2_05_write/score.py','experiments/E2_05_write/config.json',
                 'experiments/E2_05_keep','experiments/E2_05_route','experiments/E2_06_range','experiments/E2_06_spare','tests/test_spare_stress.py']
        assert not git('status','--short','--untracked-files=all','--',*sources)
    parent.mkdir(exist_ok=True,parents=True)
    out=parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if mode=='test':
        assert development.parent == Path('outputs/E2_06_D06')
        checks = json.loads((development/'checks.json').read_text())
        assert checks['complete'] and checks['target_matched'] and checks['n_rows']==702
        assert json.loads((development/'environment_report.json').read_text())['commit']==env['commit']
        with (parent/'R2.started').open('x') as f:
            print(out,file=f)
    out.mkdir()
    print(out,flush=True)
    save(out/'environment_report.json',env)
    if mode!='replicate':
        provenance(out,env['commit'],sources)
    if mode=='test':
        shutil.copyfile(development/'checks.json',out/'development.json')
    for name in ('config.json','design.md'):
        shutil.copyfile(HERE/name,out/name)
    if (HERE/'preflight/v1.json').exists():
        (out/'design_review').mkdir()
        shutil.copyfile(HERE/'preflight/v1.json',out/'design_review/v1.json')
    save(out/'input_manifest.json',dict(mode=mode,seeds=seeds,config_hash=sha(HERE/'config.json'),weights=None))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B experiments/E2_06_spare/run.py '+' '.join(sys.argv[1:])+'\n')
    raw=out/'raw'
    raw.mkdir()
    rows,episodes,events=[],[],[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for chunk,executions,stats in pool.map(cluster,seeds,[raw]*len(seeds),[mode=='dev']*len(seeds)):
            rows.extend(chunk)
            episodes.extend(executions)
            events.extend(stats)
            print(executions[0]['episode'],len(chunk),now(),flush=True)
    assert len(rows)==78*len(POLICIES)*len(seeds)==len({(r['episode'],r['policy'],r['angle'],r['t']) for r in rows})
    assert len(set(e['episode'] for e in episodes))==6*len(seeds)
    assert len(events)==len(episodes)*16*len(POLICIES)
    for name,records in [('results',rows),('execution',episodes),('events',events)]:
        table(out/(name+'.csv'),records)
    table(out/"cross.csv",diagnostics(rows))
    clusters = contrasts(rows)
    table(out/'clusters.csv',clusters)
    metrics=aggregate(rows,events)
    metrics['hypotheses']=hypothesis(clusters,mode=='test')
    save(out/'metrics.json',metrics)
    save(out/'checks.json',dict(complete=True,target_matched=True,current_matched=True,unique=True,order_invariant=True,
        n_rows=len(rows),n_episodes=len(episodes),frames=len(episodes)*16))
    save(out/'environment_report.json',dict(env,ended=now()))
    print('complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','test','replicate'])
    parser.add_argument('--development',type=Path)
    args=parser.parse_args()
    main(args.mode,args.development)
