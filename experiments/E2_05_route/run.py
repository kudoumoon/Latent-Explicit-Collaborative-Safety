"""Frozen G1 simulation, separate physical reference and predeclared replication."""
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
from route_g import CFG, INTENTS, POLICIES, D, aggregate, cluster, save
from revisit import git

BASE='06b31b59f8548835ae3d3acc49eaae1f318c16b9'
REF='outputs/E2_05_D11/run_20261215_150913_671588/results.csv'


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
    assert CFG['intent']==[list(x) for x in INTENTS] and CFG['policies']==POLICIES and CFG['angle']==list(D)
    if mode!='dev':
        pre=json.loads((HERE/'preflight/v1.json').read_text())
        assert pre['design_decision']=='PASS' and pre['reviewer_session_id']=='/root/g_pre'
        assert pre['experiment_id']==CFG['id'] and pre['design_hash']==sha(HERE/'design.md')
        assert pre['config_hash']==sha(HERE/'config.json')


def provenance(out,commit,sources):
    for path in git('ls-files','--',*sources).splitlines():
        target=out/'code'/path
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,target)
        assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',commit+':'+path])
        if not path.startswith(('experiments/E2_05_route/', 'tests/test_route_g.py')):
            assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',BASE+':'+path])


def main(mode,development):
    if not __debug__:
        raise RuntimeError('assertions required')
    preflight(mode)
    start,end=CFG['test']
    test=list(range(start,end+1))
    assert len(test)==60 and not set(test)&set(CFG['dev']) and set(CFG['replicate'])<=set(test)
    seeds={'dev':CFG['dev'],'test':test,'replicate':CFG['replicate']}[mode]
    parent=Path('outputs')/dict(dev='E2_05_D12',test='E2_05_G1',replicate='G1_replica')[mode]
    env=dict(started=now(),python=sys.version,platform=platform.platform(),device='CPU',pid=os.getpid(),
             packages={k:importlib.metadata.version(k) for k in ['numpy','pybullet']})
    if mode!='replicate':
        env.update(branch=git('branch','--show-current'),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
        sources=['src/wms','requirements.txt','experiments/E1_9_continuous/probe.py',
                 'experiments/E1_9_continuous/config.json','experiments/E2_05_write/door.py',
                 'experiments/E2_05_write/score.py','experiments/E2_05_write/config.json',
                 'experiments/E2_05_keep','experiments/E2_05_route','tests/test_route_g.py']
        assert not git('status','--short','--untracked-files=all','--',*sources)
    parent.mkdir(exist_ok=True,parents=True)
    out=parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if mode=='test':
        assert development.parent==Path('outputs/E2_05_D12')
        checks=json.loads((development/'checks.json').read_text())
        assert checks['d11_equivalent'] and checks['n_rows']==6552 and checks['complete']
        assert json.loads((development/'environment_report.json').read_text())['commit']==env['commit']
        with (parent/'G1.started').open('x') as f:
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
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B experiments/E2_05_route/run.py '+' '.join(sys.argv[1:])+'\n')
    raw=out/'raw'
    raw.mkdir()
    rows,episodes,clusters=[],[],[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for chunk,executions,stats in pool.map(cluster,seeds,[raw]*len(seeds),[mode=='dev']*len(seeds)):
            rows.extend(chunk)
            episodes.extend(executions)
            clusters.append(stats)
            print(stats['seed'],len(chunk),now(),flush=True)
    assert len(rows)==2184*len(seeds)==len({(r['episode'],r['hint'],r['policy'],r['angle'],r['t']) for r in rows})
    assert [c['seed'] for c in clusters]==seeds and len(set(e['episode'] for e in episodes))==4*len(seeds)
    for name,records in [('results',rows),('execution',episodes),('clusters',clusters)]:
        table(out/(name+'.csv'),records)
    if mode=='dev':
        def key(row):
            return tuple(str(row[k]) for k in ('episode','hint','angle','t','policy'))
        prior={}
        with open(REF) as f:
            for r in csv.DictReader(f):
                if r['policy']=='A16' and r['alignment']=='ORIGINAL':
                    r['policy']='ORIGINAL'
                elif r['alignment']=='BOTH' and r['policy'] in ('A16','CLEAR','NEAR_INDEX'):
                    if r['policy']=='A16':
                        r['policy']='BOTH'
                else:
                    continue
                assert key(r) not in prior
                prior[key(r)]=r
        candidates=[b for b in rows if b['policy'] in ('BOTH','CLEAR','NEAR_INDEX','ORIGINAL')]
        assert len(candidates)==len(prior)==3744 and set(prior)=={key(b) for b in candidates}
        for b in candidates:
            for k,v in prior[key(b)].items():
                if k not in ('ns','old','alignment'):
                    assert v==('' if b[k] is None else str(b[k])),(k,b,v)
        save(out/'comparator.json',dict(d11=sha(Path(REF))))
    metrics=aggregate(rows,clusters,mode!='dev')
    save(out/'metrics.json',metrics)
    save(out/'checks.json',dict(complete=True,current_matched=True,unique=True,order_invariant=True,
        n_rows=len(rows),n_episodes=len(episodes),frames=len(episodes)*25,d11_equivalent=True if mode=='dev' else None))
    save(out/'environment_report.json',dict(env,ended=now()))
    print('complete',metrics['hypotheses'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','test','replicate'])
    parser.add_argument('--development',type=Path)
    args=parser.parse_args()
    main(args.mode,args.development)
