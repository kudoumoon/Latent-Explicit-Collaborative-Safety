"""Frozen K1 simulation, separate physical reference and predeclared replication."""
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
sys.path.insert(0,str(HERE.parent/'E2_05_keep'))
from revisit import evaluate, OPTIONS, INTENTS, save, git, sense, measures
from door import Door, D, digest, physical, state
from stats_k import aggregate, layout

CFG=json.loads((HERE/'config.json').read_text())
BASE='952e4da471fb7dd17792bf51444a4e30739c7240'
REF='outputs/E2_05_D07/run_20261215_145723_805142/results.csv'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def observe(x,width,sign,folder):
    room=Door(x,width)
    frames=[]
    try:
        for t in range(25):
            yaw=sign*np.deg2rad(15*max(0,min(t-6,24-t)))
            frame=room.sample((min(0,t-6)*.12,0.,yaw))
            frames.append({k:np.asarray(v) for k,v in frame.items()})
    finally:
        room.close()
    np.savez_compressed(folder/'frames.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    return [sense(f,t) for t,f in enumerate(frames)],digest(frames[15])


def cluster(seed,raw,dev):
    rng=np.random.default_rng(seed)
    x,narrow,wide=(rng.uniform(a,b) for a,b in [(.72,.87),(.30,.40),(.57,.68)])
    matched={}
    executions,rows=[],[]
    for door,width in [('narrow',narrow),('wide',wide)]:
        cases=[]
        for sign in [-1,1]:
            episode=f'{seed}_{door}_{sign}'
            folder=raw/episode
            folder.mkdir()
            scans,frame=observe(x,width,sign,folder)
            assert matched.setdefault(sign,frame)==frame
            events,records=[],[]
            for p in OPTIONS:
                prefixes={}
                for intent in INTENTS:
                    batch,steps=evaluate(scans,intent,p,episode)
                    peak=max(e['total'] for e in steps)
                    assert peak<=7648
                    for e in steps[:6]:
                        state_key=(e['snapshot'],e['keys'])
                        assert prefixes.setdefault(e['t'],state_key)==state_key
                    if dev:
                        reordered=(intent[2],intent[1],intent[0],intent[1])
                        check,history=evaluate(scans,reordered,p,episode)
                        assert [strip_times(r) for r in batch+steps]==[strip_times(r) for r in check+history]
                    for r in batch:
                        records.append(dict(seed=seed,**r,peak=peak,update_ns=sum(e['ns'] for e in steps)))
                    events.extend(steps)
            save(folder/'events.json',events)
            cases.append((episode,frame,sign,records))
        prefix,labels=physical(x,width)
        np.save(raw/f'{seed}_{door}.npy',labels)
        for episode,frame,sign,records in cases:
            executions.append(dict(seed=seed,episode=episode,x=x,half_width=width,sign=sign,
                frame15=frame,prefix_gap=prefix,prefix_m=.72,turn=135*sign,rescan=-135*sign,
                rescan_seconds=1.8,collisions=0,executed_candidate=0))
            for r in records:
                ref=float(labels[CFG['angle'].index(r['angle'])].min())
                rows.append(dict(**r,reference=ref,truth=state(ref)))
    return rows,executions,layout(seed,rows)


def strip_times(row):
    return {k:v for k,v in row.items() if k!='ns'}


def table(file, rows):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def preflight(mode):
    assert CFG['intent']==[list(x) for x in INTENTS] and CFG['policies']==OPTIONS and CFG['angle']==list(D)
    if mode!='dev':
        pre=json.loads((HERE/'preflight/v1.json').read_text())
        assert pre['design_decision']=='PASS' and pre['reviewer_session_id']=='/root/k_pre'
        assert pre['experiment_id']==CFG['id'] and pre['design_hash']==sha(HERE/'design.md')
        assert pre['config_hash']==sha(HERE/'config.json')


def provenance(out,commit,sources):
    for path in git('ls-files','--',*sources).splitlines():
        target=out/'code'/path
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,target)
        assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',commit+':'+path])
        if not path.startswith(('experiments/E2_05_retention/', 'tests/test_retention_k.py')):
            assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',BASE+':'+path])


def main(mode,development):
    if not __debug__:
        raise RuntimeError('assertions required')
    preflight(mode)
    start,end=CFG['test']
    test=list(range(start,end+1))
    assert len(test)==60 and not set(test)&set(CFG['dev']) and set(CFG['replicate'])<=set(test)
    seeds={'dev':CFG['dev'],'test':test,'replicate':CFG['replicate']}[mode]
    parent=Path('outputs')/dict(dev='E2_05_D08',test='E2_05_K1',replicate='K1_replica')[mode]
    env=dict(started=now(),python=sys.version,platform=platform.platform(),device='CPU',pid=os.getpid(),
             packages={k:importlib.metadata.version(k) for k in ['numpy','pybullet']})
    if mode!='replicate':
        env.update(branch=git('branch','--show-current'),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
        sources=['src/wms','requirements.txt','experiments/E1_9_continuous/probe.py',
                 'experiments/E1_9_continuous/config.json','experiments/E2_05_write/door.py',
                 'experiments/E2_05_write/score.py','experiments/E2_05_write/config.json',
                 'experiments/E2_05_keep','experiments/E2_05_retention','tests/test_retention_k.py']
        assert not git('status','--short','--untracked-files=all','--',*sources)
    parent.mkdir(exist_ok=True,parents=True)
    out=parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if mode=='test':
        assert development.parent==Path('outputs/E2_05_D08')
        checks=json.loads((development/'checks.json').read_text())
        assert checks['d07_equivalent'] and checks['n_rows']==3744 and checks['complete']
        assert json.loads((development/'environment_report.json').read_text())['commit']==env['commit']
        with (parent/'K1.started').open('x') as f:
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
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B experiments/E2_05_retention/run.py '+' '.join(sys.argv[1:])+'\n')
    raw=out/'raw'
    raw.mkdir()
    rows,episodes,clusters=[],[],[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for chunk,executions,stats in pool.map(cluster,seeds,[raw]*len(seeds),[mode=='dev']*len(seeds)):
            rows.extend(chunk)
            episodes.extend(executions)
            clusters.append(stats)
            print(stats['seed'],len(chunk),now(),flush=True)
    assert len(rows)==1248*len(seeds)==len({(r['episode'],r['hint'],r['policy'],r['angle'],r['t']) for r in rows})
    assert [c['seed'] for c in clusters]==seeds and len(set(e['episode'] for e in episodes))==4*len(seeds)
    for name,records in [('results',rows),('execution',episodes),('clusters',clusters)]:
        table(out/(name+'.csv'),records)
    if mode=='dev':
        with open(REF) as f:
            archived=list(csv.DictReader(f))
        # D07 carries a separate D03 ALL-bandwidth comparator. Cross-check this
        # provenance field against the original only after all dev predictions.
        original=Path('outputs/E2_05_D03/run_20261215_144443_873972/results.csv')
        with original.open() as f:
            full={(r['episode'],r['angle']):r['decision'] for r in csv.DictReader(f) if r['policy']=='ALL'}
        save(out/'comparator.json',dict(d03=sha(original),d07=sha(Path(REF))))
        assert len(archived)==len(rows)
        def key(row):
            return tuple(str(row[k]) for k in ('episode','hint','angle','t','policy'))
        prior={key(r):r for r in archived}
        assert len(prior)==len(rows) and set(prior)=={key(r) for r in rows}
        for b in rows:
            a=prior[key(b)]
            assert a['full']==full[a['episode'],a['angle']]
            b=dict(b,full=full[b['episode'],str(b['angle'])])
            for k,v in strip_times(a).items():
                assert v==('' if b[k] is None else str(b[k])),(a,k,b)
    metrics=aggregate(rows,clusters,mode!='dev',measures)
    save(out/'metrics.json',metrics)
    save(out/'checks.json',dict(complete=True,current_matched=True,unique=True,order_invariant=True,
        n_rows=len(rows),n_episodes=len(episodes),frames=len(episodes)*25,d07_equivalent=True if mode=='dev' else None))
    save(out/'environment_report.json',dict(env,ended=now()))
    print('complete',metrics['hypotheses'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','test','replicate'])
    parser.add_argument('--development',type=Path)
    args=parser.parse_args()
    main(args.mode,args.development)
