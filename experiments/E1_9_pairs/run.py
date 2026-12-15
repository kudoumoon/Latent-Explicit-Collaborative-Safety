"""From the project root. Replicate from a sealed code/ in a separate directory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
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
import traceback

import numpy as np
from panel import cluster, layout, score, write_csv

HERE = Path('experiments/E1_9_pairs')
CFG = json.loads((HERE/'config.json').read_text())
BASE = '33dda2c67d57e7b37b4292955a31d2b07fa5e9b0'
PARENT = 'outputs/E1_9_corner/run_20261214_192516_489887'
CONTROL = Path('../workspace/research_control')
DESIGN = '2ed9533f446001f29076d6cbef69db566b672746d57eee3b269f65dfb3993343'
APPROVAL = '24cdda44e6b1829ee26221a88242cd6271c0ff824287d7d27ce2d2471f792204'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def sources():
    folders = ['src','experiments/E1_9_continuous','experiments/E1_9_cross','experiments/E1_9_corner']
    base = git('ls-tree','--name-only','-r',BASE,*folders,'requirements.txt','docs/RESEARCH_PLAN.md').splitlines()
    assert not git('diff',BASE,'--',*base)
    assert not git('ls-files','--others','--exclude-standard',*folders)
    extra = [str(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    extra += ['tests/test_pairs.py','scripts/e19_gate.py']
    return {p:sha(Path(p)) for p in sorted(base+extra)}


def preflight(mode):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert CFG == dict(dev=[401,402,403],test=[51001,51080],replicate=[51001,51040,51080],
                       workers=3,weights=None,experiment_id='E19-P4')
    decision = HERE/'preflight/v1.json'
    d = json.loads(decision.read_text())
    assert sha(decision)==APPROVAL and d['design_decision']=='PASS'
    assert d['reviewer_session_id']=='/root/p4_pre' and d['experiment_id']=='E19-P4'
    assert d['design_hash']==DESIGN==sha(HERE/'design.md')
    if mode=='replicate':
        return {}, {}
    assert git('rev-parse','HEAD') == BASE
    parent = json.loads(subprocess.check_output([sys.executable,'scripts/e19_gate.py',PARENT,
                                                CONTROL/'pins_p3.json','--claim','F1']))
    assert parent['status']=='PASS' and parent['snapshot_hash']=='6c9303f6f07c1e810ff700782e4bff267ff7efc25d82919f297691e413bd3d80'
    files = sources()
    if mode=='test':
        dev = Path(sys.argv[2])
        assert dev.parent==Path('outputs/E1_9_pairs_dev')
        assert json.loads((dev/'checks.json').read_text())['complete']
        assert json.loads((dev/'input_manifest.json').read_text())['seeds']==CFG['dev']
        assert files==json.loads((dev/'sources.json').read_text())==json.loads((CONTROL/'p4_sources.json').read_text())
        assert all(sha(dev/'code'/p)==h for p,h in files.items())
    return files, parent


def main(mode):
    assert mode in ('test','dev','replicate')
    files, parent = preflight(mode)
    seeds = list(range(51001,51081)) if mode=='test' else CFG[mode]
    root = Path('outputs')/('E1_9_pairs' if mode=='test' else 'E1_9_pairs_'+mode)
    root.mkdir(exist_ok=True,parents=True)
    out = root/datetime.datetime.now(datetime.timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if mode=='test':
        with (root/'P4.started').open('x') as f:
            print(out,now(),BASE,sha(CONTROL/'p4_sources.json'),file=f)
    out.mkdir()
    print(out,flush=True)
    (out/'logs').mkdir()
    raw = out/'raw'
    raw.mkdir()
    start = time.monotonic()
    env = dict(start=now(), mode=mode, commit=BASE, local_delta='sources.json and code/',
               host=platform.node(),os=platform.platform(),python=sys.version,pid=os.getpid(),
               hardware='CPU',cwd=os.getcwd(),weights=None,numpy=np.__version__)
    try:
        if files:
            env.update(branch=git('branch','--show-current'),status=git('status','-sb'))
            for name,h in files.items():
                target = out/'code'/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(name,target)
                assert sha(target)==h
            (out/'base.patch').write_text(git('diff',BASE,'--','scripts/e19_gate.py')+'\n')
            dump(out/'sources.json',files)
            dump(out/'upstream.json',parent)
        env['packages'] = subprocess.check_output([sys.executable,'-m','pip','list','--format=json'],text=True)
        dump(out/'environment_report.json',env)
        (out/'commands.txt').write_text('PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python '+' '.join(sys.argv)+'\n')
        for name in ('config.json','design.md'):
            shutil.copy(HERE/name,out)
        shutil.copytree(HERE/'preflight',out/'design_review')
        dump(out/'input_manifest.json',dict(seeds=seeds,mode=mode,layouts=[layout(s) for s in seeds]))
        rows, actions = [], []
        with (out/'logs/progress.log').open('x') as log, ProcessPoolExecutor(CFG['workers']) as pool:
            for s, (r,a) in zip(seeds,pool.map(cluster,seeds,[raw]*len(seeds))):
                rows.extend(r)
                actions.extend(a)
                print(now(),s,len(rows),file=log,flush=True)
        write_csv(out/'results.csv',rows)
        write_csv(out/'execution.csv',actions)
        metrics,flags = score(rows,actions,seeds)
        write_csv(out/'clusters.csv',flags)
        events = [e for f in raw.glob('*/events.json') for e in json.loads(f.read_text())]
        assert len(events)==86*len(seeds)
        metrics['updates']={}
        for name in events[-1]['updates']:
            updates=[e['updates'][name] for e in events if name in e['updates']]
            metrics['updates'][name]=dict(peak_bytes=max(u['bytes'] for u in updates),
                write_us_p50_p95=np.percentile([u['ns']/1000 for u in updates],[50,95]).tolist())
        if mode!='test':
            metrics['diagnostic_only']=metrics.pop('hypotheses')['R1']
            del metrics['diagnostic_only']['outcome']
        dump(out/'metrics.json',metrics)
        assert not files or files==sources()
        dump(out/'checks.json',dict(complete=True,n_rows=len(rows),n_episodes=len(actions),
                                    frames=len(events),unique=True,order_invariant=True,current_matched=True))
        print('Checked rows',len(rows),flush=True)
    except BaseException:
        (out/'logs/failure.log').write_text(traceback.format_exc())
        raise
    finally:
        env.update(end=now(),seconds=time.monotonic()-start,
                   parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        dump(out/'environment_report.json',env)


if __name__=='__main__':
    main(sys.argv[1])
