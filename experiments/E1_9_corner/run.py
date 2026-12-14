"""Run from repo root with PYTHONPATH=src. Formal test split is single-use."""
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
from pathlib import Path

import numpy as np

from corner import cluster as pair, layout as params, write_csv
HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text())
from score_corner import score as summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def preflight():
    if not __debug__:
        raise RuntimeError('assertions required')
    review = HERE/'preflight/v1.json'
    decision = json.loads(review.read_text())
    assert decision['design_hash']==sha(HERE/'design.md')==sha(HERE/'preflight/v1.md')
    assert decision['design_decision']=='PASS' and decision['reviewer_session_id']=='/root/pre3'
    assert sha(review)==(HERE/'review.pin').read_text().strip()
    assert CFG['test']==[39001,39080] and CFG['dev']==[401,402,403]
    assert not git('diff','678b317','--','experiments/E1_9_cross')
    assert not git('ls-files','--others','--exclude-standard','experiments/E1_9_cross','experiments/E1_9_continuous')
    assert not git('diff','7c16bbc','--','src','experiments/E1_9_continuous')
    assert not git('diff','HEAD','--',str(HERE),'src','tests/test_corner.py')
    assert not git('ls-files','--others','--exclude-standard',str(HERE),'src')
    assert git('merge-base','--is-ancestor','4173feb7','HEAD')==''
    assert git('rev-parse','4173feb7:src/wms/sweep.py')==git('rev-parse','HEAD:src/wms/sweep.py')
    assert git('rev-parse','4173feb7:src/wms/camera.py')==git('rev-parse','HEAD:src/wms/camera.py')


def main(mode):
    preflight()
    assert mode in ['dev','test','replicate']
    commit = git('rev-parse','HEAD')
    root = Path('outputs')/('E1_9_corner' if mode=='test' else 'E1_9_corner_'+mode)
    root.mkdir(exist_ok=True, parents=True)
    if mode=='test':
        dev = Path(sys.argv[2])
        assert dev.parent==Path('outputs/E1_9_corner_dev')
        assert json.loads((dev/'checks.json').read_text())['complete']
        assert json.loads((dev/'environment_report.json').read_text())['commit']==commit
        assert json.loads((dev/'input_manifest.json').read_text())['seeds']==CFG['dev']
        with (root/'P3.started').open('x') as f:
            print(now(),commit,file=f)
    out = root/datetime.datetime.now(datetime.timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    print(out,flush=True)
    t0 = time.monotonic()
    env = dict(start=now(),mode=mode,commit=commit,branch=git('branch','--show-current'),
               status=git('status','-sb'),host=platform.node(),os=platform.platform(),
               python=sys.version,pid=os.getpid(),cwd=os.getcwd(),hardware='CPU',weights=None,
               packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
    dump(out/'environment_report.json',env)
    (out/'logs').mkdir()
    (out/'commands.txt').write_text('PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python '+' '.join(sys.argv)+'\n')
    try:
        seeds = list(range(39001,39081)) if mode=='test' else CFG[mode]
        for fname in ('design.md','config.json'):
            shutil.copy(HERE/fname,out)
        shutil.copytree(HERE/'preflight',out/'design_review')
        code = out/'code'
        code.mkdir()
        files = subprocess.check_output(['git','archive',commit,'src','tests/test_corner.py',
                    'experiments/E1_9_continuous','experiments/E1_9_cross','experiments/E1_9_corner','requirements.txt','AGENTS.md','docs/RESEARCH_PLAN.md'])
        subprocess.run(['tar','-xf','-','-C',code],input=files,check=True)
        dump(out/'input_manifest.json',dict(seeds=seeds,layouts=[params(i) for i in seeds],
                                         source='generated at run time',mode=mode))
        rows, actions = [], []
        raw = out/'raw'
        raw.mkdir()
        with (out/'logs/progress.log').open('x') as log:
            for seed in seeds:
                candidates, true = pair(seed,raw)
                rows.extend(candidates)
                actions.extend(true)
                print(now(),seed,len(rows),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=log,flush=True)
        write_csv(out/'results.csv',rows)
        write_csv(out/'execution.csv',actions)
        metrics, flags = summarize(rows,actions,seeds)
        write_csv(out/'clusters.csv',flags)
        events = [x for f in raw.glob('*/events.json') for x in json.loads(f.read_text())]
        assert len(events)==86*len(seeds)
        metrics['timing_us_p50_p95'] = {k:np.percentile([e[k]/1000 for e in events if e[k] is not None],
                                          [50,95]).tolist() for k in ('render_ns','sense_ns')}
        metrics['updates']={p:dict(peak_bytes=max(e['updates'][p]['bytes'] for e in events),
             write_us=np.percentile([e['updates'][p]['ns']/1000 for e in events],[50,95]).tolist())
             for p in events[0]['updates']}
        dump(out/'metrics.json',metrics)
        dump(out/'checks.json',dict(complete=True,n_rows=len(rows),n_episodes=len(actions),
            frames=len(events),unique=True,order_invariant=True,current_matched=True))
        print(metrics['hypotheses'],flush=True)
    except BaseException:
        (out/'logs/failure.log').write_text(traceback.format_exc())
        raise
    finally:
        env.update(end=now(),duration=time.monotonic()-t0,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        dump(out/'environment_report.json',env)


if __name__=='__main__':
    main(sys.argv[1])
