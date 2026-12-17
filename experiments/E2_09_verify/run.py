"""One approved E2.09 held-out run, or an isolated predefined replication."""
from concurrent.futures import ProcessPoolExecutor, as_completed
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
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'E2_08_memory'))
from evaluate import layout,dump
from metrics import compute
from run import aggregate,csvfile,git,now,sha
from wms.spatial import Config

SOURCES=['src/wms','requirements.txt','experiments/E2_08_memory','experiments/E2_09_verify',
         'scripts/e19_gate.py','scripts/e209_gate.py','scripts/verify_memory.py','scripts/memory_replay.py',
         'tests/test_spatial_memory.py','tests/test_metrics_v1.py','tests/test_v1_scenes.py',
         'tests/test_e209_gate.py']


def fingerprint(stream,hints,queries):
    h=sha256()
    for t,frame in enumerate(stream):
        for packet in (frame,hints[t],queries.get(t,{})):
            for k,v in sorted(packet.items()):
                h.update(repr((t,k,v.shape,v.dtype.str)).encode())
                h.update(v.tobytes())
            h.update(b'|')
    return h.hexdigest()


def decide(m):
    primary=m['clean_arms']['paired']['spread']['normal']['critical_miss']
    harms={a:{k:g['paired']['spread']['overall'][k]['added'] for k in ('miss','false_stop')}
           for a,g in m.items()}
    interval=primary['ci95']
    outcome='INCONCLUSIVE'
    if any(sum(h.values()) for h in harms.values()) or (interval and interval[0]>0):
        outcome='REFUTED'
    elif primary['recovered'] and interval and interval[1]<0:
        outcome='SUPPORTED'
    return dict(outcome=outcome,primary=primary,added=harms)


def approval(cfg):
    review=HERE/'preflight/v2.json'
    decision=json.loads(review.read_bytes())
    assert decision['design_decision']=='PASS' and not decision['required_revisions']
    assert decision['reviewer_session_id']=='/root/v1_design'
    assert decision['experiment_id']==cfg['id']=='E2.09-V'
    assert decision['design_hash']==sha(HERE/'design.md')
    assert decision['config_hash']==sha(HERE/'config.json')
    assert decision['source_hash']==sha(HERE/'sources.json')
    for name,digest in json.loads((HERE/'sources.json').read_text()).items():
        assert sha(Path(name))==digest, name
    return review


def main(mode):
    if not __debug__ or mode not in ('test','replicate'):
        raise ValueError('test or replicate, assertions required')
    if os.getpgrp()!=os.getpid() or os.getenv('E209_OWNER')!=str(os.getppid()):
        raise RuntimeError('use supervise.py for the process group and memory/time limits')
    cfg=json.loads((HERE/'config.json').read_text())
    review=approval(cfg)
    seeds=cfg['seeds'] if mode=='test' else cfg['replicate']
    assert len(set(seeds))==len(seeds) and set(cfg['replicate'])<=set(cfg['seeds'])
    assert all(Config(**v).limit==41280 for v in cfg['arms'].values())
    parent=Path('outputs/E2_09_verify' if mode=='test' else 'replications')
    out=parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    workers=min(len(seeds),cfg['workers'])
    env=dict(start=now(),numpy=version('numpy'),pybullet=version('pybullet'),python=sys.version,
             platform=platform.platform(),device='CPU',pid=os.getpid(),workers=workers,
             cpu=next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in x))
    if mode=='test':
        assert not git('status','--short','--untracked-files=all','--',*SOURCES)
        env.update(commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),status=git('status','-sb'))
        parent.mkdir(parents=True,exist_ok=True)
        with (parent/'started.once').open('x') as f:
            print(out,env['commit'],env['start'],file=f)
    out.mkdir(parents=True)
    print(out,flush=True)
    dump(out/'environment_report.json',env)
    for name in ['design.md','config.json','sources.json']:
        shutil.copyfile(HERE/name,out/name)
    (out/'design_review').mkdir()
    shutil.copyfile(review,out/'design_review/v2.json')
    if mode=='test':
        for path in git('ls-files','--',*SOURCES).splitlines():
            target=out/'code'/path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            assert target.read_bytes()==subprocess.check_output(['git','cat-file','blob',env['commit']+':'+path])
    dump(out/'input_manifest.json',dict(mode=mode,seeds=seeds,config_hash=sha(HERE/'config.json'),
         design_hash=sha(HERE/'design.md'),weights=None,development=[20801,20802,20803,20804]))
    (out/'commands.txt').write_text('PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/E2_09_verify/supervise.py '+mode+'\n')
    (out/'raw').mkdir()
    rows,events,visits,execs=[],[],[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(layout,(s,cfg,out/'raw'/str(s)),fingerprint):s for s in seeds}
        try:
            for task in as_completed(tasks):
                a,b,c,d=task.result()
                rows.extend(a)
                events.extend(b)
                visits.extend(c)
                execs.extend(d)
                print(now(),tasks[task],len(a),len(b),flush=True)
        except BaseException:
            # Executor.__exit__ waits for queued jobs. Signal supervisor immediately.
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
    for data in (rows,events,visits,execs):
        data.sort(key=lambda r:r['seed'])
    assert all(r['gap'] is not None or r['decision']=='UNKNOWN' for r in rows)
    assert all(len(e[k+'_input_sha256'])==64 for e in execs for k in cfg['conditions'])
    # Use identical CSV and bootstrap machinery as development. Add formal fields separately.
    aggregate(out,rows,events,visits,execs,cfg,seeds)
    metrics=json.loads((out/'metrics.json').read_text())
    metrics['hypotheses']={'EXTRA':decide(metrics)}
    checks=json.loads((out/'checks.json').read_text())
    checks.update(current_matched=True,matched_definition='fixed sensor+offers+paths across all arms within condition')
    for name,value in [('checks',checks),('metrics',metrics)]:
        dump(out/(name+'.tmp'),value)
        (out/(name+'.tmp')).replace(out/(name+'.json'))
    groups={}
    for r in rows:
        key=r['seed'],r['condition'],r['stratum'],r['arm']
        g=groups.setdefault(key,dict(zip(('seed','condition','stratum','arm'),key),
            n=0,hazards=0,critical=0,miss=0,critical_miss=0,false_stop=0,passed=0))
        bad=r['ref']<-.001
        crit=bad and r['ref']>=-.012
        passed=r['decision']=='PASS'
        for field,x in zip(('n','hazards','critical','miss','critical_miss','false_stop','passed'),
                           (1,bad,crit,bad and passed,crit and passed,not bad and not passed,passed)):
            g[field]+=int(x)
    csvfile(out/'clusters.csv',list(groups.values()))
    dump(out/'resources.json',dict(end=now(),parent_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         largest_worker_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
    print(now(),'complete',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
