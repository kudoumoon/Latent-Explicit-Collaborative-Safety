"""Run from repository root. Replication also works inside an isolated code snapshot."""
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

from door import CFG, HERE, cluster
from score import layout, summary


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def table(path, records):
    with path.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def approved():
    pre = json.loads((HERE/'preflight/v1.json').read_text())
    assert pre['design_decision'] == 'PASS' and pre['experiment_id'] == CFG['id']
    assert pre['reviewer_session_id'] == '/root/w_pre'
    assert pre['design_hash'] == sha(HERE/'design.md')
    assert pre['config_hash'] == sha(HERE/'config.json')


def main(mode):
    if not __debug__:
        raise RuntimeError('assertions required')
    approved()
    start, end = CFG['test']
    test = list(range(start,end+1))
    assert not set(test) & set(CFG['dev']) and set(CFG['replicate']) <= set(test)
    seeds = dict(dev=CFG['dev'], test=test, replicate=CFG['replicate'])[mode]
    parent = Path('outputs')/dict(dev='E2_05_D03', test='E2_05_W1', replicate='W1_replica')[mode]
    env = dict(started=now(), python=sys.version, platform=platform.platform(), pid=os.getpid(),
               device='CPU', packages={k:importlib.metadata.version(k) for k in ['numpy','pybullet']})
    if mode != 'replicate':
        env.update(branch=git('branch','--show-current'), commit=git('rev-parse','HEAD'),
                   status=git('status','--short','--branch'))
        sources = ['src/wms', 'experiments/E1_9_continuous/probe.py',
                   'experiments/E1_9_continuous/config.json', 'experiments/E2_05_write',
                   'tests/test_door.py', 'requirements.txt']
        assert not git('status','--short','--untracked-files=all','--',*sources)
    parent.mkdir(exist_ok=True, parents=True)
    run = parent/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    if mode == 'test':
        with (parent/'W1.started').open('x') as file:
            print(run, file=file)
    run.mkdir()
    print(run, flush=True)
    raw = run/'raw'
    raw.mkdir()
    if mode != 'replicate':
        for name in git('ls-files','--',*sources).splitlines():
            target = run/'code'/name
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(name,target)
            assert sha(target) == hashlib.sha256(subprocess.check_output(
                ['git','cat-file','blob',env['commit']+':'+name])).hexdigest()
    (run/'design_review').mkdir()
    shutil.copyfile(HERE/'preflight/v1.json', run/'design_review/v1.json')
    for name in ('design.md','config.json'):
        shutil.copyfile(HERE/name,run/name)
    save(run/'environment_report.json',env)
    save(run/'input_manifest.json',dict(mode=mode, seeds=seeds, weights=None, config_hash=sha(HERE/'config.json')))
    (run/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B experiments/E2_05_write/run.py '+mode+'\n')
    rows, executions, clusters = [], [], []
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        for batch, executed in pool.map(cluster, seeds, [raw]*len(seeds)):
            rows.extend(batch)
            executions.extend(executed)
            clusters.append(layout(batch))
            print('layout',batch[0]['seed'],len(batch),now(), flush=True)
    events = [e for r in executions for e in json.loads((raw/r['episode']/'events.json').read_text())]
    assert len(rows)==len(seeds)*4*8*13==len({(r['episode'],r['policy'],r['angle']) for r in rows})
    assert len(events)==len(seeds)*64 and len({r['episode'] for r in executions})==len(seeds)*4
    assert [c['seed'] for c in clusters]==seeds
    table(run/'results.csv',rows)
    table(run/'execution.csv',executions)
    table(run/'clusters.csv',clusters)
    metrics = summary(rows,clusters,events,CFG['policies'],mode!='dev')
    save(run/'metrics.json',metrics)
    save(run/'checks.json',dict(complete=True, current_matched=True, unique=True, order_invariant=True,
                                n_rows=len(rows), n_episodes=len(executions), frames=len(events)))
    save(run/'environment_report.json',dict(env,ended=now()))
    print('complete',metrics['hypotheses'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','test','replicate'])
    main(parser.parse_args().mode)
