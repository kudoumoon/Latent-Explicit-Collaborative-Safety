"""D05: causal per-frame compaction. Playback and labels are outside the online state."""
import csv
import hashlib
import json
import sys
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from keep import CFG, D, GRID, INTENTS, Memory, digest, git, measures, payload, query, save, sense, squared
from door import FOOT, select

WRITES = ['ALL', 'PATH', 'EXIT']
RULES = ['NEAR', 'PREVIOUS', 'UNION', 'BOTH']
BUDGETS = [(600,16),(1600,48)]


def compact(m, eye, previous, proposal, rule, budget):
    def rank(xy, ids, cap):
        diff = xy-eye
        distance = np.sum(diff**2, axis=1)
        if rule == 'NEAR':
            key = distance
        else:
            vectors = [D[a] for a in sorted(set(proposal))]
            if not proposal or rule == 'PREVIOUS':
                vectors = [previous]
            elif rule == 'BOTH':
                vectors.append(previous)
            elif rule != 'UNION':
                raise ValueError(rule)
            key = np.minimum.reduce([squared(diff, v) for v in vectors])
        return np.sort(np.lexsort((ids,distance,key))[:cap])
    f = rank(GRID[m.free],m.free,budget[0])
    o = rank(m.xy,m.cells,budget[1])
    result = Memory()
    result.free,result.ft = m.free[f],m.ft[f]
    result.cells,result.xy,result.ot = m.cells[o],m.xy[o],m.ot[o]
    return result


def local(m, a):
    # Conservative rectangle contains every point capable of penetration on this segment.
    lo, hi = np.minimum(D[a],0.)-.25, np.maximum(D[a],0.)+.25
    points = m.xy[np.all((m.xy>=lo)&(m.xy<=hi), axis=1)]
    if np.any(squared(points,D[a]) < (.25-.001)**2):
        return 'REJECT',len(points)
    ids = np.searchsorted(m.free,FOOT[a])
    if np.any(ids==len(m.free)) or np.any(m.free[ids]!=FOOT[a]):
        return 'UNKNOWN',len(points)
    return 'PASS',len(points)


def stream(inputs, budget, write, rule, issue, intent, check=False):
    memory = Memory()
    start_eye = None
    previous = None
    trace = []
    for t,(frame, cmd, scan) in enumerate(inputs):
        if start_eye is None:
            previous = -frame['camera_to_world'][:2,2]
        else:
            delta = scan.eye-start_eye
            if np.linalg.norm(delta)>1e-6:
                previous = delta/np.linalg.norm(delta)
        start_eye = scan.eye
        proposal = intent if t>=issue else ()
        start = perf_counter_ns()
        chosen = select(scan,frame,write,cmd)
        counts = memory.write(chosen)
        reduced = compact(memory,scan.eye,previous,proposal,rule,budget)
        ns = perf_counter_ns()-start
        if check:
            assert reduced.digest()==compact(memory,scan.eye,previous,proposal[::-1]+proposal,rule,budget).digest()
        assert len(reduced.free)<=budget[0] and len(reduced.cells)<=budget[1]
        trace.append(dict(t=t,proposal=proposal,source=len(scan.cells),written=len(chosen.cells),
                          ns=ns,evicted_free=len(memory.free)-len(reduced.free),
                          evicted_surface=len(memory.cells)-len(reduced.cells),
                          merged_bytes=counts['bytes'],committed=payload(reduced),snap=reduced.digest()))
        memory = reduced
    return memory, trace


def evaluate(src, out):
    frames = dict(np.load(src/'frames.npz'))
    events = json.loads((src/'events.json').read_text())
    inputs = []
    for t in range(16):
        frame = {k:v[t] for k,v in frames.items()}
        assert digest(frame)==events[t]['frame']
        inputs.append((frame,events[t]['command'],sense(frame,t)))
    rows, traces = [], {}
    for budget in BUDGETS:
        for write in WRITES:
            for rule in RULES:
                for issue in (6,15):
                    prefixes = {}
                    for intent in INTENTS:
                        key = f'{budget[0]}-{write}-{rule}-{issue}-{intent[1]}'
                        m, trace = stream(inputs,budget,write,rule,issue,intent,True)
                        for event in trace[:issue]:
                            assert prefixes.setdefault(event['t'],event['snap'])==event['snap']
                        traces[key]=trace
                        snap = m.digest()
                        answers = {}
                        for a in D:
                            start = perf_counter_ns()
                            q = query(m,a)
                            full_ns = perf_counter_ns()-start
                            start = perf_counter_ns()
                            action, kept = local(m,a)
                            local_ns = perf_counter_ns()-start
                            assert action==q['decision']
                            answers[a] = q
                            rows.append(dict(episode=src.name, key=key, hint=intent[1], angle=a, offered=a in intent,
                                             issue=issue, free_cap=budget[0], policy=rule, write=write,
                                             ns=full_ns, local_ns=local_ns, retained=len(m.cells), checked=kept,
                                             snapshot=snap, **q))
                        assert all(query(m,a)==answers[a] for a in reversed(D)) and snap==m.digest()
    save(out/(src.name+'.json'),traces)
    return rows


def run(src):
    now = lambda: datetime.now(timezone.utc)
    assert __debug__ and json.loads((src/'input_manifest.json').read_text())['seeds']==CFG['dev']
    out = Path('outputs/E2_05_D05')/now().strftime('run_%Y%m%d_%H%M%S_%f')
    env = dict(start=now().isoformat(), device='CPU', python=sys.version, numpy=np.__version__,
               platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    raw = out/'raw'
    raw.mkdir(parents=True)
    print(out,flush=True)
    save(out/'config.json',dict(source=str(src), budgets=BUDGETS, rules=RULES, intents=INTENTS,
                                issue=[6,15],writes=WRITES,seeds=CFG['dev']))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B experiments/E2_05_keep/stream.py '+str(src)+'\n')
    paths = sorted(p for p in (src/'raw').iterdir() if p.is_dir())
    assert len(paths)==12
    rows = []
    for path in paths:
        rows.extend(evaluate(path,raw))
        print(path.name,len(rows),flush=True)
    labels = {(r['episode'],int(r['angle'])):r for r in csv.DictReader(open(src/'results.csv')) if r['policy']=='ALL'}
    for r in rows:
        old = labels[r['episode'],r['angle']]
        r.update(reference=float(old['reference']), truth=old['truth'], full=old['decision'])
    assert len(rows)==len({(r['episode'],r['key'],r['angle']) for r in rows})==22464
    with (out/'results.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        key = '-'.join(str(r[f]) for f in ('free_cap','write','policy','issue','offered'))
        groups.setdefault(key,[]).append(r)
    scores = {}
    for k,rs in groups.items():
        scores[k] = dict(**measures(rs), checked=sum(r['checked'] for r in rs), retained=sum(r['retained'] for r in rs),
                         local_ns=float(np.median([r['local_ns'] for r in rs])),
                         new_leak=sum(r['decision']=='PASS' and r['full']!='PASS' and r['truth']=='PENETRATION' for r in rs))
    save(out/'metrics.json',scores)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),episodes=12,unique=True,order_invariant=True,
                                prefix=True,local_matches=True,conditions=len(groups)))
    save(out/'input_manifest.json',{str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [src/'results.csv']+[s/name for s in paths for name in ['events.json','frames.npz']]})
    save(out/'environment_report.json',dict(env,end=now().isoformat()))


if __name__=='__main__':
    run(Path(sys.argv[1]))
