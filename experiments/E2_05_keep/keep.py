"""D04. One compaction of already committed history. No future poses or labels."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'E2_05_write'))
from door import CFG, D, GRID, Memory, digest, query, sense, squared
from score import measures

BUDGETS = [(320, 8), (600, 16), (1600, 48)]
RULES = ['NEAR', 'LATEST', 'PREVIOUS', 'UNION', 'REVERSE']
INTENTS = [(-30,-20,-10), (-10,0,10), (10,20,30)]


def select(ids, stamps, xy, capacity, rule, directions, previous):
    dist = np.sum(xy**2, axis=1)
    if rule == 'NEAR':
        key = dist
    elif rule == 'LATEST':
        key = -stamps
    else:
        if rule == 'PREVIOUS':
            vectors = [previous]
        elif rule in ('UNION', 'REVERSE'):
            vectors = [(1 if rule=='UNION' else -1)*D[a] for a in sorted(set(directions))]
        else:
            raise ValueError(rule)
        key = np.minimum.reduce([squared(xy, v) for v in vectors])
    return np.sort(np.lexsort((ids, dist, key))[:capacity])


def shrink(m, budget, rule, directions, previous):
    reduced = Memory()
    f = select(m.free, m.ft, GRID[m.free], budget[0], rule, directions, previous)
    o = select(m.cells, m.ot, m.xy, budget[1], rule, directions, previous)
    reduced.free, reduced.ft = m.free[f], m.ft[f]
    reduced.cells, reduced.ot, reduced.xy = m.cells[o], m.ot[o], m.xy[o]
    return reduced


def payload(m):
    return sum(arr.nbytes for arr in vars(m).values())


def reconstruct(src):
    frames = dict(np.load(src/'frames.npz'))
    events = json.loads((src/'events.json').read_text())
    m = Memory()
    for t in range(16):
        frame = {k:v[t] for k,v in frames.items()}
        assert digest(frame)==events[t]['frame']
        m.write(sense(frame,t))
        assert m.digest() == events[t]['writes']['ALL']['snapshot']
    delta = np.diff(frames['eye'][:,:2], axis=0)
    last = delta[np.linalg.norm(delta,axis=1)>1e-6][-1]
    return m, last/np.linalg.norm(last)


def predict(src):
    m, previous = reconstruct(src)
    before = m.digest()
    baseline = {a:query(m,a)['decision'] for a in D}
    rows = []
    for proposal in INTENTS:
        for budget in BUDGETS:
            for rule in RULES:
                start = perf_counter_ns()
                reduced = shrink(m,budget,rule,proposal,previous)
                ns = perf_counter_ns()-start
                snap = reduced.digest()
                assert snap == shrink(m,budget,rule,proposal[::-1]+proposal,previous).digest()
                assert payload(reduced) <= 12*budget[0]+28*budget[1]
                answers = {a:query(reduced,a) for a in D}
                for a in reversed(D):
                    assert answers[a] == query(reduced,a)
                assert reduced.digest()==snap and m.digest()==before
                for a, q in answers.items():
                    rows.append(dict(episode=src.name, hint=proposal[1], angle=a, offered=a in proposal,
                                     free_cap=budget[0], surface_cap=budget[1], policy=rule,
                                     ns=ns, payload=payload(reduced), original=payload(m), snapshot=snap,
                                     full=baseline[a], **q))
    return rows


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def run(src):
    now = lambda: datetime.now(timezone.utc)
    assert __debug__ and json.loads((src/'input_manifest.json').read_text())['seeds']==CFG['dev']
    out = Path('outputs/E2_05_D04')/now().strftime('run_%Y%m%d_%H%M%S_%f')
    env = dict(start=now().isoformat(), device='CPU', python=sys.version, numpy=np.__version__,
               platform=platform.platform(), commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    out.mkdir(parents=True)
    print(out,flush=True)
    save(out/'config.json',dict(source=str(src), budgets=BUDGETS, rules=RULES, intents=INTENTS, seeds=CFG['dev']))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B experiments/E2_05_keep/keep.py '+str(src)+'\n')
    paths = sorted(p for p in (src/'raw').iterdir() if p.is_dir())
    assert len(paths)==12
    rows = [r for path in paths for r in predict(path)]
    # The evaluation table is opened only after the last prediction.
    labels = {(r['episode'],int(r['angle'])):r for r in csv.DictReader(open(src/'results.csv')) if r['policy']=='ALL'}
    for r in rows:
        old = labels[r['episode'],r['angle']]
        assert old['decision']==r['full']
        r.update(reference=float(old['reference']), truth=old['truth'])
    assert len(rows)==len({(r['episode'],r['hint'],r['angle'],r['free_cap'],r['policy']) for r in rows})==7020
    with (out/'results.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    scores = {}
    for cap, _ in BUDGETS:
        for policy in RULES:
            for offered in (True,False):
                sub = [r for r in rows if r['free_cap']==cap and r['policy']==policy and r['offered']==offered]
                metrics = measures(sub)
                metrics['compact_ns'] = metrics.pop('query_ns')
                metrics.update(peak=max(r['payload'] for r in sub), changed=sum(r['decision']!=r['full'] for r in sub),
                               new_leak=sum(r['decision']=='PASS' and r['full']!='PASS' and r['truth']=='PENETRATION' for r in sub))
                scores[f'{cap}-{policy}-{offered}'] = metrics
    save(out/'metrics.json',scores)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),episodes=12,unique=True,order_invariant=True))
    save(out/'input_manifest.json',{str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [src/'results.csv']+[s/name for s in paths for name in ['events.json','frames.npz']]})
    save(out/'environment_report.json',dict(env,end=now().isoformat()))


if __name__=='__main__':
    run(Path(sys.argv[1]))
