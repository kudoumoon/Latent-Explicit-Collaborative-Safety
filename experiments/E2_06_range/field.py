"""Bounded horizontal slice. A mask can discard evidence but never produce it."""
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'E2_05_route'))
from route_g import Door, D, Memory, compact, save, sense, measures, digest, state, interval
from door import query, squared, GRID
from wms.evidence import Scan

CFG = json.loads((HERE/'config.json').read_text())
POLICIES = CFG['policies']


def mask(xy, eye, shape, t, hint=None):
    delta = xy-eye
    if shape == 'H':
        assert hint in CFG['hints']
        angle = np.deg2rad(hint if t < 6 else 0)
        return squared(delta, np.array([np.cos(angle),np.sin(angle)])) <= 1.25**2
    if shape == 'L':
        shape = 'S' if t < 6 else 'F'
    if shape == 'F':
        return squared(delta, D[0]) <= 1.25**2
    return np.sum(delta**2, axis=1) <= {'S':1.25, 'W':2.25, 'A':3.}[shape]**2


def advance(m, scan, policy, budget, hint=None):
    free, wall, retain = POLICIES[policy]
    t, eye = scan.tick, scan.eye
    f = scan.free[mask(GRID[scan.free], eye, free, t, hint)]
    o = mask(scan.points, eye, wall, t, hint)
    stats = m.write(Scan(f, scan.cells[o], scan.points[o], eye, t))
    a = mask(GRID[m.free], eye, retain, t, hint)
    b = mask(m.xy, eye, retain, t, hint)
    m.free, m.ft = m.free[a], m.ft[a]
    m.cells, m.ot, m.xy = m.cells[b], m.ot[b], m.xy[b]
    out = compact(m, eye, D[0], (-20, 0, 20), 'UNION', budget)
    size = sum(v.nbytes for v in vars(out).values())
    assert size <= budget[0]*12+budget[1]*28
    return out, dict(free_in=len(f), wall_in=int(o.sum()), merged_bytes=stats['bytes'],
                     radius_drop=int((~a).sum()+(~b).sum()), conflicts=stats['conflicts'],
                     cap_drop=len(m.free)+len(m.cells)-len(out.free)-len(out.cells),
                     live_free=len(out.free), live_wall=len(out.cells), payload=size)


def simulate(scans, policy, budget, hint=None):
    memory, events, rows = Memory(), [], []
    for s in scans[-1:] if policy == 'CURRENT' else scans:
        start = perf_counter_ns()
        memory, stats = advance(memory, s, policy, budget, hint)
        ns = perf_counter_ns()-start
        events.append(dict(t=s.tick, policy=policy, ns=ns, snapshot=memory.digest(),
                           visible=len(s.cells), free=len(s.free), **stats))
    before = memory.digest()
    for angle in D:
        start = perf_counter_ns()
        result = query(memory, angle)
        ns = perf_counter_ns()-start
        rows.append(dict(policy=policy, angle=angle, t=s.tick, ns=ns, snapshot=before, **result))
    for row in reversed(rows):
        assert all(row[k] == v for k,v in query(memory, row['angle']).items())
    assert before == memory.digest()
    return rows, events


def cluster(seed, root, dev):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(.72,.87), rng.uniform(-.1,.1)
    widths = {'narrow':rng.uniform(.30,.40), 'wide':rng.uniform(.57,.68)}
    sign = int(rng.choice([-1,1]))
    path = [(min(0,t-6)*.15, y*max(0,6-t)/6) for t in range(16)]
    rows, runs, events, views = [], [], [], []
    for timing in ['early','late']:
        poses = [(*xy, sign*np.deg2rad(15*min(9,max(0,t-(6 if timing=='late' else 0)))))
                 for t,xy in enumerate(path)]
        for kind,width in widths.items():
            episode = f'{seed}_{timing}_{kind}'
            folder = root/episode
            folder.mkdir()
            room = Door(x,width)
            try:
                frames = [{k:np.asarray(v) for k,v in room.sample(pose).items()} for pose in poses]
            finally:
                room.close()
            np.savez_compressed(folder/'frames.npz', **{k:np.stack([f[k] for f in frames]) for k in frames[0]})
            views.append(digest(frames[-1]))
            scans = []
            for t,f in enumerate(frames):
                k = f['K'].copy()
                k[0,2] = 48.
                scans.append(sense(dict(f,K=k),t))
            batch, trace = [], []
            for hint in CFG['hints']:
                for policy in POLICIES:
                    results, history = simulate(scans,policy,CFG['budget'],hint)
                    batch.extend(dict(hint=hint,**r) for r in results)
                    trace.extend(dict(hint=hint,**e) for e in history)
            save(folder/'predictions.json',batch)
            save(folder/'trace.json',dict(poses=poses, updates=trace))
            events.extend(dict(episode=episode,**e) for e in trace)
            room = Door(x,width)
            try:
                prefix = np.array([[room.gap(*p) for p in np.linspace(a,b,161)]
                                   for a,b in zip(path[:6],path[1:7])])
                gaps = np.array([[room.gap(*p) for p in np.linspace([0.,0.],d,1001)] for d in D.values()])
            finally:
                room.close()
            assert prefix.min()>0 and np.isfinite(prefix).all() and np.isfinite(gaps).all()
            np.savez_compressed(folder/'labels.npz',prefix=prefix,gaps=gaps)
            runs.append(dict(episode=episode, x=x, y=y, half_width=width, sign=sign,
                             min_gap=float(prefix.min()), view=views[-1], executed_candidates=0))
            for r in batch:
                ref = float(gaps[list(D).index(r['angle'])].min())
                rows.append(dict(episode=episode,timing=timing,reference=ref,truth=state(ref),**r))
    assert len(set(views)) == 1
    return rows, runs, events


def aggregate(rows, events):
    metrics = {}
    for p in POLICIES:
        trace = [e for e in events if e['policy']==p]
        metrics[p] = dict(inputs=sum(e['free_in']*12+e['wall_in']*28 for e in trace),
            peak=max(e['payload'] for e in trace), merged=max(e['merged_bytes'] for e in trace),
            median_write_ns=median(e['ns'] for e in trace),
            **{k:measures([r for r in rows if r['policy']==p and r['timing']==k]) for k in ['early','late']})
    return metrics


def contrasts(rows):
    results = []
    for seed in sorted({int(r['episode'].split('_')[0]) for r in rows}):
        paired = {}
        for r in rows:
            if r['episode'].startswith(str(seed)+'_'):
                paired.setdefault(r['policy'],{})[r['episode'], r['hint'], r['angle']] = r
        record = dict(seed=seed)
        for timing in ['early','late']:
            for policy in POLICIES:
                if policy == 'WIDE':
                    continue
                for side in [None,-60,60]:
                    values = dict(released=0, stopped=0, new_leak=0, saved=0)
                    for key,a in paired['WIDE'].items():
                        if timing not in key[0] or side is not None and side != key[1]:
                            continue
                        b = paired[policy][key]
                        assert a['reference'] == b['reference']
                        gain = int(a['decision']=='PASS') - int(b['decision']=='PASS')
                        if gain:
                            if a['truth']=='PENETRATION':
                                values['new_leak' if gain>0 else 'saved'] += 1
                            else:
                                values['released' if gain>0 else 'stopped'] += 1
                    net = values['released']-values['stopped']
                    if timing=='early' and policy=='H_WRITE' and side is None:
                        record.update(event=int(net>=4 and not values['new_leak']),
                                      reverse=int(net<=-4 and not values['saved']))
                    prefix = f'{timing}_{policy}_{side or "all"}_'
                    record.update({prefix+k:v for k,v in dict(net=net,**values).items()})
        results.append(record)
    return results


def hypothesis(clusters, formal):
    n = len(clusters)
    hits = sum(c['event'] for c in clusters)
    lo, hi = interval(hits,n)
    outcome = 'SUPPORTED' if lo>.10 else 'REFUTED' if hi<.10 else 'INCONCLUSIVE'
    return dict(RANGE=dict(n=n, hits=hits, reverse=sum(c['reverse'] for c in clusters),
                           ci=[lo,hi], outcome=outcome if formal else 'DEVELOPMENT'))


def diagnostics(rows):
    from collections import Counter
    counts = Counter((r['policy'],r['timing'],r['hint'],r['truth'],r['observed'],r['decision']) for r in rows)
    return [dict(policy=p,timing=t,hint=h,truth=a,observed=b,decision=c,n=n)
            for (p,t,h,a,b,c),n in sorted(counts.items())]
