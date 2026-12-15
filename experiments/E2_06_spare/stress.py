"""R2: stress action margins using the frozen D05 online implementation."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'E2_06_range'))
import spare
from field import D, Door, query, sense, save, state, digest, interval, measures

CFG = json.loads((HERE/'config.json').read_text())
POLICIES = CFG['policies']
assert CFG['budget']==spare.CFG['budget'] and POLICIES==list(spare.RULES)


def measured(scans,policy):
    timings = {}
    def timed(m,a):
        start = perf_counter_ns()
        result = query(m,a)
        elapsed = perf_counter_ns()-start
        timings.setdefault(a,elapsed)
        return result

    # Process-local instrumentation, including the original reverse order check.
    assert spare.query is query
    spare.query = timed
    try:
        answers,history = spare.replay(scans,policy)
    finally:
        spare.query = query
    return [dict(policy=policy,angle=a,t=15,ns=timings[a],**r) for a,r in answers.items()], history


def cluster(seed, root, dev):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(*CFG['x']), rng.uniform(-.1,.1)
    target = int(rng.choice(CFG['angles']))
    theta = np.deg2rad(target)
    u = rng.uniform(*CFG['offset_m'])
    widths = {k:(x+.12)*np.tan(theta)+(.25+d)/np.cos(theta)
              for k,d in [('PENETRATION',-u),('CONTACT',0.),('FREE',u)]}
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
            primary = None
            for policy in POLICIES:
                results, history = measured(scans,policy)
                fingerprints = [e['primary'] for e in history]
                if primary is None:
                    primary = fingerprints
                assert primary == fingerprints
                batch.extend(results)
                trace.extend(history)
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
            runs.append(dict(episode=episode, target=target, u=u, x=x, y=y, half_width=width, sign=sign,
                             min_gap=float(prefix.min()), view=views[-1], executed_candidates=0))
            for r in batch:
                ref = float(gaps[list(D).index(r['angle'])].min())
                if abs(r['angle'])==target:
                    assert state(ref)==kind
                rows.append(dict(episode=episode,timing=timing,reference=ref,truth=state(ref),**r))
    assert len(set(views)) == 1
    return rows, runs, events


def contrasts(rows):
    grouped = {}
    for r in rows:
        seed = int(r['episode'].split('_')[0])
        grouped.setdefault(seed,{}).setdefault((r['episode'],r['angle']),{})[r['policy']] = r
    results = []
    for seed, pairs in grouped.items():
        assert len(pairs)==78
        c = dict(seed=seed)
        for a,b in [('spread','last'),('oldest','last'),('spread','oldest'),('oldest','spread')]:
            saved = stops = new = released = 0
            for methods in pairs.values():
                r,s = methods[a],methods[b]
                assert r['reference']==s['reference'] and r['missing']==s['missing']
                gain = int(r['decision']=='PASS')-int(s['decision']=='PASS')
                if b=='last':
                    assert gain<=0
                if r['truth']=='PENETRATION':
                    saved += int(gain<0)
                    new += int(gain>0)
                else:
                    stops += int(gain<0)
                    released += int(gain>0)
            for k,v in dict(saved=saved,stops=stops,new=new,released=released).items():
                c[f'{a}_{b}_{k}'] = v
        c['event'] = int(c['spread_last_saved']>0 and c['spread_last_stops']==0 and c['spread_last_new']==0)
        results.append(c)
    return results


def hypothesis(clusters,formal):
    hits = sum(c['event'] for c in clusters)
    lo,hi = interval(hits,len(clusters))
    outcome = 'SUPPORTED' if lo>.05 else 'REFUTED' if hi<.05 else 'INCONCLUSIVE'
    return dict(SPARE=dict(hits=hits,n=len(clusters),ci=[lo,hi],outcome=outcome if formal else 'DEVELOPMENT'))


def aggregate(rows, events):
    result = {}
    for p in POLICIES:
        trace = [e for e in events if e['rule']==p]
        result[p] = dict(peak=max(e['payload'] for e in trace),
                         full=sum(e['surface']==48 for e in trace),
                         median_write_ns=median(e['ns'] for e in trace),
                         **{k:measures([r for r in rows if r['policy']==p and r['timing']==k])
                            for k in ['early','late']})
    return result


def diagnostics(rows):
    counts = Counter((r['policy'],r['timing'],r['truth'],r['observed'],r['decision']) for r in rows)
    return [dict(policy=p,timing=t,truth=a,observed=b,decision=c,n=n)
            for (p,t,a,b,c),n in sorted(counts.items())]
