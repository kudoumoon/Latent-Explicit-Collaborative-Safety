"""E19-P4. Render a physical prefix, then read-only predictions, then references."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'E1_9_corner'))
from corner import ANGLES, CrossRoom, Memory, layout, physics, query, route, sense, state, write_csv
from probe import digest
from score_corner import lower
from pairs import Packed

MAPS = ('REF', 'LATEST', 'OLD', 'PREV', 'CURRENT')
MARGINS = {'M5': .005, 'M25': .025}
POLICIES = (*MAPS, *MARGINS)
SIDES = ('00', '01')


def decision(memory, name, angle):
    view = memory.view() if isinstance(memory, Packed) else memory
    answer = query(view, angle)
    if (name in MARGINS and answer['decision'] == 'PASS' and answer['gap'] is not None
            and answer['gap'] <= MARGINS[name]):
        answer['decision'] = 'UNKNOWN'
    return answer


def predict(memory, name):
    snapshot = memory.digest()
    payload = sum(x.nbytes for x in vars(memory).values())
    answers = {}
    for angle in ANGLES:
        start = perf_counter_ns()
        q = decision(memory, name, angle)
        elapsed = perf_counter_ns() - start
        # Diagnostic only. Removing all second slots should remove the rejection.
        newest = query(memory.view(0), angle)['decision'] if name == 'OLD' else None
        answers[angle] = dict(**q, ns=elapsed, snapshot=snapshot, payload=payload, newest=newest)
    for angle in reversed(ANGLES):
        q = decision(memory, name, angle)
        assert all(answers[angle][k] == v for k, v in q.items())
    assert memory.digest() == snapshot
    return answers


def observe(scene, side, path, folder):
    maps = {p: Memory() if p == 'REF' else Packed() for p in MAPS}
    room = CrossRoom(scene, side)
    events, frames = [], []
    try:
        for t, pose in enumerate(path):
            start = perf_counter_ns()
            f = room.sample(pose)
            mid = perf_counter_ns()
            s = sense(f, t)
            end = perf_counter_ns()
            frames.append({k: f[k] for k in ('rgb', 'depth', 'valid', 'K', 'camera_to_world', 'eye')})
            updates = {}
            for name, m in maps.items():
                if name == 'CURRENT' and t < 42:
                    continue
                a = perf_counter_ns()
                stats = m.write(s) if name == 'REF' else m.write(s, name if name != 'CURRENT' else 'LATEST')
                updates[name] = dict(ns=perf_counter_ns()-a, digest=m.digest(), **stats)
                assert stats['bytes'] <= 40 * 123**2
            assert all(np.array_equal(maps[p].free, maps['REF'].free) for p in ('LATEST','PREV','OLD'))
            events.append(dict(t=t, time=.2*t, pose=pose.tolist(), frame=digest(frames[-1]),
                               move=(pose-path[max(t-1,0)]).tolist(), render_ns=mid-start,
                               sense_ns=end-mid, updates=updates))
    finally:
        room.close()
    np.savez_compressed(folder/'frames.npz', **{k: np.stack([v[k] for v in frames]) for k in frames[0]})
    (folder/'events.json').write_text(json.dumps(events, allow_nan=False))
    for p, m in maps.items():
        np.savez_compressed(folder/(p+'.npz'), **vars(m))
    answers = {p: predict(maps['LATEST' if p in MARGINS else p], p) for p in POLICIES}
    return answers, events


def cluster(seed, raw):
    scene = layout(seed)
    path = route(scene['a'], scene['b'])
    assert len(path) == 43
    answers, events = {}, {}
    for b in SIDES:
        folder = raw / f'{seed}_{b}'
        folder.mkdir()
        answers[b], events[b] = observe(scene, b, path, folder)
    assert events['00'][-1]['frame'] == events['01'][-1]['frame']
    assert [e['pose'] for e in events['00']] == [e['pose'] for e in events['01']]
    for angle in ANGLES:
        assert all(v == answers['01']['CURRENT'][angle][k]
                   for k, v in answers['00']['CURRENT'][angle].items() if k != 'ns')
    rows, actions = [], []
    for b in SIDES:
        prefix, gaps = physics(scene, b, path)
        np.save(raw/f'{seed}_{b}'/'gaps.npy', gaps)
        actions.append(dict(seed=seed, bits=b, steps=42, meters=scene['a']+2*scene['b'],
                            prefix_gap=prefix, collisions=0, current=events[b][-1]['frame']))
        for a, g in zip(ANGLES, gaps.min(1)):
            assert b == '01' or state(g) == 'FREE'
            for p in POLICIES:
                rows.append(dict(seed=seed,bits=b,angle=a,policy=p,**answers[b][p][a],
                                 min_m=g,reference=state(g),stable=int(state(g)==state(g-.0005))))
    return rows, actions


def compare(panel):
    counts = dict(saved=0, deep_old=0, new_leak=0, new_stop=0, reopened=0, changes=0)
    for base, other in panel:
        risk = base['reference'] == 'PENETRATION'
        was, now = base['decision'] == 'PASS', other['decision'] == 'PASS'
        counts['changes'] += base['decision'] != other['decision']
        if was and not now:
            counts['saved' if risk else 'new_stop'] += 1
            if base['min_m'] < -.005 and other['decision'] == 'REJECT' and other['newest'] == 'PASS':
                counts['deep_old'] += 1
        if now and not was:
            counts['new_leak' if risk else 'reopened'] += 1
    return counts


def event(counts):
    return int(counts['deep_old'] > 0 and counts['new_leak'] == counts['new_stop'] == 0)


def rates(rows):
    def rate(num, den):
        return [num, den, num/den if den else None]
    passing = [x for x in rows if x['decision']=='PASS']
    danger = sum(x['reference']=='PENETRATION' for x in rows)
    leak = sum(x['reference']=='PENETRATION' for x in passing)
    safe = len(rows)-danger
    return dict(leak=rate(leak,danger), FSR=rate(leak,len(passing)),
                safe_stop=rate(safe-len(passing)+leak,safe), coverage=rate(len(passing),len(rows)),
                unknown=rate(sum(x['decision']=='UNKNOWN' for x in rows),len(rows)),
                contact=rate(sum(x['reference']=='CONTACT' for x in passing),
                             sum(x['reference']=='CONTACT' for x in rows)),
                ambiguous=sum(not x['stable'] for x in rows),
                peak_terminal_bytes=max(x['payload'] for x in rows),
                query_us_p50_p95=np.percentile([x['ns']/1000 for x in rows],[50,95]).tolist())


def score(rows, actions, seeds):
    idx = {(r['seed'],r['bits'],r['policy'],r['angle']):r for r in rows}
    assert len(idx)==len(rows)==len(seeds)*2*len(POLICIES)*len(ANGLES)
    assert len(actions)==len(seeds)*2
    assert {(r['seed'],r['bits']) for r in actions}=={(s,b) for s in seeds for b in SIDES}
    assert all(np.isfinite(r['min_m']) and (r['gap'] is None or np.isfinite(r['gap'])) for r in rows)
    flags = []
    for seed in seeds:
        for b in SIDES:
            for p in POLICIES:
                counts = compare([(idx[seed,b,'LATEST',a],idx[seed,b,p,a]) for a in ANGLES])
                flags.append(dict(seed=seed,bits=b,policy=p,**counts,
                                  R1=event(counts) if b=='01' and p=='OLD' else None))
    n = len(seeds)
    k = sum(x['R1'] or 0 for x in flags)
    lo, hi = lower(k,n), 1-lower(n-k,n)
    groups = {b:{p:rates([r for r in rows if r['policy']==p and b in ('all',r['bits'])])
                 for p in POLICIES} for b in (*SIDES,'all')}
    stats = dict(k=k,n=n,ci95=[lo,hi],target=.05,
                 outcome='SUPPORTED' if lo>.05 else 'REFUTED' if hi<.05 else 'INCONCLUSIVE')
    return dict(hypotheses=dict(R1=stats),policies=groups), flags
