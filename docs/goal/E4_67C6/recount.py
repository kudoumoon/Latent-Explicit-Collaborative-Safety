"""Descriptive cross-check from the sealed private archive. No fitting."""
from pathlib import Path
import json
import sys
import statistics as st

score, geom = map(Path, sys.argv[1:])
import numpy as np
raw = json.loads((score/'private.json').read_bytes())
result = {}
for m, rows in raw['diagnostic'].items():
    blocks = live = 0
    for i in set(r['i'] for r in rows):
        with np.load(geom/(i+'.eval.npz')) as y:
            for r in rows:
                if r['i'] == i:
                    n = int((y['count'][r['a']] > 0).sum())
                    blocks += n
                    live += r['values']['count']
    d = result[m] = dict(observed_blocks=blocks, addressable_blocks=live)
    for key in ['all', 'hit', 'missed_hit']:
        sub = [r for r in rows if key == 'all' or (r['values']['hit'] and
               (key == 'hit' or not r['values']['alarm']))]
        v = [r['values'] for r in sub]
        pairs = [r['all_support']-r['control'] for r in v if 'control' in r]
        d[key] = dict(n=len(v), groups=len(set(r['group'] for r in sub)),
                      alarm=sum(r['alarm'] for r in v),
                      no_address=sum(r['count']==0 for r in v))
        if pairs:
            d[key].update(matched=len(pairs), delta_median=st.median(pairs),
                          delta_mean=st.mean(pairs), wins=sum(p > 0 for p in pairs),
                          ties=pairs.count(0))
    if m == 'geometry':
        continue
    by_group = {}
    for r in rows:
        a = r['values']
        if 'control' in a:
            by_group.setdefault(r['group'], []).append(a['all_support']-a['control'])
    d['group_mean_drops'] = sorted(st.mean(a) for a in by_group.values())
    d['max_gap'] = max(r['values']['coverage_gap'] for r in rows if 'control' in r['values'])

groups = {}
for r in raw['history']:
    y = r['labels']
    for j in range(6, 20):
        if {y[j], y[j+14]} != {'BLOCK', 'FREE'}:
            continue
        a, b = (j, j+14) if y[j] == 'BLOCK' else (j+14, j)
        v = groups.setdefault(r['group'], dict(n=0, joint=0, NPW=0))
        v['n'] += 1
        for m in ('joint', 'NPW'):
            z = r['logits'][m]
            v[m] += (z[a] > z[b])+.5*(z[a] == z[b])
result['mirror_groups'] = sorted(groups.values(), key=lambda v: (v['n'], v['joint'], v['NPW']))
print(json.dumps(result, indent=2, allow_nan=False))
