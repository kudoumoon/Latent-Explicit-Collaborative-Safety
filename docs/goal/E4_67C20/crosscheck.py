"""Audit the two paired observation summaries, including post-hoc F3 cross-tabs."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys


def first(x):
    return next(i for i, value in enumerate(x) if value)


def load(path):
    pins = json.loads((path/'done.json').read_bytes())
    values = []
    for k in ('observations', 'labels', 'summary'):
        data = (path/(k+'.json')).read_bytes()
        if hashlib.sha256(data).hexdigest() != pins[k]:
            raise ValueError('unsealed '+k)
        values.append(json.loads(data))
    return values


def check(a, b):
    obs, y, _ = load(a)
    div, dy, _ = load(b)
    result = {}
    for split in ('train', 'dev'):
        delays, rows = Counter(), Counter()
        for g in obs[split]:
            f = g['features']
            signal = f['signal']
            delays[first(signal['grid'])-first(signal['depth'])] += 1
            label = [y[split][r['trial']][0]['status'] for r in g['rows']]
            rows['positional_labels_differ'] += int(label[f['early'][0]] != label[f['late'][0]])
        out = dict(grid_delay_frames=dict(delays), **rows)
        patterns = Counter()
        for g in div[split]:
            if g['rows'][0]['family'] != 'F3':
                continue
            hits = {(v['i'], v['lag']): v for v in g['features']['lags']}
            pattern = []
            for i, row in enumerate(g['rows']):
                w = [hits[i, lag] for lag in (6, 12)]
                if not all(v['same_pose'] for v in w):
                    raise ValueError('pose change')
                pattern.append(dy[split][row['trial']][0]['status']+'_'+
                               ''.join(str(int(v['depth'] > 0)) for v in w))
            patterns[' '.join(sorted(pattern))] += 1
        out['f3_patterns_lag6_lag12'] = dict(patterns)
        result[split] = out
    return result


if __name__ == '__main__':
    print(json.dumps(check(*map(Path, sys.argv[1:])), sort_keys=True, indent=2))
