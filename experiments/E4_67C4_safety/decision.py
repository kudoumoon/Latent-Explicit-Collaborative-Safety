"""Evaluate fixed policies over immutable V3 queries. No persistent updates."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.change import PANEL, check, sha


def choose(scores, full):
    policy = {'V3': (), 'first': (0,), 'second': (1,), 'both': (0, 1)}
    geom = [-v[-1]['gap'] for v in full]
    for k, v in dict(scores, geometry=geom).items():
        check(len(v) == 2 and np.isfinite(v).all(), 'priority')
        s = int(np.argmax(v))
        policy[k] = (s,)
        if k == 'joint':
            policy['opposite'] = (1-s,)
    return policy


def evaluate(record, obs, selected):
    counts = Counter(routes=len(selected))
    changes = []
    for s in range(2):
        for j, truth in enumerate(record['truth'][s]):
            prev = obs['full'][s][j]
            q = obs['recent'][s][j] if s in selected else prev
            a, b = prev['decision'], q['decision']
            check(b in ('PASS', 'UNKNOWN', 'REJECT'), 'state')
            if b == 'PASS':
                check(q['sufficient'] and q['missing'] == 0 and q['reason'] == 'sampled_free', 'free')
            if b == 'REJECT':
                check(q['sufficient'] and q['physical'] == 'PENETRATION', 'rejection')
            counts[truth+'_'+b] += 1
            if a != b:
                counts[truth+'_'+a+'_to_'+b] += 1
                changes.append([s, j, truth, a, b])
    return counts, changes


def main(out, pack, phys, d):
    check(sha(pack/'truth.json') == PANEL, 'panel')
    check(sha(phys/'index.json') == '1813c3e071af9af55998d77414a11f57ab75950ccd3a70bcdcde5fc98b332e88',
          'physical replay')
    states = json.loads((pack/'truth.json').read_bytes())
    queries = json.loads((phys/'index.json').read_bytes())['queries']
    scores = json.loads((d/'rows.json').read_bytes())
    tables = defaultdict(lambda: defaultdict(Counter))
    logs = []
    for rec, row in zip(states, scores, strict=True):
        ob = queries[row['i']]
        check(ob['seen'] == rec['seen'] == row['seen'] and row['i'] == rec['i'], 'join')
        if row['seen']:
            picks = choose(row['scores'], ob['full'])
            fields = ['visible', rec['state'].rstrip('01')]
        else:
            picks = {'V3': ()}
            fields = ['blind']
        log = dict(group=rec['group'], state=rec['state'], seen=row['seen'], policies={})
        for name, pick in picks.items():
            counts, changes = evaluate(rec, ob, pick)
            for k in fields:
                tables[k][name].update(counts)
            log['policies'][name] = dict(pick=pick, counts=counts, changes=changes)
        logs.append(log)
    for tag, policies in tables.items():
        if tag == 'blind':
            continue
        policies['uniform'] = {k: v/2 for k, v in (policies['first']+policies['second']).items()}
        n = {'visible': 90, 'static': 18, 'remove': 36, 'color': 36}[tag]
        for method, table in policies.items():
            check(table['routes'] == n*(0 if method == 'V3' else 2 if method == 'both' else 1),
                  'budget')
    (out/'private.json').write_text(json.dumps(logs))
    (out/'summary.json').write_text(json.dumps(dict(metrics=tables, d=sha(d/'rows.json'),
                                                    counts=len(logs)), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
