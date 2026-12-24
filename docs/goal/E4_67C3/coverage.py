"""Post-hoc overlap of the frozen C3 view and action evaluations. No fitting."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def load(folder, name, expected):
    p = folder/name
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError('input changed')
    return np.load(p, allow_pickle=False)


def main(scored, dev, geom):
    panel = json.loads((geom/'index.json').read_bytes())
    pin = json.loads((dev/'index.json').read_bytes())
    rows = list(map(json.loads, (scored/'private.jsonl').read_text().splitlines()))
    counts = Counter()
    differences = []
    for i in pin:
        cells = load(dev, i+'.npy', pin[i])
        with load(geom, i+'.eval.npz', panel[i]['evaluation']) as x:
            pts = x['count']
        n = pts.shape[1]//390
        pairs = [(a, b) for a in range(n) for b in range(n) if abs(a-b) >= 2]
        linked = np.zeros((n, 390), bool)
        if len(pairs) != len(cells):
            raise ValueError('view extent')
        for j, (a, b) in enumerate(pairs):
            linked[a] |= cells[j] >= 0
        linked = linked.ravel()
        for r in rows:
            if r['i'] != i or r['label'] != 'BLOCK':
                continue
            hit = pts[r['a']] > 0
            counts['block'] += 1
            counts['supported'] += int(hit.any())
            counts['supported_linked'] += int((hit & linked).any())
            for m in ('CG', 'CH', 'C', 'H'):
                ix = r['address'][m]
                ok = ix >= 0 and linked[ix]
                counts[m+'_linked'] += int(ok)
                counts[m+'_hit_linked'] += int(ok and hit[ix])
                counts[m+'_hit'] += int(r['hits'][m] > 0)
                counts[m+'_disagree_CH'] += int(bool(r['hits'][m]) != bool(r['hits']['CH']))
            if r['address']['CG'] != r['address']['CH']:
                counts['changed'] += 1
                counts['changed_CH_linked'] += int(linked[r['address']['CH']]) if r['address']['CH'] >= 0 else 0
            if not r['hits']['CG'] and r['hits']['CH']:
                differences.append(r)
                counts['gains_linked'] += int(linked[r['address']['CH']])
    for k in ('i', 'group', 'a'):
        counts['distinct_'+k] = len({r[k] for r in differences})
    counts['distinct_CH_address'] = len({r['address']['CH'] for r in differences})
    observations = []
    for r in differences:
        with load(geom, r['i']+'.npz', panel[r['i']]['sha']) as f:
            observations.append(dict(f))
    match = {}
    for key in ['poses', 'moves', 'K', 'R']:
        match[key] = all(np.array_equal(x[key], observations[0][key]) for x in observations[1:])
    print(json.dumps(dict(counts=counts, equal_across_gains=match,
                          gained_pixels=[r['hits']['CH'] for r in differences]), indent=2))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
