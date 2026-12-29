"""Read only sealed C21 products. Recount the post hoc contrasts in the report."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from verify import ROOT, check, verify


def array(root, row, field):
    path = root / row['run']
    seal = (path / 'done.json').read_bytes()
    check(hashlib.sha256(seal).hexdigest() == row['evidence_sha256'], row['task'])
    pins = json.loads(seal)
    check(pins['summary'] == hashlib.sha256((ROOT/(row['task']+'.json')).read_bytes()).hexdigest(),
          'published digest')
    data = (path / (field+'.npz')).read_bytes()
    check(pins[field] == hashlib.sha256(data).hexdigest(), field)
    return np.load(io.BytesIO(data), allow_pickle=False)


def recount(root):
    with (ROOT / 'runs.csv').open() as f:
        rows = {r['task'][4:]: r for r in csv.DictReader(f)}
    with array(root, rows['i1'], 'predictions') as p, array(root, rows['i1'], 'private') as loc:
        hits = loc['queue__H'] & loc['hit__H']
        check(hits.sum() == 23 and (hits & (p['risk__H'] < 0)).sum() == 19, 'ungated hits')
    with array(root, rows['b4'], 'scores') as b, array(root, rows['d2'], 'decisions') as v:
        gaps = b['gaps'].reshape(108, 3, 2, 3)
        hazard = gaps < -.001
        flip = hazard.any(1) & ~hazard.all(1)
        state = v['fresh__t1_cover_416']
        unknown = state == 'UNKNOWN'
        check(np.array_equal(state, v['fresh__u832_0']), 'full comparison')
        check(flip.sum() == 188 and unknown.sum() == 189 and unknown[flip].all(), 'future forks')
        check(np.array_equal(hazard.all(1), state == 'REJECT'), 'always dangerous')
        check(np.array_equal(np.argwhere(unknown & ~flip), [[97, 0, 2]]), 'one unresolved contact')
        check(abs(gaps[97, :, 0, 2]).min() <= .001, 'contact band')
        print('Always penetration, mixed, always legal:', hazard.all(1).sum(), flip.sum(),
              (~hazard).all(1).sum())
        old = v['past__t0_cover_416']
        check(np.array_equal(state, v['fresh__t0_cover_416']), 'same scheduled columns')
        check((old[old != 'UNKNOWN'] == state[old != 'UNKNOWN']).all() and
              ((old == 'UNKNOWN') & (state == 'PASS')).sum() == 33, 'fresh pass gain')
        for index in [(0, 1, 1), (0, 1, 2), (97, 0, 2)]:
            i, j, k = index
            print(index, gaps[i, :, j, k].round(6), v['past__t0_cover_416'][index], state[index])
    for key in ('requests', 'evidence', 'decisions'):
        with array(root, rows['d2'], key) as a, array(root, rows['d3'], key) as b:
            for name in b.files:
                if name.endswith(('t0_cover', 't1_cover', 't0_H', 't1_H', 'u832_0')):
                    pair = name.replace('_H', '_free_H') + ('' if '832' in name else '_208')
                    check(np.array_equal(a[pair], b[name]), key+' '+name)
            if key == 'decisions':
                for t in ('past__t0_', 'fresh__t1_'):
                    h = b[t+'H'] == 'PASS'
                    for arm in ('E', 'margin', 'opposite_H', 'short', 'side_swap'):
                        other = b[t+arm] == 'PASS'
                        print(t, arm, 'H unique / other unique', (h & ~other).sum(),
                              (~h & other).sum())
    print('Matched receipts OK.')


if __name__ == '__main__':
    verify()
    recount(Path(sys.argv[1]))
