"""Recount fixed-budget ranks from the frozen traces. Offline only, no new policy."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def recount(replay):
    data = replay.read_bytes()
    if hashlib.sha256(data).hexdigest() != read('c25demo1.receipt.json')['replay']:
        raise ValueError('unrecognized trace')
    runs = json.loads(data)
    stop = read('c25stop1.json')
    result = {}
    for arm in ('early', 'early_static', 'early_center', 'early_center_static'):
        rows = [r for r in runs[arm+'__proof'] if 'after' in r]
        initial = [r for r in runs[arm+'__initial'] if 'after' in r]
        if not all({k: r[k] for k in r if k not in ('reads','final','stop')} ==
                   {k: s[k] for k in s if k not in ('reads','final','stop')}
                   and r['reads'][0] == s['reads'][0] for r,s in zip(rows, initial, strict=True)):
            raise ValueError('incompatible prefix')
        mask = [(len(x['reads']) == 2, len(y['reads']) == 2) for x,y in zip(initial, rows)]
        ref = stop[arm]
        if len(rows) != ref['always']['pool'] or ref['always']['remaining']:
            raise ValueError('not all misses resolved with second read')
        order = [next(i for i, r in enumerate(rows)
                      if all(r[k] == target[k] for k in ('history','side','length')))
                 for target in ref['never']['remaining']]
        k = ref['proof']['second']
        stats = {}
        for key in ('risk','after','initial_q','updated_q','product'):
            values = [r['after']*r['updated_q'] if key == 'product' else r[key] for r in rows]
            ranks = sorted(range(len(rows)), key=lambda i: -values[i])
            if values[ranks[k-1]] == values[ranks[k]]:
                raise ValueError('tie at budget')
            indices = [ranks.index(i)+1 for i in order]
            stats[key] = dict(ranks=indices, recovered=sum(j <= k for j in indices))
        result[arm] = dict(n=len(rows), paid=k, opportunities=ref['never']['remaining'],
                           both_initialOnly_updatedOnly_neither=[mask.count(v) for v in
                           [(True,True),(True,False),(False,True),(False,False)]], stats=stats)
    return result


if __name__ == '__main__':
    print(json.dumps(recount(Path(sys.argv[1])), sort_keys=True, indent=2))
