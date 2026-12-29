"""Separate queues inside each held family. No choice of quotas by outcomes."""
import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).parent


def prefix(rows, site, k):
    edge = float(rows[k-1]['priority'])
    high = equal = ties = 0
    for r in rows:
        s = site[int(r['history']), int(r['side'])]
        n = sum(s['base_'+l] == 'PASS' and s['after_'+l] == 'REJECT'
                and s['truth_'+l] == 'PENETRATION' for l in ('06', '08'))
        score = float(r['priority'])
        if score > edge:
            high += n
        if score == edge:
            equal += n
            ties += 1
    bigger = sum(float(r['priority']) > edge for r in rows)
    return high+(k-bigger)*equal/ties


def balanced(queue, site):
    # Six families. No global ordering between scores of nonidentical fitted readers.
    groups = [[r for r in queue if int(r['history'])//28 == f] for f in range(6)]
    counts = []
    for group in groups:
        assert len(group) == 56
        scores = [float(r['priority']) for r in group]
        assert scores == sorted(scores, reverse=True)
        counts.append([prefix(group, site, k) for k in (4, 5)])
    totals = [sum(c[int(i in chosen)] for i, c in enumerate(counts))
              for chosen in combinations(range(6), 4)]
    return dict(quota4=[c[0] for c in counts], quota5=[c[1] for c in counts],
                low=min(totals), high=max(totals), expected=mean(totals),
                pooled=prefix(queue, site, 28))


def run():
    arms = defaultdict(list)
    with (ROOT/'b68bridge1.memory_requests.csv').open() as f:
        for record in csv.DictReader(f):
            arms[record['arm']].append(record)
    assert all(len(rows) == 336 for rows in arms.values())
    fixed = 'C16_RGB__gap'
    def lookup(name):
        data = {(int(r['history']), int(r['side'])): r for r in arms[name]}
        assert len(data) == 336
        return data
    common = lookup(fixed)
    return {arm: dict(own=balanced(queue, lookup(arm)), fixed=balanced(queue, common))
            for arm, queue in arms.items()}


if __name__ == '__main__':
    expected = run()
    path = ROOT/'within.json'
    if path.exists():
        assert expected == json.loads(path.read_text())
    else:
        with path.open('x') as f:
            json.dump(expected, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
    print(len(expected), 'queues x 2 address rules x 15 balanced allocations verified')
