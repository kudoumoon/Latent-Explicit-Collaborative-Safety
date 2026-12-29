"""Scorer-only comparison of single-site and movement-specific evidence availability."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

from check_points import extract
from profile_f3 import PIN, check, read, rows, dump, profile


def analyze(directory, detail, fractions):
    meta = read(directory / 'metadata/lineage.json')['histories']
    check(len(meta) == 3 and all(h['family'] == 'F3' and h['split'] == 'train' for h in meta),
          'scope')
    folder = directory / 'scoring'
    truth = rows(folder / 'physical_truth.json')
    views = [extract(folder, rec['history_key'], truth, Counter()) for rec in meta]
    for a, b in combinations(views, 2):
        for field in ('xy', 'depth', 'frozen', 'v'):
            check(np.array_equal(a[field], b[field]), field)
    target = np.stack([v['y'] == 'BLOCK' for v in views])
    js = np.flatnonzero(np.any(target, axis=0) & ~np.all(target, axis=0))
    sets = []
    count = Counter(triads=len(js), sites=len(views[0]['xy']))
    for j in js:
        strength = np.minimum.reduce([-v['up'][:, j] if target[i, j] else v['lo'][:, j]
                                      for i, v in enumerate(views)])
        survive = strength > .001
        strong = strength > .01
        sets.append(survive)
        count['represented'] += int(survive.any())
        count['strong'] += int(strong.any())
        count['points_across_actions'] += int(survive.sum())
        count['frozen_all_miss'] += int(survive.any() and not views[0]['frozen'][:, j].any())
        fractions.append(float(survive.mean()))
        detail.append(dict(group=directory.name[-2:], j=int(j), size=int(survive.sum()),
                           possible=len(survive), labels=[v['y'][j] for v in views]))
    masks = np.stack(sets)
    count['best_single'] = int(masks.sum(axis=0).max())
    count['all_with_one'] = int(count['best_single'] == len(js))
    # Enumerate exact maximum action coverage. Equivalent witness subsets collapse.
    codes = np.unique((1 << np.arange(len(js))) @ masks)
    reachable = np.array([0])
    for budget in range(1, 5):
        reachable = np.unique((reachable[:, None] | codes).reshape(-1))
        count['best_' + str(budget)] = max(int(v).bit_count() for v in reachable)
    check(count['best_1'] == count['best_single'], 'enumeration')
    for u, v in combinations(sets, 2):
        count['action_pairs'] += 1
        if not u.any() or not v.any():
            count['empty'] += 1
        elif np.any(u & v):
            count['overlap'] += 1
        else:
            count['disjoint'] += 1
    return count


def main(pack, private):
    check(sha256((pack / 'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'pin')
    detail, fractions = [], []
    by_group = {p.name[-2:]: analyze(p, detail, fractions) for p in sorted(pack.glob('Sample_*'))}
    total = sum(by_group.values(), Counter())
    check(total['triads'] == 45 and total['sites'] == 5829, 'denominators')
    dump(private, detail)
    print(json.dumps(dict(pin=PIN, total=total, summary=profile(fractions),
                          by_group=by_group), indent=2, sort_keys=True))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
