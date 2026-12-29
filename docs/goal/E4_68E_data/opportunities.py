"""Double-check site overlap without subsampling the actions. Scoring use only."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import math
import sys

import numpy as np
from profile_f3 import PIN, check, dump, read, rows


def audit(folder, details):
    route = read(folder / 'metadata/lineage.json')['histories']
    check(len(route) == 3 and all(h['split'] == 'train' and h['family'] == 'F3'
                                 for h in route), 'scope')
    root = folder / 'scoring'
    truth = rows(root / 'physical_truth.json')
    u, outcomes, points = [], [], []
    for rec in route:
        with np.load(root / 'relations' / (rec['history_key'] + '.npz'), allow_pickle=False) as z:
            h = z['candidate_keys'].astype(str)
            y = np.array([truth[k]['labels']['lecs'] == 'BLOCK' for k in h])
            use = (z['txy'][:, 0] == 48) & np.isin(z['source_flags'], [2, 3])
            points.append(z['txy'][use])
            speed = np.linalg.norm(z['velocity_xy_m_s'], axis=1)
            raw = z['synced_min_m'][use]
            lower = raw - (z['motion_speed_bound_m_s'][use, None] + speed) / 3840 - .000006
            u.append(np.where(y, raw < -.001, lower > .001))
            outcomes.append(y)
    check(all(np.array_equal(points[0], row) for row in points), 'common')
    y = np.stack(outcomes)
    js = np.flatnonzero(y.max(axis=0) != y.min(axis=0))
    b = np.logical_and.reduce(u)
    s = Counter()
    n = len(b)
    for j in js:
        m = int(b[:, j].sum())
        s['triads'] += 1
        for k in (1, 2, 4):
            s['uniform_' + str(k)] += 1 - math.comb(n-m, k) / math.comb(n, k)
    for j, k in combinations(js, 2):
        pair = b[:, j] & b[:, k]
        both = y[:, j] & y[:, k]
        disjoint = not np.any(pair)
        same_length = abs(speed[j]-speed[k]) <= 1e-6
        s['pairs'] += 1
        s['equal_length'] += int(same_length)
        s['disjoint'] += int(disjoint)
        s['disjoint_equal'] += int(disjoint and same_length)
        s['disjoint_same_labels'] += int(disjoint and np.array_equal(y[:, j], y[:, k]))
        s['both_danger_some_history'] += int(both.any())
        need_two = [int(i) for i in np.flatnonzero(both) if not np.any(u[i][:, j] & u[i][:, k])]
        s['some_history_disjoint_joint_danger'] += int(bool(need_two))
        if disjoint:
            details.append(dict(group=folder.name[-2:], pair=[int(j), int(k)], length=[speed[j], speed[k]],
                                labels=y[:, [j, k]].astype(int).tolist(), need_two=need_two,
                                sizes=[int(b[:, j].sum()), int(b[:, k].sum())]))
    return s


def main(pack, private):
    check(sha256((pack / 'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'manifest')
    details = []
    groups = {p.name[-2:]: audit(p, details) for p in sorted(pack.glob('Sample_*'))}
    total = sum(groups.values(), Counter())
    check(total['triads'] == 45 and total['pairs'] == 88 and total['disjoint'] == 32, 'roster')
    dump(private, details)
    print(json.dumps(dict(total=total, groups=groups, pin=PIN), sort_keys=True, indent=2))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
