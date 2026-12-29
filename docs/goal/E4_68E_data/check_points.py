"""Follow-up scorer-side checks. Same last-frame support, and timing resolution."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np

from profile_f3 import PIN, check, read, rows, dump


def intervals(data, key):
    arr = data[key]
    missing = np.isnan(arr).all(axis=-1)
    check(np.all(missing | np.isfinite(arr).all(axis=-1)), key)
    check(np.all(missing | ((arr[..., 0] >= 0) & (arr[..., 0] <= arr[..., 1])
                           & (arr[..., 1] <= 1))), key)
    return ~missing


def extract(folder, h, truth, count):
    with np.load(folder / 'relations' / (h + '.npz'), allow_pickle=False) as z:
        xyz = z['txy']
        keys = z['candidate_keys'].astype(str)
        y = np.array([truth[k]['labels']['lecs'] for k in keys])
        active = z['edge_e']
        action = z['edge_d']
        old = intervals(z, 'old_hit_s')
        now = intervals(z, 'now_hit_s')
        upper = z['synced_min_m']
        last = (xyz[:, 0] == 48) & ((z['source_flags'] & 2) != 0)
        check(last.any(), 'empty support')
        z_speed = z['motion_speed_bound_m_s']
        age = xyz[:, 0] < 48
        for j in np.flatnonzero(y == 'BLOCK'):
            ii = active[action == j]
            if not len(ii):
                continue
            if not (old[ii, j] | now[ii, j]).any() and np.min(upper[ii, j]) < -.001:
                count['miss_both'] += 1
                count['earlier_hit'] += int((age[ii] & (upper[ii, j] < -.001)).any())
                count['miss_joint_' + ('fixed' if not np.any(z_speed) else 'moving')] += 1
        xy = xyz[last, 1:]
        check(len(xy) == len(np.unique(xy, axis=0)), 'duplicate auxiliary site')
        v = np.linalg.norm(z['velocity_xy_m_s'], axis=1)
        margin = (z['motion_speed_bound_m_s'][last, None] + v[None, :]) / 3840 + 6e-6
        return dict(h=h, y=y, xy=xy, depth=z['depth_m'][last], loc=z['part_local_m'][last],
                    world=z['at_decision_m'][last], v=z['velocity_xy_m_s'], up=upper[last],
                    lo=upper[last] - margin, frozen=now[last],
                    first=z['synced_ticks'][last, :, 1], keys=keys)


def audit(directory, cases):
    meta = read(directory / 'metadata/lineage.json')['histories']
    check(len(meta) == 3 and all(h['family'] == 'F3' and h['split'] == 'train' for h in meta),
          'scope')
    folder = directory / 'scoring'
    truth, ev, timing = [rows(folder / (s + '.json')) for s in
                          ('physical_truth', 'evidence_state', 'timing')]
    c = Counter()
    items = [extract(folder, rec['history_key'], truth, c) for rec in meta]
    for a, b in combinations(items, 2):
        for name in ('xy', 'depth', 'frozen', 'v'):
            check(np.array_equal(a[name], b[name]), name)
        for name in ('loc', 'world'):
            check(np.max(np.abs(a[name] - b[name])) < 1e-6, name)
        diff = (a['y'] == 'BLOCK') != (b['y'] == 'BLOCK')
        for j in np.flatnonzero(diff):
            x, other = (a, b) if a['y'][j] == 'BLOCK' else (b, a)
            key = x['keys'][j]
            xyz = x['xy']
            gap = np.minimum(-x['up'][:, j], other['lo'][:, j])
            match = gap > .001
            c['n'] += 1
            c['admitted_' + other['y'][j]] += 1
            c['state_' + ev[key]['state']] += 1
            c['any_1mm'] += int(match.any())
            c['any_5mm'] += int((gap > .005).any())
            c['any_10mm'] += int((gap > .01).any())
            c['any_20mm'] += int((gap > .02).any())
            c['no_static'] += int(not x['frozen'][:, j].any() and match.any())
            if not match.any():
                continue
            first = x['first'][match, j]
            check(np.min(first) >= 0, 'point hit clock')
            lo, hi = timing[key]['seconds_to_first_penetration_at_decision']
            t = float(np.min(first)) / 1920
            c['within_frame'] += int(max(abs(t - lo), abs(t - hi)) <= 1/24)
            c['later_than_frame'] += int(t > hi + 1/24)
            c['earlier_than_frame'] += int(t < lo - 1/24)
            if directory.name.endswith('007') and j == 0:
                ii = np.flatnonzero((xyz == (290, 158)).all(axis=1))
                check(len(ii) == 1, 'case')
                idx = ii[0]
                cases.append(dict(h=x['h'][-6:], other=other['h'][-6:], t=t, lower=lo, upper=hi,
                                  point=x['up'][idx, j], paired=other['lo'][idx, j]))
    return c


def main(root, private):
    check(sha256((root / 'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'manifest')
    cases, groups = [], {}
    for p in sorted(root.glob('Sample_*')):
        groups[p.name[-2:]] = audit(p, cases)
    total = sum(groups.values(), Counter())
    check(len(groups) == 13 and total['n'] == 90 and total['miss_both'] == 42, 'denominators')
    dump(private, cases)
    print(json.dumps(dict(total=total, groups=groups, pin=PIN), indent=2, sort_keys=True))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
