"""Descriptive, trusted scorer audit on the sealed training F3 v2 package.

No inference, feature extraction, model selection or rendered future views.
Only aggregate diagnostics leave the scorer. The private case trace stays there.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import math
import sys

import numpy as np


PIN = 'a02d239cd309140d9d1120d7196e18537b7b3547a11836c84b34219b0789171c'
LABELS = ['FREE', 'CONTACT', 'BLOCK']


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    items = read(path)['rows']
    keyed = {item['candidate_key']: item for item in items}
    check(len(keyed) == len(items) == 102, 'key count')
    return keyed


def dump(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        out.write('\n')


def profile(x):
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return dict(n=len(x), five=q.tolist())


def evidence(z, ids, labels, states, counts):
    """Test associated points first. Also form a separate action-blind scorer support."""
    check(list(z['candidate_keys'].astype(str)) == ids, 'candidate order')
    edges, pointers = z['edge_d'], z['edge_e']
    txy, flags = z['txy'], z['source_flags']
    aux = (flags & 2) > 0
    latest = aux & (txy[:, 0] == 48)
    check(np.all(np.isin(flags, [1, 2, 3])), 'source flag')
    upper = z['synced_min_m']
    check(np.isfinite(upper).all(), 'finite minima')
    margin = (z['motion_speed_bound_m_s'][latest, None]
              + np.linalg.norm(z['velocity_xy_m_s'], axis=1)[None, :]) / 3840 + 6e-6
    old = np.isfinite(z['old_hit_s'][:, :, 0])
    now = np.isfinite(z['now_hit_s'][:, :, 0])
    supports = {}
    for j, (key, label) in enumerate(zip(ids, labels, strict=True)):
        s = states[key]
        hits = pointers[edges == j]
        check(len(hits) == s['active_count'], 'edge total')
        if label == 'BLOCK' and len(hits):
            supports[j] = set(hits.tolist())
            counts['active_blocks'] += 1
            counts['linked_pixels'] += len(hits)
            counts['aux_at_touch'] += int(aux[hits].any())
            counts['last_aux_at_touch'] += int(latest[hits].any())
            counts['event_on_grid_4'] += int((txy[hits, 0] % 4 == 0).any())
            timed = upper[hits, j] < -.001
            frozen = old[hits, j] | now[hits, j]
            counts['timed_any'] += int(timed.any())
            counts['some_both_miss_timed_hit'] += int((timed & ~frozen).any())
            counts['all_both_miss_any_timed_hit'] += int(not frozen.any() and timed.any())
            counts['all_now_miss_any_timed_hit'] += int(not now[hits, j].any() and timed.any())
            counts['all_history_both_miss_any_timed_hit'] += int(
                not (old[:, j] | now[:, j]).any() and timed.any())
            counts['both_miss_timed_point_links'] += int((timed & ~frozen).sum())
        if s['local_probe_counts']['LOCAL_REFUTATION']:
            counts['refuted_' + label] += 1
            counts['refuted_' + s['state']] += 1
        if s['event_count'] and all(not lo <= 48 <= hi for lo, hi in s['frame_spans']):
            counts['prior_only_' + label + '_' + s['state']] += 1
        if s['world_count'] and label == 'BLOCK':
            counts['world_grid4'] += int(any(k % 4 == 0 for lo, hi in s['frame_spans']
                                             for k in range(lo, hi + 1)))
    for a, b in combinations(supports.values(), 2):
        counts['within_history_active_pairs'] += 1
        counts['identical_sets' if a == b else 'overlap' if a & b else 'disjoint'] += 1
    counts['aux_last_pixels'] += int(latest.sum())
    return dict(xy=txy[latest, 1:], depth=z['depth_m'][latest],
                lo=upper[latest] - margin, hi=upper[latest], frozen=now[latest])


def group_stats(y, intervals, bank, surfaces, examples):
    c = Counter()
    c['pairs_equal_actions'] = 0
    c['crossings'] = 0
    c['nested'] = 1
    ordered = sorted(range(3), key=lambda i: int(y[i].sum()), reverse=True)
    c['additive_errors'] = min(sum(min(sum(int(y[i, j]) != int(t < k)
                                           for t, i in enumerate(order)) for k in range(4))
                                   for j in range(34)) for order in permutations(range(3)))
    c['ordered_losses'] = sum(int((~y[i] & y[j]).sum()) for i, j in combinations(ordered, 2))
    eq = [(a, b) for a, b in combinations(range(2, 34), 2)
          if abs(np.linalg.norm(bank[a]) - np.linalg.norm(bank[b])) <= 1e-6 and
          np.linalg.norm(bank[a] - bank[b]) >= .001]
    check(len(eq) == 16, 'ALT equal-length roster')
    for i, j in combinations(range(3), 2):
        left, right = surfaces[i], surfaces[j]
        for k in ['xy', 'depth', 'frozen']:
            check(np.array_equal(left[k], right[k]), 'shared frame ' + k)
        c['nested'] &= int(not ((y[i] & ~y[j]).any() and (~y[i] & y[j]).any()))
        for a in np.flatnonzero(y[i] ^ y[j]):
            b, f = (left, right) if y[i, a] else (right, left)
            match = (b['hi'][:, a] < -.001) & (f['lo'][:, a] > .001)
            c['binary_pairs'] += 1
            c['same_pixel_signal'] += int(match.any())
            c['unhit_frozen_same_pixel'] += int((match & ~b['frozen'][:, a]).any())
            c['signal_without_any_frozen'] += int(match.any() and not b['frozen'][:, a].any())
            if match.any():
                t = int(np.flatnonzero(match)[0])
                examples.append(dict(histories=[i, j], dispatch=int(a), block=i if y[i, a] else j,
                                     xy=b['xy'][t].tolist(), upper_b=float(b['hi'][t, a]),
                                     lower_other=float(f['lo'][t, a]), frozen=bool(b['frozen'][t, a])))
        any_cross = False
        for a, b in eq:
            c['pairs_equal_actions'] += 1
            p, q, r, s = [intervals[h][k] for h, k in [(i, a), (i, b), (j, a), (j, b)]]
            if any(u is None for interval in (p, q, r, s) for u in interval):
                c['unbounded'] += 1
                continue
            # Require strict separation at both histories, allowing for roundoff.
            lo, hi = p[0]-q[1], p[1]-q[0]
            lo2, hi2 = r[0]-s[1], r[1]-s[0]
            sep = max(min(lo, -hi2), min(lo2, -hi))
            if sep > 1e-9:
                c['crossings'] += 1
                c['cross_over_1cm'] += int(sep > .01)
                c['cross_any_block'] += int(y[i, a] or y[i, b] or y[j, a] or y[j, b])
                any_cross = True
                examples.append(dict(cross=[i, j, a, b], gap_m=[p, q, r, s], lower_sep_m=sep))
            c['label_reverse'] += int(y[i, a] != y[i, b] and y[i, a] == y[j, b] and
                                      y[i, b] == y[j, a])
        c['history_pairs_with_cross'] += int(any_cross)
    return c


def main(pack, private):
    check(sha256((pack / 'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'manifest')
    paths = sorted(pack.glob('Sample_*'))
    check(len(paths) == 13, 'roster')
    summaries, trace, all_time, all_grid, lengths = [], [], [], [], []
    counts = Counter()
    bands = defaultdict(Counter)
    cells = defaultdict(Counter)
    joints = defaultdict(Counter)
    for directory in paths:
        lineage = read(directory / 'metadata/lineage.json')['histories']
        check(len(lineage) == 3 and all(r['family'] == 'F3' and r['split'] == 'train'
                                       for r in lineage), 'scope')
        scoring = directory / 'scoring'
        g = read(scoring / 'geometry/model.json')
        req = {r['history_key']: r for r in read(directory / 'actions/request.json')['requests']}
        bank = np.load(directory / 'actions/candidates.npy', allow_pickle=False)
        truth, state, timing, collision = [rows(scoring / (k + '.json')) for k in
                                            ('physical_truth', 'evidence_state', 'timing', 'collision')]
        c, labs, points = Counter(), Counter(), Counter()
        labels, intervals, surfaces, examples, records = [], [], [], [], []
        for item in lineage:
            h = item['history_key']
            ids = [x['candidate_key'] for x in sorted(req[h]['candidates'], key=lambda r: r['dispatch_idx'])]
            check(len(set(ids)) == 34, 'bank')
            with np.load(scoring / 'part_poses' / (h + '.npz'), allow_pickle=False) as poses:
                q = poses['q_' + g['joint_unit']]
                xy = q[[0, 36, 47, 48]].tolist()
                trend = 'growing' if q[47] < q[48] else 'shrinking' if q[47] > q[48] else 'fixed'
                check(abs(q[48] / g['joint_limit'] - .5) < 1e-6, 'common position')
            lab = [truth[k]['labels']['lecs'] for k in ids]
            labs.update(lab)
            joints[g['kind']].update(lab)
            labels.append([v == 'BLOCK' for v in lab])
            intervals.append([truth[k]['gap_m'] for k in ids])
            with np.load(scoring / 'relations' / (h + '.npz'), allow_pickle=False) as z:
                surfaces.append(evidence(z, ids, lab, state, points))
            for j, key in enumerate(ids):
                r, s, t = truth[key], state[key], timing[key]
                y = lab[j]
                check(len(set(r['labels'].values())) == 1 and y in LABELS and r['duration_s'] == 1,
                      'status and time')
                length = math.hypot(*r['delta_world_xy_m'])
                check(abs(length - np.linalg.norm(bank[j])) < 1e-6, 'length')
                if j > 1:
                    lengths.append(length)
                    bands['ALT_<0.25' if length < .25 else 'ALT_0.25_to_<0.5' if length < .5
                          else 'ALT_0.5_to_<0.75' if length < .75 else 'ALT_0.75_up'][y] += 1
                else:
                    bands['STOP' if j == 1 else 'original'][y] += 1
                cells[trend][y] += 1
                cells[trend]['original_' + y] += int(j == 0)
                gap = r['gap_m']
                check(gap[1] is None or gap[0] <= gap[1], 'gap')
                pen = t['seconds_to_first_penetration_at_decision']
                if y == 'BLOCK':
                    check(pen and pen[0] <= pen[1] <= 1, 'penetration bounds')
                    all_time.append(pen[0])
                    if j == 0:
                        available = [a for a in t['a0_grid'] if a['reason'] == 'NO_FUTURE_OBSERVATION']
                        check(len(available) > 0, 'first opportunity')
                        all_grid.append(pen[0] - max(a['t_s'] for a in available))
                    c['early_500ms'] += int(pen[1] < .5)
                    c['near_end_750ms'] += int(pen[0] >= .75)
                if gap[1] is not None and max(abs(x) for x in gap) <= .01:
                    c['within_10mm_' + y] += 1
                records.append(dict(h=h[-6:], trend=trend, q=xy, j=j, length=length, label=y,
                                    gap=gap, t=pen, evidence=s['state'], n=s['event_count'],
                                    owner=collision[key]['first_touch_owner'],
                                    local=s['local_probe_counts']['LOCAL_REFUTATION']))
        y = np.array(labels)
        c.update(group_stats(y, intervals, bank, surfaces, examples))
        c['trio_flip'] = int(np.sum(y.any(0) & ~y.all(0)))
        c['aligned_points'] = len(surfaces[0]['xy'])
        counts.update(c)
        summaries.append(dict(group=directory.name[-2:], category=g['category'], joint=g['kind'],
                              labels=labs, structure=c, points=points))
        trace.append(dict(group=directory.name[-2:], observations=records, examples=examples))
    total = sum((r['points'] for r in summaries), Counter())
    check(len(all_time) == 345 and len(all_grid) == 13 and counts['binary_pairs'] == 90
          and counts['trio_flip'] == 45 and total['active_blocks'] == 79, 'coverage')
    dump(private, trace)
    print(json.dumps(dict(pin=PIN, groups=summaries, counts=counts, points=total,
                          by_length=bands, by_joint=joints, by_trend=cells, alt_m=profile(lengths),
                          penetration_lower_s=profile(all_time), last_prefix_slack_lower_s=profile(all_grid)),
                     sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
