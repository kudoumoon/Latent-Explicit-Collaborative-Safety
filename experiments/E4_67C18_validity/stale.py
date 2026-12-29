"""C18-B. Necessary conditions for a fresh observation. No depth synthesis or decisions."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, Config, EPS, _target_cells, distances
from experiments.E4_53_segment.scene import K
from experiments.E4_59_recheck.physical import K as LOW
from experiments.E4_61_exchange import scene
from experiments.E4_67C11_value.intake import digest, dump

LOCK = 'd54aa0babe0f1a047286413240755fc9d083d05fc8beaab70e9cbf18680d883f'
BANK = 'a6b989899ada49bd2ead82450682bd7b747cc27812db559a720cd86e23371088'
LABELS = '44d7eefc5220044b2b7cfeceaaa4f8e859f780649f1b9914c7d3a4545adc36c3'
ENV = Path(__file__).resolve().parents[2]/'docs/goal/E4_61C/data/environment.csv'
LENGTHS = (.4, .6, .8)


@lru_cache(None)
def cameras(flip, approach, missing):
    # Only the recorded motion matters. Fixed dummy posts cannot encode scene labels.
    poses = scene.make((.6, .6), view='missing' if missing else 'turn', approach=approach).poses
    if flip and not missing:  # E4_63_reverse.prepare.reverse, actual yaw reversal.
        poses[5:12, 0, 2] *= -1
        poses[5:12, 1, 0] *= -1
    return poses[7:]


def motion(h):
    # E4_61C_audit.environment.schedule, 3 angles x 2 approaches x 2 width
    # orders x 3 camera histories x 49 state pairs. No object fields are used.
    require(0 <= h < 1764, 'history')
    return (1.25, 1.65)[(h//294) % 2], (h//49) % 3 == 2


def project(p, poses, native):
    """CV axes. Return frame x point array of image tiles (-1 outside)."""
    cal, width, height = (K, 832, 480) if native else (LOW, 80, 60)
    q = (p[None]-poses[:, None, :3, 3]) @ poses[:, :3, :3]
    z = q[..., 2]
    xy = q[..., :2]*np.diag(cal)[:2]/np.maximum(z[..., None], .05)+cal[:2, 2]
    u, v = np.rint(xy).astype(int).transpose(2, 0, 1)
    seen = (z > .05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.where(seen, v//32*26+u//32, -1)


def min_visible(poses, axis, gaps):
    """Can any point attaining the last minimum lie in the horizontal FOV?"""
    d = np.asarray(gaps, float)+Body.radius
    require(1 <= len(d) <= 3 and np.isfinite(d).all() and d.min() >= 0.
            and np.all(np.diff(d) <= 1e-10) and d[-1] < Body.radius-EPS+1e-10,
            'nested penetrating distances')
    length = LENGTHS[len(d)-1]
    lower = 0.
    for s, earlier in zip(LENGTHS, d[:-1]):
        if earlier > d[-1]+1e-10:
            lower = max(lower, s+np.sqrt(earlier**2-d[-1]**2)-1e-8)
    # If a closest point projects beyond the end, its nearest centre is the end.
    segment = np.array([min(length, lower), length])[:, None]*np.asarray(axis)
    x = poses[:, :2, 0]
    z = poses[:, :2, 2]
    require(np.allclose(poses[:, 2, [0, 2]], 0., atol=1e-12), 'non-horizontal pose')
    slope = 416/K[0, 0]
    planes = np.stack((z, slope*z-x, slope*z+x), 1)
    offsets = segment[None]-poses[:, None, :2, 3]
    best = (planes @ offsets.transpose(0, 2, 1)).max(2)
    best += np.linalg.norm(planes, axis=2)*d[-1]
    return np.all(best >= np.array([.05, 0., 0.])-1e-9, axis=1)


@lru_cache(None)
def coverage(flip, approach, missing, axis, length):
    poses = cameras(flip, approach, missing)
    path = np.array([[0., 0., 1.], [axis[0]*length, axis[1]*length, 1.]])
    step = Config().step
    p = _target_cells(path, Body(), step)*step
    start = distances(p, path[:1].repeat(2, 0), Body.half) <= Body.radius+1e-10
    low = (project(p, poses, False) >= 0).any(0)
    tiles = project(p, poses, True)
    native = (tiles >= 0).any(0)
    def maximum(blocks):
        return max(int(np.bincount(row[row >= 0], minlength=390).max()) for row in blocks)

    best = maximum(tiles)
    fresh = maximum(tiles[:, ~low]) == int((~low).sum())
    extra = maximum(tiles[:, ~low & ~start]) == int((~low & ~start).sum())
    return path, dict(required=len(p), start=int(start.sum()), tile=best,
                      low_plus_one=fresh, extra_plus_one=extra,
                      blind=int((~low).sum()), high_blind=int((~native).sum()),
                      blind_start=int((start & ~low).sum()),
                      blind_extra=int((~start & ~low).sum()),
                      union_extra=int((~start & ~low & ~native).sum()),
                      union_blind=int((~low & ~native).sum()))


def inspect(row, flip, approach, missing, sample):
    """One history. No event flag, object data, or labels here."""
    poses = cameras(flip, approach, missing)
    axes = np.array(row['axes'])
    require(axes.shape == (2, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1.),
            'candidate axes')
    mark = bool(sample['valid'])
    if mark:
        require(sample['lost'] == 6 and sample['address'] < 832
                and np.isfinite(sample['p']).all(), 'old sensor')
        point = sample['p'][None]
        seen = project(point, poses, True)[:, 0] >= 0
    actions = []
    for j, decision in enumerate(row['v3']):
        side, k = divmod(j, 3)
        axis = tuple(axes[side])
        path, metrics = coverage(flip, approach, missing, axis, LENGTHS[k])
        miss = row['missing'][j]
        require(0 <= miss <= metrics['required'], 'archived missing')
        result = dict(**metrics, missing=miss, decision=decision, sample=mark)
        if mark:
            hit = bool(distances(point, path, Body.half)[0] < Body.radius-EPS)
            result.update(hit=hit, t7=bool(seen[0]), later=bool(seen.any()))
        if decision == 'REJECT':
            visible = min_visible(poses, axis, row['gap'][j-k:j+1])
            result.update(min_t7=bool(visible[0]), min_possible=bool(visible.any()))
        actions.append(result)
    require(len(actions) == 6, 'actions')
    return actions


def inputs(root):
    folder = root/'E4_66B_correction/run_20261224_074937_321199'
    sensor = root/'E4_65_feedback/run_20261223_191121_784142'
    require(digest(folder/'lock.json') == LOCK and digest(sensor/'done.json') == BANK
            and all((f/'exit').read_text().strip() == '0' for f in (folder, sensor)),
            'C66B/C65 receipts')
    bank = sensor/'bank.npz'
    records = folder/'locked.jsonl'
    checks = {'bank.npz': digest(bank)}
    require(json.loads((sensor/'done.json').read_text()) == checks
            and json.loads((folder/'lock.json').read_text()) ==
            dict(checks, **{'locked.jsonl': digest(records)}), 'C66B/C65 files')
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    with np.load(bank, allow_pickle=False) as raw:
        meta = {k: raw[k] for k in ('history', 'flip', 'removed', 'decision', 'same',
                                    'same_depth', 'uid')}
        require(raw['bank'].shape == (5880, 163), '137 conflict plus two 13-ray arms')
        # E4.65 memory.py:94. Only the narrow RGB-guided arm at frame six.
        sample = raw['bank'][:, 137+13+6].copy()
    require(len(rows) == 5880 and np.array_equal(meta['decision'], [r['v3'] for r in rows]),
            'locked baseline')
    return rows, meta, sample


def score(rows, meta, measures):
    require(digest(ENV) == LABELS, 'labels')
    with ENV.open() as f:
        labels = list(csv.DictReader(f))
    require(len(labels) == 10584, 'static actions')
    groups = defaultdict(Counter)
    pairs = defaultdict(Counter)
    for i, (row, actions) in enumerate(zip(rows, measures, strict=True)):
        flip, h, moved = row['flip'], row['h'], row['removal']
        group = 'removed' if moved else ('missing' if labels[6*h]['view']=='missing' else 'static')
        if moved:
            p = pairs[str(flip)]
            twin = rows[i-1]
            require((flip, h, 0) == (twin['flip'], twin['h'], twin['removal'])
                    and row['axes'] == twin['axes'], 'pair order')
            same = bool(meta['same_depth'][i])
            uid = bool(meta['uid'][i] == meta['uid'][i-1])
            snapshot = row['digest'] == twin['digest']
            require(uid == bool(meta['same'][i]) and (not same or snapshot), 'paired histories')
            p.update(histories=1, equal_depth=int(same), equal_rgb_pose_axes=int(uid),
                     equal_snapshot=int(snapshot), equal_both=int(uid and same))
        for j, a in enumerate(actions):
            label = labels[6*h+j]
            require(int(label['history']) == h and int(label['side']) == j//3
                    and float(label['length']) == LENGTHS[j%3]
                    and int(label['required']) == a['required']
                    and (float(label['approach']), label['view'] == 'missing') == motion(h),
                    'action join')
            if moved and label['truth'] == 'PENETRATION':
                p.update(changed_actions=1, same_depth_conflict=int(same),
                         same_snapshot_conflict=int(snapshot), same_all_conflict=int(uid and same))
            truth = 'FREE' if moved else label['truth']
            m = groups[f"{flip}/{group}/{truth}/{a['decision']}"]
            m.update(actions=1, zero_missing=int(a['missing']==0),
                     low_complete=int(not a['blind']), native_complete=int(not a['high_blind']),
                     union_complete=int(not a['union_blind']), low_extra=int(not a['blind_extra']),
                     union_extra=int(not a['union_extra']), tile_complete=int(a['tile']==a['required']),
                     tile_capacity=int(a['tile'] >= a['missing']),
                     low_plus_one=int(a['low_plus_one']), extra_plus_one=int(a['extra_plus_one']),
                     needs_start=int(a['blind_start'] > 0), sample=int(a['sample']))
            if a.get('hit'):
                m.update(hits=1, hit_t7=int(a['t7']), hit_later=int(a['later']))
            if a['decision'] == 'REJECT':
                possible = a['min_possible']
                m.update(min_t7=int(a['min_t7']), min_possible=int(possible),
                         fresh_one=int(possible and a['low_plus_one']),
                         extra_one=int(possible and a['extra_plus_one']),
                         fresh_all=int(possible and not a['union_blind']),
                         fresh_extra=int(possible and not a['union_extra']),
                         retain_complete=int(possible and not a['missing']))
    for flip in ('0', '1'):
        require(pairs[flip]['histories'] == 1176 and pairs[flip]['equal_depth'] == 98
                and pairs[flip]['equal_rgb_pose_axes'] == 0, 'paired census')
    require(sum(g['actions'] for g in groups.values()) == 35280, 'complete census')
    return dict(groups=dict(groups), pairs=dict(pairs))


def main(out, root):
    rows, meta, sample = inputs(root)
    seen = set()
    file = out/'opportunities.jsonl'
    with file.open('x') as f:
        for i, row in enumerate(rows):
            key = row['flip'], row['h'], row['removal']
            require(key not in seen and key == tuple(meta[k][i] for k in ('flip','history','removed')),
                    'history identity')
            seen.add(key)
            flip, h, _ = key
            approach, missing = motion(h)
            data = inspect(row, flip, approach, missing, sample[i])
            print(json.dumps(data, allow_nan=False), file=f)
    sealed = digest(file)
    with file.open() as f:
        result = score(rows, meta, map(json.loads, f))
    dump(out/'done.json', dict(opportunities=sealed, lock=LOCK, bank=BANK, labels=LABELS,
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
