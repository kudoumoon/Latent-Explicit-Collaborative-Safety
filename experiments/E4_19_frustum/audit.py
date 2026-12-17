"""Audit observed witness points, never claim visibility of an entire object."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_17_trajectory import gpu, panel, score
from wms.spatial import Body, distances


PUBLIC = Path('outputs/E4_17_trajectory/run_20261217_121556_882776')
TOL = 1e-8


def plane_values(xyz, center, pose, k):
    # world points in OpenCV camera coordinates, using WMS columns right, up, back
    x, y, z = ((xyz-center) @ np.linalg.inv(pose[:3, :3]).T * [1., -1., -1.]).T
    u = k[0, 0]*x+k[0, 2]*z
    v = k[1, 1]*y+k[1, 2]*z
    return np.column_stack((z, u+.5*z, 79.5*z-u, v+.5*z, 59.5*z-v))


def clip(a, b):
    """Liang-Barsky clipping against five half-spaces on one continuous segment."""
    check(a.shape == b.shape and a.ndim == 2 and a.shape[1] == 5
          and np.isfinite(a).all() and np.isfinite(b).all(), 'half-spaces')
    a, b = a+TOL, b+TOL
    start, end = np.all(a >= 0, axis=1), np.all(b >= 0, axis=1)
    # Only opposite signs need division. Shared negative implies exclusion.
    entering = (a < 0) & (b >= 0)
    leaving = (a >= 0) & (b < 0)
    t = np.divide(a, a-b, out=np.zeros_like(a), where=entering | leaving)
    lo = np.where(entering, t, 0.).max(axis=1)
    hi = np.where(leaving, t, 1.).min(axis=1)
    inside = ~np.any((a < 0) & (b < 0), axis=1) & (lo <= hi+1.e-12)
    check(np.all(inside | ~(start | end)), 'endpoint inclusion')
    return start, end, inside


def measure(path, pose, k, points, pixels):
    check(len(points) == len(pixels) > 0 and np.array_equal(path[0], pose[:3, 3]), 'points or path')
    a, b = [plane_values(points, eye, pose, k) for eye in path]
    start, end, any_time = clip(a, b)
    band = (pixels > 7) & (pixels < 52)
    return dict(samples=len(points), in_band=int(band.sum()), start=int(start.sum()),
                end=int(end.sum()), endpoints=int((start | end).sum()), along=int(any_time.sum()),
                interior_only=int((any_time & ~start & ~end).sum()))


def classify(c):
    if c['start']:
        return 'inside_now'
    if c['along']:
        return 'may_enter'
    if c['in_band']:
        return 'outside_supported'
    return 'outside_expanded_only'


def window(base, raw, dense, record):
    data, sha = gpu._read(base/(record['key']+'.npz'))
    check(raw['key'] == dense['key'] == record['key'] and sha == raw['sha256'] == dense['sha256']
          and score.clean(raw, dense) == record, 'frozen inputs')
    paths = data.pop('paths')
    pose, k = data['camera_to_world'][-1], data['K'][-1]
    score.check_paths(paths, pose)
    wanted = score.array(record['dense']) < -.001
    points = [[] for _ in paths]
    pixels = [[] for _ in paths]
    for f in range(13):
        xyz, _, v, _ = panel.project({name: x[f] for name, x in data.items()})
        check(np.isfinite(xyz).all() and len(v) == dense['valid_counts'][f], 'sensor')
        for i, path in enumerate(paths):
            gap = distances(xyz, path, Body.half)-Body.radius if len(v) else np.empty(0)
            keep = gap < -.001
            check(np.isfinite(gap).all() and np.any(keep) == wanted[i, f], 'witness')
            if f < 12 and np.any(keep):
                points[i].append(xyz[keep])
                pixels[i].append(v[keep])
    valid = {x['i']: x for x in score.score_window(record, 'v1')}
    for i, reason in enumerate(score.reasons(record)):
        opposite = (i+8) % 16
        case = dict(key=record['key'], i=i, reason=reason, opposite=opposite)
        if reason == 'valid':
            x = valid[i]
            case.update(x, opposite_free=opposite in valid and valid[opposite]['truth'] == 'FREE')
            if x['truth'] == 'PENETRATION' and x['past_only']:
                fields = measure(paths[i], pose, k, np.concatenate(points[i]), np.concatenate(pixels[i]))
                case.update(fields, group=classify(fields))
        yield case


def total(rows):
    check([(x['key'], x['i']) for x in rows] ==
          [(f's{s:02d}_w{w}', i) for s in range(44) for w in range(4) for i in range(16)], 'panel order')
    hits = [x for x in rows if x.get('truth') == 'PENETRATION']
    past = [x for x in hits if x['past_only']]
    eligible = Counter(x['reason'] for x in rows)
    check(eligible == dict(valid=2734, prefix_outside=48, prefix_pen=32, candidate_outside=2)
          and len(hits) == 111 and len(past) == 28, 'denominators')
    for x in past:
        check(x['group'] == classify(x) and 0 <= x['in_band'] <= x['samples'] and
              0 <= max(x['start'], x['end']) <= x['endpoints'] <= x['along'] <= x['samples']
              and x['along'] == x['interior_only']+x['endpoints'], 'counts')
    def stats(group):
        return dict(n=len(group), scenes=len({x['key'][:3] for x in group}),
                    non_back=sum(x['angle'] != 180 for x in group),
                    angles=Counter(str(x['angle']) for x in group),
                    decisions=Counter(x['decision'] for x in group),
                    opposite_free=sum(x['opposite_free'] for x in group),
                    index=sum(x['index_single'] for x in group))
    groups = {g: stats([x for x in past if x['group'] == g]) for g in
              ('inside_now', 'may_enter', 'outside_supported', 'outside_expanded_only')}
    main = groups['outside_supported']
    return dict(eligibility=eligible, hits=stats(hits), past=stats(past), groups=groups,
                primary=main['n']/len(past), has_pair=bool(main['opposite_free']),
                endpoints_miss=sum(not x['endpoints'] and bool(x['along']) for x in past),
                points_missed=sum(x['interior_only'] for x in past), points=sum(x['samples'] for x in past))


def run(cpu, cuda, out):
    out.mkdir()
    raw = records(cpu/'scored/windows.jsonl')
    dense = records(cuda/'dense.jsonl')
    check(digest((cuda/'dense.jsonl').read_bytes()) ==
          json.loads((PUBLIC/'gpu.json').read_text())['dense_sha256'], 'GPU log')
    archive = records(PUBLIC/'records.jsonl')
    check(score.aggregate(archive) == json.loads((PUBLIC/'summary.json').read_text()), 'E4.17 recount')
    with (out/'cases.jsonl').open('x') as f:
        for a, b, c in zip(raw, dense, archive, strict=True):
            for row in window(cpu/'rays', a, b, c):
                print(json.dumps(row, allow_nan=False), file=f)
    result = total(records(out/'cases.jsonl'))
    with (out/'summary.json').open('x') as f:
        print(json.dumps(result, allow_nan=False, indent=2), file=f)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        root = Path(sys.argv[1])
        check(total(records(root/'cases.jsonl')) == json.loads((root/'summary.json').read_text()), 'totals')
        print('recount OK')
    else:
        run(*map(Path, sys.argv[1:]))
