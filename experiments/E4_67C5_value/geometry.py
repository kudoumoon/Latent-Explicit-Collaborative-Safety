"""Compute read-only V3 and the pre-query features, then label the two possible reviews."""
from pathlib import Path
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.panel import sha, check, targets
from experiments.E4_67C4_safety.physical import replay, queries
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C4_safety.change import patch

INPUT = '4ca09d91c1ac1c70586fa48748e5d1058984f362d4b9b62b10a26cd8722e0ffe'
PANEL = 'a4a3e17f3e081d347680b0eb88b32913fb5c86babb2dc2eb5a1523f3505e6740'


def explicit(query, old, low, averages):
    passed = np.array([q['decision'] == 'PASS' for q in query])
    gaps = [q['gap'] for q in query]
    miss = [q['missing']/q['required'] for q in query]
    conflict = int((passed & (np.array(old['count']) > 0)).sum())
    return [*gaps, *miss, *passed.astype(int).tolist(), *old['gap'], *old['count'],
            conflict, float(low), *averages]


def features(data, poses, rgb):
    loc, dep, axes = data['loc'], data['dep'], data['axes']
    snap, _ = replay(dep, poses @ np.diag([1., -1., -1., 1.]))
    q = queries(snap, axes)
    low = patch(dep[[4, 8]], loc)
    colors = patch(rgb[[4, 8]], loc)
    averages = [patch(np.stack((dep[i], np.zeros_like(dep[i]))), loc) for i in (4, 8)]
    arms, simple = [], []
    for s in (0, 1):
        old = read_tile(data['old'], loc[s], poses[4], axes[s])
        e = explicit(q[s], old, low[s], [float(v[s]) for v in averages])
        simple.append(dict(sparse=-old['count'][-1], conflict=e[15], wide=e[2],
                           low=float(low[s]), rgb=float(colors[s])))
        arms.append(e)
    return dict(E=arms, RGB=colors[:, None].tolist(), query=q, simple=simple, loc=loc.tolist())


def main(out, pack):
    check(sha(pack/'index.json') == INPUT and sha(pack/'panel.json') == PANEL, 'panel')
    entries = json.loads((pack/'index.json').read_bytes())
    records = json.loads((pack/'panel.json').read_bytes())
    rows, labels = [], []
    for i, (item, r) in enumerate(zip(entries, records, strict=True)):
        start = time.monotonic()
        cam, obs = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz'
        check(i == r['i'] and sha(cam) == item['file'] and sha(obs) == r['obs'], 'features')
        with np.load(cam) as f, np.load(obs) as data:
            poses = f['camera_cv']
            check(np.array_equal(poses[4], poses[8]), 'registration')
            row = features(data, poses, f['rgb'])
        row['seconds'] = time.monotonic()-start
        rows.append(row)
    (out/'features.json').write_text(json.dumps(rows, allow_nan=False))
    for i, r in enumerate(records):
        cam, obs = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz'
        audit = pack/f'new{i:03d}.npz'
        check(sha(audit) == r['audit'], 'audit')
        with np.load(cam) as f, np.load(obs) as data, np.load(audit) as z:
            pose = f['camera_cv'][8]
            tiles = [read_tile(z['fresh'], rows[i]['loc'][s], pose, data['axes'][s])
                     for s in range(2)]
        labels.append(dict(tiles=tiles, truth=r['y'], group=r['group'], event=r['event']))
    check(len(labels) == len(rows) == 168, 'panel size')
    (out/'labels.json').write_text(json.dumps(labels, allow_nan=False))
    (out/'index.json').write_text(json.dumps({k: sha(out/(k+'.json')) for k in ('features', 'labels')}))
    print('cached', len(rows), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
