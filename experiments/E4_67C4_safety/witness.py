"""Exploratory E follow-up. Add direct fresh physical witnesses, keep full-history coverage."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.fixtures import Body, EPS, F, LENGTHS, distances, path
from experiments.E4_67C4_safety.change import PANEL, SCENES, check, sha
from experiments.E4_67C4_safety.decision import choose


def read_tile(image, loc, pose, axis):
    y, x = divmod(int(loc), 26)
    j, i = np.indices((32, 32))
    i += 32*x
    j += 32*y
    rays = np.stack(((i-415.5)/F, (j-239.5)/F, np.ones_like(i)), -1)
    points = (rays*image[j, i, None]).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    gaps = np.array([distances(points, path(axis, l), Body.half)-Body.radius for l in LENGTHS])
    return dict(count=(gaps < -EPS).sum(1).tolist(), gap=gaps.min(1).tolist(),
                pixel=gaps.argmin(1).tolist())


def select(scores, full, old):
    allowed = {k: scores[k] for k in ('H', 'HH', 'joint', 'risk', 'full', 'rgb', 'low')}
    allowed['wide_gap'] = [v[-1]['gap'] for v in full]
    allowed['sparse'] = [-v['count'][-1] for v in old]
    allowed['conflict'] = [sum(q['decision'] == 'PASS' and n > 0
                               for q, n in zip(v, r['count'], strict=True))
                           for v, r in zip(full, old, strict=True)]
    return choose(allowed, full), allowed


def decide(full, tiles, pick):
    return [['REJECT' if s in pick and tiles[s]['count'][j] > 0 else q['decision']
             for j, q in enumerate(seq)] for s, seq in enumerate(full)]


def main(out, pack, phys, d):
    check(sha(pack/'index.json') == SCENES and sha(pack/'truth.json') == PANEL, 'panel')
    check(sha(phys/'index.json') == '1813c3e071af9af55998d77414a11f57ab75950ccd3a70bcdcde5fc98b332e88',
          'physical')
    check(sha(d/'rows.json') == '314da53465123a2854ec2895c67f0a89ba39cfaddd05b2172fec079256a8c3a9',
          'scores')
    states = json.loads((pack/'truth.json').read_bytes())
    entries = json.loads((pack/'index.json').read_bytes())
    queries = json.loads((phys/'index.json').read_bytes())['queries']
    scores = json.loads((d/'rows.json').read_bytes())
    results, cases = defaultdict(lambda: defaultdict(Counter)), []
    for r, row in zip(states, scores, strict=True):
        i = row['i']
        q = queries[i]
        check(i == r['i'] and row['seen'] == q['seen'] == r['seen'], 'join')
        full = q['full']
        if not row['seen']:
            picks, old, fresh, priorities = {'V3': ()}, [], [], {}
        else:
            obs, cam = pack/f'{i:03d}.npz', pack/'numeric'/f'{i:03d}.npz'
            check(sha(obs) == r['obs'] and sha(cam) == entries[i]['file'], 'obs')
            with np.load(cam) as f:
                p = f['camera_cv']
            check(np.array_equal(p[4], p[8]), 'alignment')
            with np.load(obs) as f:
                axes, loc, high = f['axes'], f['loc'], f['high']
            old = [read_tile(high[0], loc[s], p[4], axes[s]) for s in range(2)]
            picks, priorities = select(row['scores'], full, old)
            # Cache each possible measurement only after all choices are fixed.
            fresh = [read_tile(high[1], loc[s], p[8], axes[s]) for s in range(2)]
        tags = ['visible', r['state'].rstrip('01')] if row['seen'] else ['blind']
        counter = {}
        for name, selected in picks.items():
            decision = decide(full, fresh, selected)
            c = Counter(tiles=len(selected))
            for s in range(2):
                for j, y in enumerate(r['truth'][s]):
                    before = full[s][j]['decision']
                    after = decision[s][j]
                    c[y+'_'+after] += 1
                    if before != after:
                        c[y+'_'+before+'_to_'+after] += 1
            for label in tags:
                results[label][name].update(c)
            counter[name] = c
        cases.append(dict(group=r['group'], state=r['state'], seen=row['seen'], old=old,
                          fresh=fresh, priorities=priorities, picks=picks, counts=counter))
    for label, policies in results.items():
        if label != 'blind':
            policies['uniform'] = {k: v/2 for k, v in (policies['first']+policies['second']).items()}
    check(len(cases) == 180 and results['visible']['V3']['PENETRATION_PASS'] == 32, 'accounting')
    groups = {k: [sum(v['counts'][k]['PENETRATION_PASS_to_REJECT'] for v in cases
                      if v['seen'] and v['group'] == g) for g in range(18)]
              for k in cases[0]['counts']}
    (out/'private.json').write_text(json.dumps(cases, allow_nan=False))
    (out/'summary.json').write_text(json.dumps(dict(metrics=results, corrections=groups), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
