"""Recount evidence and empirical observation bounds without loading private images."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, check_hash, digest, records
from experiments.E4_05_witness.probe import state
from . import scene
from .readout import estimate

METHODS = ('continuous', 'calibrated')
PEN = 'PENETRATION'


def occupied(solids, point):
    """Independent scalar check. Two JSON lists compare lexicographically."""
    check(len(point) == 3 and all(len(b) == 6 for b in solids), 'coordinates')
    return int(any(all(box[i] <= point[i] <= box[i+3] for i in range(3)) for box in solids))


def ceiling(rows, histories, ticks):
    counts = defaultdict(Counter)
    for r in rows:
        h = histories[r['seed'], r['world']]['hashes']
        counts[r['seed'], r['cid'], tuple(h[t] for t in ticks)][r['truth']] += 1
    return dict(correct=sum(max(c.values()) for c in counts.values()), groups=len(counts),
                ambiguous=sum(len(c) > 1 for c in counts.values()))


def verify_frames(histories):
    for seed in scene.SEEDS:
        groups = {}
        for w in scene.WORLDS:
            hist = histories[seed, w]
            frames = hist['hashes']
            check(hist['meta'] == scene.generate(seed, w), 'geometry')
            check(len(frames) == 13 and hist['prefix'] == digest(''.join(frames).encode()), 'prefix')
            for tick, hashed in enumerate(frames):
                check_hash(hashed)
                key = ('11' if w == 'contact' else w[:2]) if tick < 6 else (
                    'all' if tick < 10 else w if w == 'contact' else w[2:])
                check(groups.setdefault((key, tick), hashed) == hashed, 'unintended visual information')


def score(histories, rows):
    lookup = {(h['meta']['seed'], h['meta']['world']): h for h in histories}
    expected = set(product(scene.SEEDS, scene.WORLDS))
    check(set(lookup) == expected and len(histories) == len(expected), 'history keys')
    verify_frames(lookup)
    paths = scene.paths()
    keys = set(product(scene.SEEDS, scene.WORLDS, paths))
    check({(r['seed'], r['world'], r['cid']) for r in rows} == keys and len(rows) == len(keys), 'rows')
    for r in rows:
        w, cid = r['world'], r['cid']
        h = lookup[r['seed'], w]
        check(r['path'] == paths[cid].tolist() and h['prefix'] == r['prefix'], 'path or prefix')
        i = int(cid == 'minus')
        near = h['meta']['solids'][-1][i][0]
        check(abs(r['true_gap'] - (near-.20)) < 1e-10 and state(r['true_gap']) == r['truth'],
              'analytic gap')
        ev = r['evidence']
        check(r['center'] == [.15, paths[cid][1, 1], 1.05] and
              occupied(h['meta']['solids'][-1], r['center']) == ev['now'], 'current occupancy')
        src = r['source']
        if src is not None:
            check(occupied(h['meta']['solids'][src['tick']], r['center']) == ev['before']
                  and ev['margin'] >= .01, 'source')
        for j, a in enumerate(r['measurements']):
            if a is not None:
                x, y, z = a['xyz']
                u, v = a['pixel']
                f = 30./np.tan(np.deg2rad(39.))
                depth = x+(1.05 if j == 0 else 0.)
                check(0 <= u < 80 and 0 <= v < 60 and a['count'] > 0 and
                      abs((39.5-u)*depth/f-y) < 1e-10 and abs(1+(29.5-v)*depth/f-z) < 1e-10,
                      'reprojection')
                ref = 2.10-x if not j else abs(y)*f/(abs(u-39.5)-.5)
                check(abs(a['value']-ref) < 1e-10, 'measurement')
        for method in METHODS:
            check(r[method] == estimate(r['measurements'], method == 'calibrated'), 'estimate')
    panel = [r for r in rows if r['world'] != 'contact']
    bounds = {f'f{t}': ceiling(panel, lookup, (t,)) for t in range(13)}
    bounds.update({f'pair{t}': ceiling(panel, lookup, (t, t+1)) for t in range(12)})
    check(all(b['correct'] <= 288 for b in bounds.values()), 'short-window leakage')
    bounds.update(ends=ceiling(panel, lookup, (0, 12)), full=ceiling(panel, lookup, range(13)))
    table = {}
    for label in (PEN, 'FREE', 'CONTACT'):
        sel = [r for r in rows if r['truth'] == label]
        table[label] = dict(n=len(sel), v3=Counter(r['v3']['decision'] for r in sel),
                            source=Counter(r['evidence']['status'] for r in sel),
                            **{m: Counter(r[m]['prediction'] for r in sel) for m in METHODS})
    check([t['n'] for t in table.values()] == [96, 288, 24], 'label design')
    hits = {m: sum(r[m]['prediction'] == r['truth'] for r in panel) for m in METHODS}
    check(all(h <= bounds['ends']['correct'] <= bounds['full']['correct'] for h in hits.values()),
          'impossible score')
    return dict(n=len(rows), table=table, bounds=bounds, correct=hits,
                saturated=hits['calibrated'] == bounds['full']['correct'],
                mean_history_ns={k: float(np.mean([h['costs'][k] for h in histories]))
                                 for k in ('write_ns', 'index_ns')},
                mean_action_ns={k: float(np.mean([r[k] for r in rows]))
                                for k in ('v3_ns', 'estimates_ns')},
                v3_peak=max(h['costs']['peak'] for h in histories))


def recount(root):
    hist = records(root/'histories.jsonl')
    manifest = {name: h for h, name in
                (line.split() for line in (root/'private.sha256').read_text().splitlines())}
    check(len(hist) == len(manifest) == len({h['archive'] for h in hist}), 'archives')
    check(all(manifest[h['archive']] == h['sha256'] for h in hist), 'manifest')
    report = score(hist, records(root/'actions.jsonl'))
    check(report == json.loads((root/'summary.json').read_text()), 'report')
    print('public recount OK', report['correct'])


if __name__ == '__main__':
    recount(Path(sys.argv[1]))
