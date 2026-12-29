"""Offline witness audit. Execute with frozen E2.15 libraries on PYTHONPATH."""
from collections import Counter
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pybullet as pb

from experiments.E2_08_memory.scenes import _ROOM, _SENSOR, _add_box
from experiments.E2_15_directed.run import render, fingerprint
from wms.camera import backproject, capture
from wms.spatial import Body, EPS, distances


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def state(gap):
    check(np.isfinite(gap), 'gap')
    return 'PENETRATION' if gap < -EPS else 'CONTACT' if gap <= EPS else 'FREE'


def high_resolution(meta):
    """Independent high-resolution render. Replicate the legacy camera convention."""
    sensor = dict(_SENSOR, width=320, height=240)
    client = pb.connect(pb.DIRECT)
    check(client >= 0, 'renderer')
    try:
        for box in (*_ROOM, *meta['solids']):
            _add_box(pb, client, box)
        for (x, y, yaw), pitch in zip(meta['poses'], meta['pitch']):
            eye = [x, y, 1.]
            a = np.deg2rad(yaw)
            target = [x+np.cos(a), y+np.sin(a), 1.+np.tan(np.deg2rad(pitch))]
            raw = capture(client, eye, target, **sensor)
            frame = {k: raw[k] for k in ('rgb', 'valid', 'depth', 'K', 'camera_to_world')}
            frame['K'][:2, 2] = (160., 119.)
            frame['camera_to_world'][:3, 3] = eye
            yield frame
    finally:
        pb.disconnect(physicsClientId=client)


def nearest(points, pixels, path):
    if not len(points):
        return dict(state='UNKNOWN', gap=None, pixel=None)
    body = Body()
    ds = distances(points, path, body.half)
    check(np.isfinite(ds).all(), 'invalid sweep')
    k = int(ds.argmin())
    gap = float(ds[k]-body.radius)
    return dict(state=state(gap), gap=gap, pixel=pixels[k].tolist())


def collect(frames, paths):
    """Receive measured pixels and one polyline at a time. No access to labels."""
    hashes = []
    by_path = [[] for _ in paths]
    timings = []
    for tick, frame in enumerate(frames):
        hashes.append(fingerprint(frame))
        start = perf_counter_ns()
        cloud = backproject(frame, stride=1)
        points = cloud['points']
        check(np.isfinite(points).all(), 'point set')
        points.setflags(write=False)
        project_ns = perf_counter_ns() - start
        for path, trail in zip(paths, by_path):
            start = perf_counter_ns()
            row = nearest(points, cloud['pixels'], path)
            row.update(tick=tick, sweep_ns=perf_counter_ns() - start)
            trail.append(row)
        check(hashes[-1] == fingerprint(frame), 'changed observation')
        timings.append(dict(valid=len(points), project_ns=project_ns))
    check(len(hashes) == 14, 'prefix')
    return by_path, hashes, timings


def select(trail, indices):
    obs = [trail[i] for i in indices if trail[i]['gap'] is not None]
    if not obs:
        return dict(gap=None, state='UNKNOWN', tick=None, pixel=None)
    best = min(obs, key=lambda item: item['gap'])
    return {k: best[k] for k in ('gap', 'state', 'tick', 'pixel')}


def audit_inputs(source):
    with (source/'results.csv').open() as f:
        old = [r for r in csv.DictReader(f) if r['arm'] == 'pose']
    rows = {(int(r['seed']), r['panel'], r['world'], r['cid']): r for r in old}
    meta = json.loads((source/'inputs.json').read_text())
    panel = {(m['seed'], m['panel'], m['world']) for m in meta}
    check(len(meta) == 48 and panel == {(s, p, w) for s in range(215101, 215113)
                                       for p in ['rail', 'tall'] for w in ['wall', 'open']}, 'panel')
    keys = [(*key, name) for key in panel for name in
            ('side', 'back', 'short', 'edge', 'long', 'touch', 'bend_edge', 'bend_touch')]
    check(len(old) == 384 and set(rows) == set(keys), 'cases')
    return meta, rows


def run(source, out):
    for fn in (render, fingerprint, backproject, distances, _add_box):
        check(Path(fn.__code__.co_filename).resolve().is_relative_to((out/'frozen_tree').resolve()),
              ('not loaded from pinned code', fn.__name__))
    inputs, results = audit_inputs(source)
    # Validate the full archived panel before any new comparisons.
    for m in inputs:
        fresh = deepcopy(m)
        frames = render(fresh)
        check(fresh['frames'] == m['frames'] and fresh['pitch'] == m['pitch'], 'original mismatch')
    print('Verified 672 original frame hashes.', flush=True)
    with (out/'history.jsonl').open('x') as hs, (out/'actions.jsonl').open('x') as obs:
        for m in inputs:
            key = m['seed'], m['panel'], m['world']
            names = list(m['paths'])
            check(len(names) == len(set(names)) == 8 and set(names) == set(m['truth']), 'paths')
            paths = [np.asarray(m['paths'][name], dtype=float) for name in names]
            for path in paths:
                check(path.ndim == 2 and path.shape[1] == 3 and np.isfinite(path).all() and
                      np.all(path[:, 2] == 1.) and np.array_equal(path[0], [0., 0., 1.]), 'path')
                path.setflags(write=False)
            frames = render(deepcopy(m))
            lo, original, timings = collect(frames, paths)
            check(original == m['frames'], 'second original mismatch')
            hi, high, high_timings = collect(high_resolution(m), paths)
            common = dict(seed=key[0], panel=key[1], world=key[2])
            print(json.dumps(dict(**common, original=original, high=high, timings=timings,
                                  high_timings=high_timings), allow_nan=False), file=hs, flush=True)
            for idx, name in enumerate(names):
                old = results[(*key, name)]
                source_tick = int(old['source_tick'])
                check(0 <= source_tick < 14, 'invalid source tick')
                check(float(old['true_gap']) == m['truth'][name] and
                      state(m['truth'][name]) == old['truth'], 'label conflict')
                check(np.array_equal(paths[idx][-1], m['paths'][old['endpoint']][-1]), 'endpoint')
                check(state(float(old['ref_gap'])) == old['reference'] and
                      state(float(old['gap'])) == old['physical'], 'old state')
                pixel = int(old['source_pixel'])
                row, col = divmod(pixel, 80)
                frame = frames[source_tick]
                check(0 <= row < 60 and frame['valid'][row, col], 'source pixel')
                k = frame['K']
                z = frame['depth'][row, col]
                local = np.array([(col-k[0, 2])*z/k[0, 0], (k[1, 2]-row)*z/k[1, 1], -z, 1.])
                xyz = (frame['camera_to_world'] @ local)[:3]
                replay_gap = float(distances(xyz[None], paths[idx], Body().half)[0]-Body().radius)
                check(abs(replay_gap-float(old['gap'])) < 1e-9, 'source gap')
                low = lo[idx]
                arms = {k: select(low, ticks) for k, ticks in
                        [('last', [13]), ('source', [source_tick]), ('three', [0, 6, 13]),
                         ('all', range(14))]}
                arms['high'] = select(hi[idx], range(14))
                arms['reference'] = dict(gap=float(old['ref_gap']), state=old['reference'])
                arms['v3'] = dict(gap=float(old['gap']), state=old['physical'])
                check(arms['all']['gap'] <= min(arms['reference']['gap'], replay_gap)+1e-9,
                      'raw pixels missing stored witness')
                entry = dict(**common, replay_gap=replay_gap, source_pixel=pixel, cid=name, endpoint=old['endpoint'], truth=old['truth'],
                             true_gap=m['truth'][name], old=old['decision'], ref=old['ref_decision'],
                             source_tick=source_tick, arms=arms, low_trail=low, high_trail=hi[idx])
                print(json.dumps(entry, allow_nan=False), file=obs, flush=True)
            print(*key, flush=True)
    rows = [json.loads(line) for line in (out/'actions.jsonl').read_text().splitlines()]
    summary = summarize(rows)
    summary['sources'] = {name: sha256((source/name).read_bytes()).hexdigest()
                          for name in ('inputs.json', 'results.csv')}
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


def summarize(rows):
    counts = Counter(r['truth'] for r in rows)
    check(counts == dict(PENETRATION=72, CONTACT=48, FREE=264), 'physical totals')
    misses = [r for r in rows if r['truth'] == 'PENETRATION' and r['old'] == 'PASS']
    check(len(misses) == 8, 'old misses')
    report = {}
    for name in ('last', 'source', 'three', 'all', 'high', 'reference', 'v3'):
        def flagged(r):
            return r['arms'][name]['state'] == 'PENETRATION'
        caught = [r for r in misses if flagged(r)]
        safe = [r for r in rows if r['truth'] != 'PENETRATION' and r['old'] == 'PASS' and flagged(r)]
        def rescued_groups(keys):
            groups = {}
            for r in misses:
                groups.setdefault(tuple(r[k] for k in keys), []).append(flagged(r))
            return sum(all(v) for v in groups.values())
        report[name] = dict(confusion={label: Counter(r['arms'][name]['state'] for r in rows
                                                       if r['truth'] == label) for label in counts},
                            rescued=len(caught), rescued_layouts=rescued_groups(['seed']),
                            rescued_endpoints=rescued_groups(['seed','panel','world','endpoint']),
                            new_safe_flags=Counter(r['truth'] for r in safe))
    attribution = Counter()
    for r in misses:
        code = tuple(int(r['arms'][k]['state'] == 'PENETRATION') for k in ('all', 'reference', 'v3'))
        attribution[''.join(map(str, code))] += 1
    return dict(n=len(rows), truth=counts, missed=len(misses), arms=report,
                old_miss_bits_all_reference_v3=attribution)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
