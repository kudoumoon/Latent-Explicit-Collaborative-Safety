"""One-frame retrieval opportunity. Select frames before computing any labels."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

from experiments.E2_13_delayed.run import fingerprint
from experiments.E2_15_cover.run import observations
from experiments.E4_02_history.analyze import check, digest
from experiments.E4_05_witness.probe import nearest, state
from wms.camera import backproject
from wms.directed import DirectedMemory
from wms.spatial import Body, distances

from .index import choose, column_index, MISSING
from . import scene

PEN = 'PENETRATION'
ARMS = ('last', 'source', 'projection', 'one', 'four')


def coverage(cameras, path):
    """Only poses and calibration are available. Uniform samples per segment."""
    q = np.concatenate([np.linspace(a, b, 20, endpoint=False)
                        for a, b in zip(path, path[1:])] + [path[-1:]])
    values = []
    for pose, k in cameras:
        local = np.linalg.solve(pose, np.column_stack((q, np.ones(len(q)))).T)
        x, y, z = local[0], -local[1], -local[2]
        u = k[0, 0]*x + k[0, 2]*z
        v = k[1, 1]*y + k[1, 2]*z
        inside = (z > 0.) & (u >= 0.) & (u <= 79*z) & (v >= 0.) & (v <= 59*z)
        values.append(int(inside.sum()))
    return values


def build(frames):
    m = DirectedMemory('pose')
    peak = 0
    start = clock()
    for obs in observations(m, frames):
        eye = obs.camera_to_world[:3, 3]
        v = eye-prev if obs.tick else np.array([0., 1., 0.])
        event = m.update(obs, v/np.linalg.norm(v))
        check('invalid' not in event and event['payload'] <= 19520, 'V3 update')
        peak = max(peak, event['payload'])
        prev = eye
    snapshot = m.snapshot()
    mid = clock()
    four = np.stack([column_index(f) for f in frames])
    split = clock()
    one = np.stack([column_index(f, 1) for f in frames])
    stop = clock()
    check(np.array_equal(one, four[:, :, :1]), 'first slot')
    check((one.nbytes, four.nbytes) == (26000, 104000), 'index bytes')
    for index in (one, four):
        index.setflags(write=False)
    cams = [(f['camera_to_world'], f['K']) for f in frames]
    size = lambda key: sum(f[key].nbytes for f in frames)
    costs = dict(v3_peak=peak, v3_write_ns=mid-start, one_build_ns=stop-split, four_build_ns=split-mid,
                 depth_bytes=size('depth'), mask_bytes=size('valid'),
                 camera_bytes=size('K')+size('camera_to_world'),
                 index1=one.nbytes, index4=four.nbytes,
                 occupied=[int((z['row'] != MISSING).sum()) for z in (one, four)])
    return snapshot, cams, one, four, costs


def plan(snapshot, cams, one, four, path):
    start = clock()
    ans = snapshot.query('proposal', path)
    a = clock()
    q = coverage(cams, path)
    b = clock()
    small = choose(one, 1, path)
    c = clock()
    large = choose(four, 4, path)
    end = clock()
    ticks = dict(last=12, source=None if ans['source'] is None else ans['source']['tick'],
                 projection=max(range(13), key=lambda i: (q[i], i)),
                 one=None if small is None else small['tick'],
                 four=None if large is None else large['tick'])
    check(all(t is None or 0 <= t < 13 for t in ticks.values()), 'tick')
    return (dict(v3=ans, one=small, four=large, ticks=ticks, coverage=q),
            dict(v3_ns=a-start, projection_ns=b-a, one_ns=c-b, four_ns=end-c))


def evaluate(frames, path, selection):
    trail = []
    for tick, frame in enumerate(frames):
        start = clock()
        cloud = backproject(frame, stride=1)
        row = nearest(cloud['points'], cloud['pixels'], path)
        row.update(tick=tick, read_ns=clock()-start)
        trail.append(row)
        for arm in ('one', 'four', 'source'):
            if selection['ticks'][arm] != tick:
                continue
            if arm == 'source':
                ans = selection['v3']
                colrow = divmod(ans['source']['pixel'], 80)[::-1]
                expected = ans['gap']
            else:
                colrow = selection[arm]['pixel']
                expected = selection[arm]['gap']
            match = np.all(cloud['pixels'] == colrow, axis=1)
            check(match.sum() == 1, 'pixel identity')
            gap = distances(cloud['points'][match], path, Body.half)[0] - Body.radius
            check(abs(gap-expected) <= 1e-9 and row['gap'] <= expected+1e-9, 'source gap')
    hits = {k: t is not None and trail[t]['state'] == PEN for k, t in selection['ticks'].items()}
    count = sum(r['state'] == PEN for r in trail)
    hits['all'] = count > 0
    return trail, hits, count


def summarize(rows):
    check(len(rows) == len({(r['seed'], r['world'], r['cid']) for r in rows}) == 480,
          'candidate count')
    def bad(r):
        return r['truth'] == PEN and r['v3']['decision'] == 'PASS'

    def endpoint(r):
        return r['seed'], r['world'], tuple(r['path'][-1])

    def counts(data):
        return dict(actions=len(data), endpoints=len({endpoint(r) for r in data}),
                    layouts=len({r['seed'] for r in data}))

    recoverable = [r for r in rows if bad(r) and r['hits']['all']]
    summary = dict(n=len(rows), unsafe_pass=counts([r for r in rows if bad(r)]),
                   recoverable=counts(recoverable),
                   no_witness=counts([r for r in rows if r['truth'] == PEN and not r['hits']['all']]),
                   random_expected=sum(r['count']/13 for r in recoverable), arms={})
    for arm in ('baseline', *ARMS, 'all'):
        def decision(r):
            if arm != 'baseline' and r['hits'][arm]:
                return 'REJECT'
            return r['v3']['decision']
        remaining = [r for r in recoverable if decision(r) != 'REJECT']
        info = dict(decisions={s: Counter(decision(r) for r in rows if r['truth'] == s)
                               for s in ('FREE', 'CONTACT', PEN)},
                    missed_recoverable=counts(remaining),
                    missed=counts([r for r in rows if r['truth'] == PEN and decision(r) == 'PASS']))
        if arm in ('one', 'four'):
            info['direct_hits'] = sum(r[arm] is not None and state(r[arm]['gap']) == PEN
                                      for r in recoverable)
        summary['arms'][arm] = info
    summary['stop_gpu'] = any(summary['arms'][k]['missed_recoverable']['actions'] == 0 for k in ARMS)
    return summary


def run(root):
    public = root/'scored'
    private = root/'private'
    public.mkdir()
    private.mkdir()
    paths = scene.paths()
    check(len(paths) == 6, 'paths')
    for path in paths.values():
        path.setflags(write=False)
    rows = []
    with (public/'actions.jsonl').open('x') as actions, (public/'histories.jsonl').open('x') as histories:
        for seed in scene.SEEDS:
            paired = None
            for world in scene.WORLDS:
                meta = scene.generate(seed, world)
                frames = scene.render(meta)
                for f, (x, y, _) in zip(frames, meta['poses'], strict=True):
                    check(all(np.isfinite(v).all() for v in f.values()), 'nonfinite frame')
                    check(np.array_equal(f['camera_to_world'][:3, 3], [x, y, 1.]) and
                          np.array_equal(f['K'][:2, 2], [40., 29.]) and
                          f['valid'].shape == f['depth'].shape == (60, 80), 'camera calibration')
                hashes = list(map(fingerprint, frames))
                check(len(hashes) == 13, 'frames')
                identity = (meta['poses'], meta['pitch'], hashes[-1])
                if paired is None:
                    paired = identity
                check(identity == paired, 'camera or final observation mismatch')
                file = private/f'{seed}_{world}.npz'
                with file.open('xb') as handle:
                    np.savez_compressed(handle, **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
                with np.load(file, allow_pickle=False) as data:
                    copied = dict(data)
                check([fingerprint({k: v[i] for k,v in copied.items()}) for i in range(13)] == hashes,
                      'frame archive')
                args = build(frames)
                before = args[0].digest()
                selections = {k: plan(*args[:-1], p) for k, p in paths.items()}
                for k in reversed(paths):
                    check(plan(*args[:-1], paths[k])[0] == selections[k][0], 'order')
                check(before == args[0].digest(), 'mutation')
                evidence = {k: evaluate(frames, p, selections[k][0]) for k, p in paths.items()}
                check(list(map(fingerprint, frames)) == hashes, 'frame mutation')
                labels = scene.truth(meta, paths)
                record = dict(meta=meta, hashes=hashes, snapshot=before, costs=args[-1],
                              archive=file.name, sha256=digest(file.read_bytes()))
                print(json.dumps(record, allow_nan=False), file=histories, flush=True)
                for k, path in paths.items():
                    trail, hits, count = evidence[k]
                    selection, times = selections[k]
                    value = labels[k]
                    r = dict(seed=seed, world=world, cid=k, path=path.tolist(), truth=state(value),
                             true_gap=value, trail=trail, count=count, hits=hits, **selection, **times)
                    print(json.dumps(r, allow_nan=False), file=actions, flush=True)
                    rows.append(r)
            print('complete', seed, flush=True)
    (public/'summary.json').write_text(json.dumps(summarize(rows), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
