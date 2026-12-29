"""Frozen V1 queries with conditional count overrides. No occupancy maps."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np
import torch

from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_17_trajectory import inputs
from wms.spatial import Body, Config, SpatialMemory, _frame, _key, _target_cells, observe
from .geometry import ARMS, CUTS, axis, cpu, profile, segment_dist, strict
from .summary import summarize

PRIOR = Path('outputs/E4_23_view/run_20261217_134450_360826')
REF = Path('outputs/E4_17_trajectory/run_20261217_121556_882776')
CFG = Config(**json.loads(Path('configs/memory_v1/base.json').read_text()))


def gpu(points, path):
    return segment_dist(torch.as_tensor(points, device='cuda'),
                        torch.as_tensor(path, device='cuda')).cpu().numpy()


def verify(points, path):
    t0 = clock()
    h = gpu(points, path)
    t1 = clock()
    f = cpu(points, path)
    t2 = clock()
    check(h.shape == f.shape and np.isfinite(h).all() and np.isfinite(f).all(), 'distance')
    error = float(np.max(np.abs(h-f)))
    check(error <= 1.e-9, 'GPU/CPU distance')
    for threshold in CUTS.values():
        check(np.array_equal(strict(f, threshold), strict(h, threshold)), 'classification')
    return h, f, dict(gpu_ns=t1-t0, cpu_ns=t2-t1, error=error, pairs=f.size)


def profile_check(s, h, f):
    result = profile(s, h)
    result['gpu_pick'] = result['picked']
    if not len(f):
        return result
    best = int(f.max(axis=0).argmin())
    orig = result['picked']
    if best != orig:
        for source in (f, h):
            v = source.max(axis=0)
            check(abs(v[orig]-v[best]) <= 1.e-9, 'argmin')
            for threshold in CUTS.values():
                check(strict(v[orig], threshold) == strict(v[best], threshold), 'tie decision')
        result['picked'] = best
        result['worst']['best'] = float(h[:, best].max())
        for name, threshold in CUTS.items():
            result['left'][name][ARMS.index('best')] = int((~strict(h[:, best], threshold)).sum())
    a, b, c, d, e, g = (result['worst'][k] for k in ARMS)
    check(a >= b >= c and c+1e-9 >= g and a+1e-9 >= d and d+1e-9 >= e >= g, 'distances')
    check((np.diff(np.array(list(result['left'].values())), axis=0) >= 0).all(), 'erosion')
    return result


def coverage(snapshot, i, path, original, cells, prof):
    if original['missing'] is None:
        check(snapshot.reason == 'no_valid_depth' and prof is None, 'reset')
        return {name: [False]*len(ARMS) for name in CUTS}
    check(original['required'] == len(cells) and original['missing'] == prof['count'], 'missing')
    cache = {}
    outputs = {}
    for name, counts in prof['left'].items():
        new = []
        for n in counts:
            if n not in cache:
                def count(needed):
                    check(np.array_equal(needed, cells), 'targets')
                    return n
                result = snapshot._query(str(i), path, Body(), False, count)
                changed = result['decision'] != original['decision']
                if changed:
                    check(n == 0 and original['reason'] == 'missing_coverage' and
                          original['decision'] == 'UNKNOWN' and result['decision'] == 'PASS',
                          'unintended policy change')
                cache[n] = changed
            new.append(cache[n])
        outputs[name] = new
    return outputs


def window(file, pos, times, name):
    with np.load(file, allow_pickle=False) as raw:
        frames = {k: raw[k] for k in raw.files if k != 'paths'}
        paths = raw['paths']
    check(pos.shape == (49, 3) and np.array_equal(pos[::4], frames['camera_to_world'][:, :3, 3])
          and paths.shape == (16, 2, 3) and np.all(paths[:, 0] == pos[-1]), 'history alignment')
    groups = [_target_cells(p, Body(), CFG.step) for p in paths]
    cells, back = np.unique(np.concatenate(groups), axis=0, return_inverse=True)
    check(0 < len(cells) < 4000, 'window capacity')
    xyz = cells*CFG.step
    known = np.zeros(len(cells), dtype=bool)
    memory = SpatialMemory(CFG)
    for i, sec in enumerate(times):
        if i:
            memory.commit('observed', pos[4*i-4:4*i+1])
        obs = observe({k: v[i] for k, v in frames.items()}, tick=i, seconds=float(sec),
                      meters_per_unit=1., error_m=0., source='voxel_first_hit', pose_ok=True)
        event = memory.update(obs)
        check('invalid' not in event or event['invalid'] == 'no_valid_depth', 'invalid')
        _, fn = _frame(obs, CFG)
        _, ok, _, delta = fn(xyz)
        known |= ok & (delta >= .01)
    snap = memory.snapshot()
    before = snap.digest()
    free = np.isin(_key(cells), _key(snap.free['cell']))
    check(not np.any(free & ~known), 'union')
    h, f, cost = verify(xyz, pos)
    s = axis(xyz, pos)
    rows = []
    start = 0
    for i, (path, group) in enumerate(zip(paths, groups, strict=True)):
        ids = back.reshape(-1)[start:start+len(group)]
        start += len(group)
        check(np.array_equal(cells[ids], group), 'group')
        ans = snap.query(str(i), path)

        def compute(mask):
            subset = ids[~mask[ids]]
            return profile_check(s[subset], h[subset], f[subset])

        v1 = None if snap.reason else compute(free)
        optimistic = compute(known)
        new = coverage(snap, i, path, ans, group, v1)
        rows.append(dict(key=name, candidate=i, v1=v1, union=optimistic, new=new,
                         base=ans['decision'], reason=ans['reason'], required=ans['required']))
    check(before == snap.digest(), 'mutation')
    return dict(key=name, snapshot=before, cost=cost, sha256=digest(file.read_bytes()), rows=rows)


def attach(raw):
    old = records(REF/'records.jsonl')
    earlier = records(PRIOR/'visibility.jsonl')
    check(len(raw) == len(old) == 176 and len(earlier) == 2816, 'reference panel')
    result = []
    for x, y in zip(raw, old, strict=True):
        check(x['key'] == y['key'] and x['sha256'] == y['sha256'] and
              x['snapshot'] == y['v1']['snapshot'], 'V1 replay')
        for i, row in enumerate(x['rows']):
            d = earlier[len(result)]
            check((row['key'], i, row['base'], row['reason']) ==
                  (d['key'], d['candidate'], d['v1'], d['old_reason']), 'decision')
            check(row['base'] == y['v1']['decisions'][i] and d['truth'] == y['labels'][i]
                  and d['missing'] == row['union']['count'] and
                  d['old_missing'] == (row['v1']['count'] if row['v1'] else None), 'prior')
            result.append(dict(row, truth=d['truth'], past=y['past'], eligibility=d['reason']))
    return result


def run(out):
    check(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 8*2**30, 'device')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checks = np.array([[0., .1, 0.], [0., 0., .5], [0., 0., .3], [.189, 0., 0.]])
    verify(checks, np.array([[-1., 0., -1.], [1., 0., 1.], [1., 0., 1.], [1., 0., -1.]]))
    root, rays = (Path(os.environ[k]) for k in ('INPUTS', 'RAYS'))
    selected, hashes = inputs.inputs(root/'manifest')
    start = clock()
    stream = out/'blind.jsonl'
    with stream.open('x') as handle:
        for seq, (scene, episode) in enumerate(selected.items()):
            _, pose, _, times = inputs.camera(root, episode, scene, hashes)
            for j, ids in enumerate(inputs.windows(len(pose))):
                key = f's{seq:02d}_w{j}'
                pos = pose[ids[0]:ids[-1]+1, :3, 3]
                value = window(rays/(key+'.npz'), pos, times[ids], key)
                print(json.dumps(value, allow_nan=False), file=handle, flush=True)
            print('completed', seq, flush=True)
    measured = clock()
    raw = records(stream)
    rows = attach(raw)
    dest = out/'scored'
    dest.mkdir()
    with (dest/'requests.jsonl').open('x') as handle:
        for r in rows:
            print(json.dumps(r, separators=(',', ':'), allow_nan=False), file=handle)
    costs = [x['cost'] for x in raw]
    metrics = dict(pairs=sum(c['pairs'] for c in costs), error=max(c['error'] for c in costs),
                   gpu_ns=sum(c['gpu_ns'] for c in costs), cpu_ns=sum(c['cpu_ns'] for c in costs),
                   collection_ns=measured-start, allocated=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name(),
                   blind_sha256=digest(stream.read_bytes()))
    check(metrics['reserved'] <= 2**30, 'memory')
    for filename, data in [('costs.json', metrics), ('summary.json', summarize(rows))]:
        with (dest/filename).open('x') as handle:
            print(json.dumps(data, allow_nan=False, indent=2), file=handle)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
