"""A0 trusted dispatch and archival integrity. No labels or model decisions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from wms.smb_frozen import catalog

SIZES = {'f1_control': (30, 30), 'counterfactual': (90, 3060),
         'main': (276, 2388), 'diverse': (86, 2924)}


def digest(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(x):
    h = hashlib.sha256()
    for k, a in sorted(x.items()):
        h.update(repr((k, a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def dump(file, obj):
    with Path(file).open('x') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')
    return digest(file)


def plane(xyz):
    """An axis conditional on horizontal translation. No assumed camera roll."""
    p = np.asarray(xyz, dtype=float).reshape(-1, 3)
    # Canonical addition order across alternative commands.
    p = p[np.lexsort(p.T)]
    v, r = np.linalg.eigh(p.T @ p)
    unit = r[:, 0]
    if unit[1] > 0:
        unit = -unit
    residual = float(np.max(abs(p @ unit)))
    spread = float(np.sqrt(max(0., v[1])))
    ok = spread >= .001 and residual <= 1e-6 and unit[1] < -1e-6
    return dict(up=unit.tolist() if ok else None, residual=residual, spread=spread)


def calibrate(x, protocol):
    centers = x['camera_cv'][:, :3, 3].astype(float)
    path = x['request_cv'][:, :, :3, 3].astype(float)
    registered = protocol == 'counterfactual' or 'depth_uv' in x
    observed = plane(centers)
    union = plane(np.vstack((centers, path.reshape(-1, 3))))
    diff = None
    if observed['up'] and union['up']:
        chord = np.linalg.norm(np.subtract(observed['up'], union['up']))
        diff = float(2*np.arcsin(np.clip(chord/2, 0, 1)))
    if registered:
        up, mode = [0., -1., 0.], 'cv_registered'
    elif observed['up']:
        up, mode = observed['up'], 'history_plane'
    elif union['up']:
        up, mode = union['up'], 'plan_constrained'
    else:
        up, mode = None, 'unidentified'
    lengths = np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1)
    bend = lengths - np.linalg.norm(path[:, -1], axis=1)
    return dict(up=up, mode=mode, observed=observed, union=union, axis_diff_rad=diff,
                height=None if up is None else float(np.max(abs(centers @ up))),
                path_dz=None if up is None else float(np.max(abs(path @ up))),
                moving=int((lengths > 1e-6).sum()), nonstraight=int((bend > 1e-6).sum()),
                longest=float(lengths.max()))


def init(root):
    global DEV
    DEV = Development(root, split='dev')


def read_case(job):
    try:
        return _read_case(job)
    except Exception as exc:
        out, i, row = job
        dump(out/(row['protocol']+f'-{i:04d}.error'), dict(index=i, error=repr(exc)))
        raise


def _read_case(job):
    out, i, row = job
    p = row['protocol']
    file = out/f'{p}-{i:04d}.npz'
    x = DEV.read(p, row['trial'], depth=True)
    if p == 'main':
        require(('depth_uv' in x) == (DEV._rows[row['trial']]['source'] == 'UE'), 'UE route')
    full = fingerprint(x)
    obs = fingerprint({k: x[k] for k in ('rgb', 'depth_m', 'valid', 'K_rgb', 'camera_cv', 't_s')})
    y = {k: a for k, a in x.items() if k != 'rgb'}
    c = calibrate(y, p)
    with file.open('xb') as f:
        np.savez(f, **y)
    entry = dict(**row, filename=file.name, full=full, observation=obs,
                 arrays=fingerprint(y), sha=digest(file), size=file.stat().st_size,
                 frames=len(x['rgb']), duration=float(x['t_s'][-1]-x['t_s'][0]),
                 dimensions=list(x['depth_m'].shape[1:]), uv='depth_uv' in y,
                 actions=len(y['request_cv']), steps=y['request_cv'].shape[1], calibration=c)
    dump(file.with_suffix('.json'), entry)
    return entry


def load(base, entry):
    path = base/entry['filename']
    require(digest(path) == entry['sha'], 'cache hash')
    with np.load(path, allow_pickle=False) as z:
        y = dict(z)
    require(fingerprint(y) == entry['arrays'], 'cached input mismatch')
    for a in y.values():
        a.setflags(write=False)
    return y


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    c = [r['calibration'] for r in rows]
    dimensions = Counter(str(r['dimensions']) for r in rows)
    return dict(requests=len(rows), actions=sum(r['actions'] for r in rows),
                frames=Counter(r['frames'] for r in rows), groups=len(groups),
                scenes=len({r['scene'] for r in rows}), channels=dimensions,
                calibration=Counter(r['mode'] for r in c),
                nonstraight=sum(r['nonstraight'] for r in c), bytes=sum(r['size'] for r in rows),
                hz_mismatch=sum(abs((r['frames']-1)/24-r['duration']) > 1e-5 for r in rows),
                invalid_dz=sum(r['up'] is not None and max(r['height'], r['path_dz']) > 1e-6 for r in c),
                identical_requests=sum(len(g)-len({r['full'] for r in g}) for g in groups.values()),
                identical_observations=sum(len(g)-len({r['observation'] for r in g}) for g in groups.values()))


def intake(out, root):
    dev = Development(root, split='dev')
    queues = {r['trial']: r['queue'] for r in catalog(dev.root, 'dev')}
    entries = []
    stats = {}
    with ProcessPoolExecutor(8, initializer=init, initargs=(root,)) as pool:
        for p, (n, a) in SIZES.items():
            tasks = [(out, i, r) for i, r in enumerate(dev.roster(p))]
            cases = []
            for j, r in enumerate(pool.map(read_case, tasks)):
                cases.append(r)
                if (j+1) % 10 == 0:
                    print(p, j+1, n, flush=True)
            require(len(cases) == n and sum(r['actions'] for r in cases) == a, 'population')
            for name, sub in [('single', 1), ('bank', 34)]:
                rows = [r for r in cases if r['actions'] == sub]
                if rows:
                    stats[p+'_'+name] = summarize(rows)
            if p == 'main':
                require(Counter(r['actions'] for r in cases) == {1: 212, 34: 64}, 'main')
            if p == 'f1_control':
                pair = defaultdict(list)
                for r in cases:
                    r['role'] = queues[r['trial']]
                    if r['role'] == 'uncertainty_only':
                        pair[r['group']].append(r['full'])
                require(len(pair) == 6 and all(len(v) == 2 for v in pair.values()), 'F1 pairs')
                for uid in pair:
                    require(Counter(r['role'] for r in cases if r['group'] == uid) ==
                            dict(uncertainty_only=2, never_seen_control=1, reveal=2), 'F1 roles')
                stats['F1_pairs'] = dict(checked=6, same=sum(a == b for a, b in pair.values()))
            if p == 'diverse':
                stats['reference_count'] = sum(r['family'] == 'F4' for r in cases)
                require(stats['reference_count'] == 18, 'F4 population')
            entries.extend(cases)
    require(len({r['trial'] for r in entries}) == len(entries) == 482, 'roster')
    require(sum(r['size'] for r in entries) <= 80*2**30, 'size')
    dump(out/'done.json', dict(index=dump(out/'private.json', entries),
                               summary=dump(out/'summary.json', stats)))


if __name__ == '__main__':
    intake(Path(sys.argv[1]), sys.argv[2])
