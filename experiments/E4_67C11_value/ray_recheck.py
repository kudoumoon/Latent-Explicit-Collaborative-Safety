"""C11-D0. Recompute only the position blocks or compare two full exports.

Use a fresh job directory and the *registered* SHA-256 of each done.json.
Run from the research root with PYTHONPATH=src and single-threaded BLAS.

python -B -m experiments.E4_67C11_value.ray_recheck derive OUT RAY1 RAY1_SHA SMB_ROOT PREP1 PILOT1 FULL1
python -B -m experiments.E4_67C11_value.ray_recheck compare OUT RAY1 NEW NEW_SHA [--ray1-sha RAY1_SHA]

Omit --ray1-sha only for a failed ray1 with no receipt. The comparison
writes comparison.json only, even if all ten arrays match in every file.
The job wrapper owns exit status and commit registration.
"""
import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import verified_bank
from . import ray_extract as rx
from .intake import digest, dump, fingerprint
from .ray import addresses, features


RAY1 = '9c5225429120b118bee0a54d3248d883243c61cf'
FIX = '0d3fc3ced875a86eef5d3d1d52802faefffcf699'
# cy27input2, docs/goal/E4_67C11/A0/runs.csv
A0 = '4fd7ddcbdcca3fc2d83a6d087fe6cdc04799152cb04473f01a5108467639e5a6'
POSITION = ('position', 'last_position')


def _inventory(folder):
    files = {p.name for p in (folder/'features').glob('*.npz')}
    expected = {k+'.npz' for k in rx.KEYS}
    require(files == expected, f'D0 missing {sorted(expected-files)} extra {sorted(files-expected)}')


def _sealed(folder, pin):
    require((folder/'exit').read_text().strip() == '0', 'D0 exit')
    done = json.loads(rx._checked(folder/'done.json', pin))
    require(done['stage'] == 'C11D' and done['a0'] == A0 and done['inputs'] == rx.PINS
            and done['blocks'] == rx.BLOCKS and set(done['records']) == set(rx.KEYS)
            and (done['train'], done['dev'], done['triads']) == (231, 90, 107), 'D0 scope')
    proof = json.loads(rx._checked(folder/'addresses.json', done['addresses']))
    require(set(proof) == set(rx.KEYS), 'D0 address coverage')
    _inventory(folder)
    return done, proof


def _origin(folder, pin):
    commit = (folder/'commit').read_text().strip()
    require(commit == RAY1, 'ray1 commit')
    return dict(run=folder.name, commit=commit, done_sha256=pin)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _recompute(job, x, proof):
    """The complete C9 geo file is hashed. Only calibration and actions are decoded."""
    key = job.key
    blob = rx._checked(job.prep/'geo'/(key+'.npz'), job.geo)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        require(sorted(f.files) == sorted((*rx.CAL, 'actions_m', 'depth_m')), 'C9 geo fields')
        calib = {k: f[k] for k in rx.CAL}
        a = f['actions_m']
    require(_same(a, x['actions']), 'C9 action mismatch '+key)
    r = addresses(**calib, actions_m=a)

    def check(blocks):
        return fingerprint(dict(**calib, **vars(r), actions=a, last_depth=x['last_depth'],
                                **{k: blocks[k] for k in POSITION}))

    require(check(x) == proof, 'ray1 address fingerprint '+key)
    fixed = features(r)
    require(set(fixed) == set(POSITION) and all(
        _same(x[k].reshape(-1, 4)[:, :3], fixed[k].reshape(-1, 4)[:, :3]) for k in POSITION),
        'non-angular position drift '+key)
    for idx in (slice(None, None, -1), slice(17, 18)):
        other = features(addresses(**calib, actions_m=a[idx]))
        require(other.keys() == fixed.keys() and all(
            _same(fixed[k][idx], other[k]) for k in POSITION), 'D0 action dependence '+key)
    return {**x, **fixed}, check(fixed)


def _verify_triads(groups):
    require(len(groups) == 107 and all(len(v) == 3 and len(set(v)) == 1 for v in groups.values()),
            'D0 original or recomputed triad mismatch')


def _fresh(out):
    names = ('done.json', 'addresses.json', 'exit', 'features', 'comparison.json')
    require(not any((out/name).exists() for name in names), 'D0 output already used')


def derive(out, ray1, ray1_sha, root, prep, pilot, full):
    origin = _origin(ray1, ray1_sha)
    done, proof = _sealed(ray1, ray1_sha)
    mapping, jobs = rx.admission(prep, pilot, full)
    roster = rx.routes(root, mapping)
    _fresh(out)
    (out/'features').mkdir(mode=0o700)
    records, updated = {}, {}
    groups = defaultdict(list)
    for key, job in zip(rx.KEYS, jobs, strict=True):
        require(job.key == key, 'C9 dispatch order')
        original = rx.read_one(ray1, key, done['records'][key])
        fixed, updated[key] = _recompute(job, original, proof[key])
        uid, query, order = roster[key]
        verified_bank(uid, fixed['actions'][np.argsort(order)])
        # Terminal RGB-D content was checked in the pinned ray1 job. This
        # pass checks the catalogue identity and both sets of address bytes.
        groups[uid].append((proof[key], updated[key], query, key < '231'))
        path = out/'features'/(key+'.npz')
        with path.open('xb') as f:
            np.savez(f, **fixed)
        records[key] = digest(path)
        stored = rx.read_one(out, key, records[key])
        require(all(_same(stored[k], fixed[k] if k in POSITION else original[k]) for k in stored),
                'D0 byte round trip '+key)
        print('verified', key, flush=True)
    _verify_triads(groups)
    _inventory(out)
    pin = dump(out/'addresses.json', updated)
    dump(out/'done.json', dict(stage='C11D', inputs=rx.PINS, a0=A0, workers=1, records=records,
                               addresses=pin, train=231, dev=90, triads=107, blocks=rx.BLOCKS,
                               parent=origin, recomputed=POSITION, angular_depth_commit=FIX))


def _difference(name, a, b):
    """Compare C-order element bytes, including the sign of numerical zero."""
    require(a.shape == b.shape, 'D0 shape mismatch '+name)
    if a.dtype == b.dtype:
        raw = np.dtype(f'V{a.itemsize}')
        mask = np.ascontiguousarray(a).view(raw) != np.ascontiguousarray(b).view(raw)
    else:
        mask = np.ones(a.shape, dtype=bool)
    count = int(mask.sum())
    if not count:
        return None
    non_angle = count - int(mask[:, 3::4].sum()) if name in POSITION else count
    return dict(elements=count, non_angle_elements=non_angle,
                max_abs=float(np.max(np.abs(a[mask].astype(float) - b[mask].astype(float)))),
                dtypes=[a.dtype.str, b.dtype.str])


def compare(out, ray1, new, new_sha, ray1_sha=None):
    _fresh(out)
    origin = _origin(ray1, ray1_sha)
    origin['exit'] = int((ray1/'exit').read_text().strip())
    if ray1_sha is None:
        require(origin['exit'] != 0 and not (ray1/'done.json').exists(),
                'only failed unsealed ray1 can omit --ray1-sha')
        _inventory(ray1)
        # Self-observed hashes only identify the comparison inputs. They
        # cannot satisfy derive(), which always needs a successful receipt.
        old_pins = {k: digest(ray1/'features'/(k+'.npz')) for k in rx.KEYS}
        origin['observed_npz_sha256'] = old_pins
    else:
        old_pins = _sealed(ray1, ray1_sha)[0]['records']
    done, _ = _sealed(new, new_sha)
    commit = (new/'commit').read_text().strip()
    require(commit != RAY1 and new.resolve() != ray1.resolve(), 'expected a separate fixed job')
    if 'parent' in done:
        require(ray1_sha is not None and done['parent'] == _origin(ray1, ray1_sha)
                and done['recomputed'] == list(POSITION) and done['angular_depth_commit'] == FIX,
                'D0 derivation provenance')
    changes = {name: {} for name in (*rx.BLOCKS, 'actions')}
    for key in rx.KEYS:
        old = rx.read_one(ray1, key, old_pins[key])
        fixed = rx.read_one(new, key, done['records'][key])
        for name, rows in changes.items():
            delta = _difference(name, old[name], fixed[name])
            if delta:
                rows[key] = delta
    summary = {}
    for name, rows in changes.items():
        summary[name] = dict(changed_histories=len(rows), by_history=rows,
                             changed_elements=sum(v['elements'] for v in rows.values()),
                             max_abs=max((v['max_abs'] for v in rows.values()), default=0.),
                             non_angle_elements=sum(v['non_angle_elements'] for v in rows.values()))
    bad = sum(r['non_angle_elements'] for r in summary.values())
    target = dict(run=new.name, commit=commit, done_sha256=new_sha, derived='parent' in done)
    dump(out/'comparison.json', dict(ray1=origin, new=target, histories=len(rx.KEYS),
                                     blocks=summary, non_angle_elements=bad))
    require(bad == 0, 'non-angular changes recorded in comparison.json')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    for run, names in ((derive, ('out', 'ray1', 'ray1_sha', 'root', 'prep', 'pilot', 'full')),
                       (compare, ('out', 'ray1', 'new', 'new_sha'))):
        cmd = sub.add_parser(run.__name__)
        cmd.set_defaults(run=run)
        for name in names:
            cmd.add_argument(name, type=str if name.endswith('_sha') else Path)
        if run is compare:
            cmd.add_argument('--ray1-sha')
    args = vars(parser.parse_args())
    args.pop('run')(**args)
