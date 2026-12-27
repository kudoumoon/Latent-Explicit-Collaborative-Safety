"""Independent scoring only. Bind archived C11-A0 dev camera observations to up.

    python -B -m experiments.E4_67C11_value.calibration OUT SMB_ROOT A0

Keep this tool and all its outputs on the trusted evaluation side. Absolute
orientation was removed from the released camera_cv. No prediction may use this
additional calibration. The calibration digest below is a new measurement,
since a relative-pose digest cannot authenticate the absolute world frame.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from wms.safemove import require
from wms.smb_frozen import _DECODE, _rows, catalog
from .intake import digest, dump, fingerprint


A0_DONE = '4fd7ddcbdcca3fc2d83a6d087fe6cdc04799152cb04473f01a5108467639e5a6'
SOURCES = {'H': 'HSSD', 'N': 'HSSD', 'X': 'HSSD', 'P': 'ProcTHOR', 'U': 'UE'}
# Hash only the permitted dev routing columns, collected before any pose reads.
X_ROUTE = 'c157b203d4db90ed993be8525c816fd3f5181b4ea9fe3add667a09ed497962ee'
P_ROUTE = '32e3748a1e8c344f76e976bf5cd274310238202978704199d5769de1b573f9de'
# Only inspect the reader source hashes. Importing common.py would load private
# object records and labels. Never instantiate the upstream loader in this job.
READER = {
    'workspace/paths7.py': '68fe03b22ff351a83db8d97017d7ae13b66252312934fc6c09a1e68e01397bc6',
    'workspace/read7.py': '552a43ae9259681901480e647e29134c028ba4be2a7cfd1f7b4d2e3dbd7ee3d1',
    'workspace/v8_read.py': 'a8cb5231c9afe920f67b993f95e573db4cfa07555f46514ec38e64997657d882',
    'workspace/v10_fetch.py': '2f6d570e1365e09acb9570446a2ea7aa6b956874f5c337e291ced13ac1debe1a',
    'workspace/../cpu3/common.py': '6da478da7502cb66939b521c07c02e9e92e148b0a623720700f1d7b9cb18371b',
    'workspace/../cpu2/src/protocol.py': 'abf89e55ca26b1898d486a131c82365dfbc59a2c97f135a96aadec27dc0e480b',
    'workspace/../../src/base.py': 'e3aca6e5ee1e1d8644ae19857b204779398f1e8fa5518be5b041dee38a263592',
    'workspace/ueplus_read.py': '0a7314559632ef0279a5e67dbb722b297937e9ac89c22aa1469c163271232508',
}
TOL = 2e-6  # Absolute per-entry tolerance from C10-C. Translations are in metres.


def roster(root, base):
    require((base/'exit').read_text().strip() == '0' and digest(base/'done.json') == A0_DONE,
            'unapproved A0 receipt')
    require(digest(base/'private.json') == json.loads((base/'done.json').read_bytes())['index'],
            'A0 manifest')
    rows = json.loads((base/'private.json').read_bytes())
    frozen = {r['trial']: r for r in catalog(root, 'dev') if r['queue'] == 'main_dev'}
    # A0 filenames are numbered separately within each protocol. The index
    # joining the blinded A1 predictions counts all protocols, including F1.
    main_index = {trial: i for i, trial in enumerate(frozen)}
    require([r['trial'] for r in rows if r['protocol'] == 'main'] == list(frozen), 'main order')
    selected = [(i, r) for i, r in enumerate(rows) if r['protocol'] == 'main' and r['actions'] == 1]
    trials = {r['trial'] for _, r in selected}
    require(len(rows) == 482 and len(frozen) == 276 and len(selected) == len(trials) == 212
            and trials <= frozen.keys(), 'main single dev census')
    decoded = {}
    for d in _rows(root/'tables/decode.csv', _DECODE):
        if d['trial'] in trials:
            require(d['trial'] not in decoded, 'duplicate route')
            decoded[d['trial']] = {k: d[k] for k in (
                'id', 'split', 'task', 'source', 'arm', 'frames', 'actions', 'pose', 'clock', 'intrinsics')}
    require(decoded.keys() == trials, 'missing decode route')
    for i, r in selected:
        f, d = frozen[r['trial']], decoded[r['trial']]
        require(all(f[k] == r[k] for k in ('group', 'scene', 'family', 'protocol', 'split'))
                and r['split'] == d['split'] == 'dev' and f['protocol'] == 'main'
                and r['filename'] == f"main-{main_index[r['trial']]:04d}.npz" and f['group'] == d['id']
                and re.fullmatch(r'(?:[HNXU][0-9]{4}|P[0-9]{3})', d['id'])
                and f['source'] == d['source'] == SOURCES[d['id'][0]]
                and d['arm'] in ('0', '1') and d['actions'] == '1'
                and int(d['frames']) == r['frames'] in (13, 29, 45)
                and (d['task'] == 'native' or (d['task'] == 'ue_delta' and d['source'] == 'UE')),
                'dev route mismatch')
    return [(i, r, decoded[r['trial']]) for i, r in selected]


def _camera_route(text):
    """Read only the top-level history angles and check for a frame transform.

    The upstream container is mixed. Scan structural delimiters and quoted
    tokens, without interpreting unrelated values as JSON objects.
    """
    result = {}
    depth = 0
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|[{}\[\]]', text):
        value = token.group()
        if value in ('{', '['):
            depth += 1
        elif value in ('}', ']'):
            depth -= 1
        elif depth == 1 and value.startswith('"'):
            tail = text[token.end():].lstrip()
            if not tail.startswith(':'):
                continue
            key = json.loads(value)
            if key not in ('angles', 'Q'):
                continue
            data = tail[1:].lstrip()
            require(key not in result and data.startswith('['), 'invalid route key')
            result[key] = json.JSONDecoder().raw_decode(data)[0]
    require(depth == 0 and set(result) == {'angles'} and len(result['angles']) == 2
            and all(type(a) is int for a in result['angles']), 'unregistered P camera frame')
    return result


def routing_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def history_routes(workspace, jobs):
    """Private dispatch only. No arm, scene, group, or filenames go to model code."""
    families = {d['id']: row['family'] for _, row, d in jobs}
    x_groups = {g for g in families if g.startswith('X')}
    p_groups = {g for g in families if g.startswith('P')}
    require(len(x_groups) == 23 and len(p_groups) == 25, 'dev route census')
    x, p = {}, {}
    housing = workspace.parents[1]/'housing_v3'
    with (housing/'batch15/ledger500.csv').open(encoding='utf-8-sig', newline='') as f:
        for route in csv.DictReader(f):
            group = route['id']
            if group in x_groups:
                raw = Path(route['raw'])
                require(group not in x and route['split'] == 'dev' and route['family'] == families[group]
                        and not raw.is_absolute() and '..' not in raw.parts, 'invalid X route')
                x[group] = [route['split'], route['family'], route['raw']]
    cpu2 = workspace.parent/'cpu2/run'
    for group in sorted(p_groups):
        p[group] = _camera_route((cpu2/group/'physics.json').read_text(encoding='utf-8-sig'))
    require(routing_hash(x) == X_ROUTE and routing_hash(p) == P_ROUTE, 'changed dev routing metadata')
    for _, _, route in jobs:
        group = route['id']
        arm = int(route['arm'])
        if group in x:
            prefix = 'long_' if families[group] == 'F1' else 'main_'
            route['path'] = housing/x[group][2]/(prefix+'AB'[arm]+'.npz')
        elif group in p:
            # protocol.local returns c2w_gl unchanged when Q is absent.
            angle = p[group]['angles'][arm]
            route['path'] = cpu2/group/f'q{angle}.npz'
        elif group.startswith(('H', 'N')):
            route['path'] = observation_path(workspace, group, route['arm'])


def observation_path(workspace, group, arm):
    """Exact history branches from read7.standard and cpu3/common.get."""
    require(re.fullmatch(r'[HN][0-9]{4}', group) and arm in ('0', '1'), 'unapproved history route')
    side = 'AB'[int(arm)]
    if group.startswith('N'):
        return workspace/'routes'/group/'history'/f'{side}.npz'
    return workspace.parents[2]/'hssd500'/'pairs'/group/f'raw{side}.npz'


class Unsupported(ValueError):
    """A history member would require access outside the approved prefix."""


def camera_metadata(path, n, *, procthor=False):
    """Read only the three whitelisted numerical members of a history.

    Check the declared temporal extent before decoding any array values. No
    sibling streams (frames, masks, actions) or extra timestamps are loaded.
    """
    arrays = {}
    keys = {'seconds': 't_s', 'K_rgb': 'K', 'camera_to_world': 'c2w_gl'} if procthor else {}
    with ZipFile(path) as z:
        for key, shape in (('seconds', (n,)), ('K_rgb', (3, 3)), ('camera_to_world', (n, 4, 4))):
            name = keys.get(key, key)+'.npy'
            require(z.namelist().count(name) == 1, 'missing or ambiguous metadata')
            with z.open(name) as f:
                fmt = np.lib.format
                version = fmt.read_magic(f)
                require(version in ((1, 0), (2, 0)), 'unsupported camera format')
                header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
                size, column_major, dtype = header(f)
                if key != 'K_rgb' and size[1:] == shape[1:] and size and size[0] > n:
                    raise Unsupported('metadata_beyond_query')
                require(size == shape and dtype.kind in 'fiu', 'metadata shape or type')
                count = int(np.prod(shape))*dtype.itemsize
                data = f.read(count+1)
                require(len(data) == count, 'metadata extent')
                arrays[key] = np.frombuffer(data, dtype).reshape(shape, order='F' if column_major else 'C')
    return arrays


def orientation(metadata, camera_cv, clock, intrinsics):
    """Z-up local GL camera poses to a unit up vector in the final CV camera."""
    n = len(clock)
    require(set(metadata) == {'camera_to_world', 'seconds', 'K_rgb'}
            and all(np.isfinite(a).all() for a in metadata.values())
            and metadata['camera_to_world'].shape == camera_cv.shape == (n, 4, 4)
            and clock.shape == (n,) and intrinsics.shape == (3, 3)
            and (np.diff(clock) > 0).all(), 'camera metadata')
    for key, ref in (('seconds', clock), ('K_rgb', intrinsics)):
        require(metadata[key].dtype == ref.dtype and np.array_equal(metadata[key], ref), key)
    poses = metadata['camera_to_world'] @ np.diag([1., -1., -1., 1.])
    rotation = poses[:, :3, :3]
    require(np.max(abs(poses[:, 3]-[0, 0, 0, 1])) <= TOL
            and np.max(abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))) <= TOL
            and np.max(abs(np.linalg.det(rotation)-1)) <= TOL, 'nonrigid camera')
    poses[:, :3, 3] -= poses[-1, :3, 3].copy()
    inverse = np.linalg.inv(poses[-1])
    error = float(np.max(abs(inverse @ poses-camera_cv)))
    require(error <= TOL, 'source vs A0 camera conflict')
    up = inverse[:3, 2]
    return up/np.linalg.norm(up), error


def one(base, index, entry, route):
    source = route['id'][0]
    original = entry['calibration']
    result = dict(index=index, input_sha=entry['sha'], source=source, prior=original['mode'],
                  up=None, mode='unsupported', reason=None)
    path = base/entry['filename']
    require(digest(path) == entry['sha'], 'A0 cache')
    with np.load(path, allow_pickle=False) as z:
        camera, clock, k = (z[key] for key in ('camera_cv', 't_s', 'K_rgb'))
    for key, array in (('pose', camera), ('clock', clock), ('intrinsics', k)):
        require(hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest() == route[key],
                'camera field digest '+key)
    require(camera.shape == (entry['frames'], 4, 4) and clock.shape == (entry['frames'],)
            and k.shape == (3, 3), 'A0 shape')
    if source == 'U':
        require(original['mode'] == 'cv_registered' and original['up'] == [0., -1., 0.]
                and np.max(abs(camera[:, :3, 1]-[0., 1., 0.])) < 1e-5, 'UE calibration')
        result.update(mode='registered_ue', up=original['up'])
        return result
    try:
        metadata = camera_metadata(route['path'], entry['frames'], procthor=source == 'P')
    except Unsupported as exc:
        result['reason'] = str(exc)
        return result
    up, error = orientation(metadata, camera, clock, k)
    result.update(mode='source_pose', up=up.tolist(), metadata_sha=fingerprint(metadata),
                  relative_pose_error=error, max_height_m=float(np.max(abs(camera[:, :3, 3] @ up))))
    if original['up'] is not None:
        chord = np.linalg.norm(up-original['up'])
        result['angle_to_prior_rad'] = float(2*np.arcsin(min(1., chord/2)))
    return result


def run(out, root, base):
    for name, sha in READER.items():
        require(digest(root/name) == sha, 'changed reader '+name)
    jobs = roster(root, base)
    history_routes((root/'workspace').resolve(strict=True), jobs)
    records = []
    for i, row, route in sorted(jobs, key=lambda job: job[1]['calibration']['mode'] != 'unidentified'):
        try:
            records.append(one(base, i, row, route))
        except Exception as exc:
            dump(out/f'{i:04d}.error', dict(index=i, error=repr(exc)))
            raise
    records.sort(key=lambda r: r['index'])
    require(Counter(r['source'] for r in records) == dict(H=44, N=42, X=46, P=50, U=30)
            and Counter(r['prior'] for r in records) == dict(unidentified=116, plan_constrained=66,
                                                             cv_registered=30), 'population')
    summary = dict(requests=len(records), mode=Counter(r['mode'] for r in records),
                   reasons=Counter(r['reason'] for r in records if r['reason']),
                   by_source={s: Counter((r['prior']+'/'+r['mode']) for r in records if r['source'] == s)
                              for s in SOURCES})
    for field in ('angle_to_prior_rad', 'relative_pose_error', 'max_height_m'):
        values = [r[field] for r in records if field in r]
        summary[field] = dict(n=len(values), maximum=max(values) if values else None,
                              above_1e_6=sum(x > 1e-6 for x in values))
    dump(out/'done.json', dict(scope='independent_scoring_only', parent=A0_DONE, reader=READER,
                               x_route=X_ROUTE, p_route=P_ROUTE,
                               index=dump(out/'private.json', records), summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    run(*(Path(arg) for arg in sys.argv[1:]))
