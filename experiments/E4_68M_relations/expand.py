"""E4.68-M trusted CPU preparation for the original HSSD Diverse train protocol.

Only sensors/ is a capture input. public.npz contains the F-style centre
measurements and candidate vectors. plans.npz contains observed and proposed
clocks separately. targets.npz and private.json must stay with the evaluator.
The r4 export is used to verify alignment, never as a new source of supervision.
"""
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, digest, sha, store
from wms import smb, smb_diverse, smb_evaluation

# Route B, 20261230T1143Z/p0/SNAPSHOT.sha256. Only the original native train
# rows are joined. No extensions, P0 supplements or derivative records.
ROWS = '61ecc1d3e4356fc3a5c481daae40ba14f372ff79eaad62ab1d6b8e4a436f3031'
MAPPING = 'da698b076ed7122fbb1c287c8ea9166ddc3d4d4c3f3faa73898a89ec7d0d9a9b'
TRAIN_ONLY = '7b00183d30709fe605791723723ab77af56c931a82e45c6ec0b95c0ab9616582'
ORDER = '6ba2fe7ebfddcd5e66b7c18dd0b13385d4c28ede2a71e32c6166e5eeb41c7a53'
# E4_68F/results/f68prep1.json
F_ORDER = '8ed2ffef422b99c2bc444781fa64a89512279e07f64c64bed3dc87149d6f23bf'
F_INDEX = '975250b49e0893cfadfab638527ce7dfb4d0b8aaa4460661892d8187ef6241cd'
F_PUBLIC = '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb'
FAMILIES = {'F1': 33, 'F2': 48, 'F3': 39, 'F5': 39, 'F6': 36}
SENSORS = ('rgb', 'camera_cv', 'K_rgb', 't_s')
FIELDS = {*SENSORS, 'depth_m', 'valid', 'actions_m', 'request_cv', 'request_index', 'query_index'}


def read_lines(path, expected):
    data = path.read_bytes()
    check(digest(data) == expected, 'changed ' + path.name)
    return map(json.loads, io.BytesIO(data))


def order(rows):
    return digest('\n'.join(r['history'] for r in rows).encode())


def check_route(r, original):
    check(r['split'] == original['split'] == 'train'
          and r['protocol'] == 'diverse/HSSD' and original['protocol'] == 'diverse'
          and r['version'] == 'SMB-r4.0' and r['source'] == 'HSSD'
          and r['family'] in FAMILIES and r['family'] == original['family']
          and r['trial'] == original['trial'] and r['raw_group'] == original['group']
          and r['scene'] == original['scene'] and r['frames'] == 49 and r['candidates'] == 34
          and r['cross_split_parent'] is False and r['cross_split_asset'] is False,
          'not a native Diverse train history')


def roster(p0, root):
    original = smb_diverse.catalog(root, 'train')
    allowed = list(smb_diverse._rows(smb_diverse._verified(
        root/'dynamic/diverse/catalog/train_only.csv', TRAIN_ONLY)))
    check(len(allowed) == len(original) == 234 and all(r['split'] == 'train' for r in allowed)
          and {r['trial'] for r in allowed} == {r['trial'] for r in original},
          'strict original training list')
    eligible = {r['trial']: r for r in original if r['family'] != 'F4'}
    rows = sorted((r for r in read_lines(p0/'rows.jsonl', ROWS)
                   if r['version'] == 'SMB-r4.0' and r['protocol'] == 'diverse/HSSD'),
                  key=lambda r: r['path'])
    check(len(rows) == len(eligible) == 195 and set(eligible) == {r['trial'] for r in rows}
          and Counter(r['family'] for r in rows) == FAMILIES
          and order(rows) == ORDER and order(rows[:39]) == F_ORDER, 'train coverage or order')
    for field in ('history', 'request', 'branch', 'trial_key', 'path', 'archive_rgbd_mask_sha256'):
        check(len({r[field] for r in rows}) == len(rows), 'duplicate ' + field)
    for r in rows:
        check_route(r, eligible[r['trial']])
    return rows, eligible


def grouping(rows):
    """Join events, scenes and repeated assets transitively before any folds."""
    owners = {}
    roots = list(range(len(rows)))

    def root(i):
        while i != roots[i]:
            i = roots[i]
        return i

    for i, r in enumerate(rows):
        for field in ('event', 'parent', 'asset'):
            check(r[field], 'missing ' + field)
            a, b = root(i), root(owners.setdefault((field, r[field]), i))
            roots[max(a, b)] = min(a, b)

    def encode(values):
        codes = {}
        return np.array([codes.setdefault(v, len(codes)) for v in values], dtype=np.int32)

    return dict(component=encode(root(i) for i in range(len(rows))),
                group=encode(r['event'] for r in rows), parent=encode(r['parent'] for r in rows),
                asset=encode(r['asset'] for r in rows),
                family=np.array([int(r['family'][1:]) for r in rows], dtype=np.int32))


def overlap(group, n=39):
    result = {}
    for k, v in group.items():
        before, after = set(v[:n]), set(v[n:])
        result[k] = dict(total=len(before | after), f3=len(before), additional_set=len(after),
                         shared=len(before & after), additional_histories_linked_to_f3=int(
                             np.isin(v[n:], v[:n]).sum()))
    return result


def verify_arrays(data, meta):
    check(set(data) == set(meta) == FIELDS, 'native numeric whitelist')
    for key, a in data.items():
        spec = meta[key]
        check(list(a.shape) == spec['shape'] and a.dtype.str == spec['dtype']
              and a.nbytes == spec['nbytes']
              and digest(memoryview(np.ascontiguousarray(a)).cast('B')) == spec['array_sha256'],
              'r4 array mismatch ' + key)


def check_plan(data):
    check(data['query_index'].shape == () and int(data['query_index']) == 48
          and data['t_s'].shape == (49,)
          and np.allclose(data['t_s'], np.arange(49)/24, atol=1e-7, rtol=0), 'observation clock')
    check(np.array_equal(data['request_index'], np.arange(13))
          and data['actions_m'].shape == (34, 3)
          and np.array_equal(data['request_cv'], smb.paths(data['actions_m'], 13)), 'native plan')


def sensor_views(data):
    rgb = data['rgb']
    check(rgb.shape == (49, 360, 624, 3) and rgb.dtype == np.uint8, 'native resolution')
    k, pose = data['K_rgb'], data['camera_cv']
    rot = pose[:, :3, :3].astype(np.float64)
    check(np.allclose(k[:2, 2], [311.5, 179.5], atol=1e-6, rtol=0)
          and np.allclose(k[[0, 1], [1, 0]], 0) and np.allclose(pose[-1], np.eye(4), atol=1e-5)
          and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
          and np.allclose(np.linalg.det(rot), 1., atol=1e-5), 'HY calibration')
    z, valid, color = [data[k][:, 6::12, 6::12].copy() for k in ('depth_m', 'valid', 'rgb')]
    check(z.shape == valid.shape == (49, 30, 52) and np.array_equal(z > 0, valid), 'centre depth')
    return ({k: data[k] for k in SENSORS},
            dict(z=np.where(valid, z, 0), valid=valid, pose=pose, k=k,
                 action=data['actions_m'], rgb=color))


def stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def save(path, arrays):
    with path.open('xb') as stream:
        np.savez(stream, **arrays)
    return sha(path)


def verify_f3(index, centers):
    # F wrote the index with protocol.store, including its trailing newline.
    check(len(index) == len(centers) == 39
          and digest((json.dumps(index, sort_keys=True) + '\n').encode()) == F_INDEX,
          'F3 sensor digest')
    buf = io.BytesIO()
    np.savez(buf, **stack(centers))
    check(digest(buf.getbuffer()) == F_PUBLIC, 'F3 centre digest')


def prepare_inputs(rows, eligible, root, out):
    sensors = out/'sensors'
    sensors.mkdir(mode=0o700)
    centers, plans, index = [], [], {}
    for i, r in enumerate(rows):
        raw = smb_diverse.load(root, eligible[r['trial']], depth=True)
        data = smb.checked(raw, 'diverse', True)
        check_plan(data)
        # r4 provides a checksum for every original tensor. Do not decode a
        # derived branch or append any additional action from the dispatcher.
        cal = Path(r['path'])/'calibration.json'
        check(cal.resolve(strict=True) == cal, 'calibration path')
        meta = json.loads(smb_diverse._verified(cal, r['calibration_sha256']))
        check(meta['intact'] and meta['query_index'] == 48, 'r4 query')
        verify_arrays(data, meta['fields'])
        sensor, center = sensor_views(data)
        key = f'{i:03d}'
        index[key] = save(sensors/(key+'.npz'), sensor)
        centers.append(center)
        plans.append({k: data[k] for k in ('t_s', 'request_cv', 'request_index')})
        del sensor, data, raw
        if i == 38:
            verify_f3(index, centers)
        if (i+1) % 10 == 0 or i in (38, 194):
            print('verified histories', i+1, flush=True)
    public = save(out/'public.npz', stack(centers))
    store(sensors/'index.json', index)
    return public, sha(sensors/'index.json'), stack(plans)


def verify_dispatch(r, bank):
    check(len(bank) == 34 and set(bank) == set(range(34)), 'incomplete native bank')
    path = Path(r['path'])
    offset = 'ABCD'.index(path.name.removeprefix('history_')) * 34
    for j, native in enumerate(smb_diverse._order(r['raw_group'])):
        b = bank[j]
        check(b['history_key'] == r['history'] and b['request_key'] == r['request']
              and b['trial_key'] == r['trial_key'] and b['group_key'] == r['event']
              and b['parent_key'] == r['parent'] and b['asset_key'] == r['asset']
              and b['decision_key'] == r['decision'] and b['branch_key'] == r['branch']
              and b['family'] == r['family'] and b['split'] == 'train'
              and b['protocol'] == 'diverse' and b['source'] == 'HSSD'
              and b['sample'] == path.parent.parent.name
              and b['observation_path'] == str(Path('observations')/path.name)
              and b['calibration_sha256'] == r['calibration_sha256'], 'r4 lineage')
        check(b['proposals'] == 34 and b['dispatch_idx'] == j and b['native_idx'] == native
              and b['role'] == ('ORIGINAL' if j == 0 else 'STOP' if j == 1 else 'ALT')
              and b['bank_row'] == offset+j, 'dispatch order')
        check(b['query_frame'] == 48 and b['history_frames'] == 49 and b['plan_nodes'] == 13
              and b['physical_time_available'] is True and b['duration_s'] == 1., 'action clock')


def targets(p0, root, rows):
    """Offline only. Enforce exact mapping and read status from the original CSV."""
    banks = defaultdict(dict)
    keys = set()
    for b in read_lines(p0/'candidate_mapping.jsonl', MAPPING):
        if b['protocol'] != 'diverse':
            continue
        bank = banks[b['history_key']]
        check(b['candidate_key'] not in keys and b['dispatch_idx'] not in bank, 'duplicate slot')
        bank[b['dispatch_idx']] = b
        keys.add(b['candidate_key'])
    check(len(keys) == 6630 and set(banks) == {r['history'] for r in rows}, 'candidate coverage')
    by_trial = {r['trial']: r for r in rows}
    labels = defaultdict(dict)
    for x in smb_evaluation._selected(root, 'dynamic/diverse/catalog/candidates.csv', by_trial):
        t, j = x['trial'], int(x['action'])
        r = by_trial[t]
        check(x['group'] == r['raw_group'] and x['arm'] == r['arm']
              and j not in labels[t], 'original candidate')
        labels[t][j] = dict(status=x['status'])
    original, durations, candidates = [], [], []
    for r in rows:
        bank = banks[r['history']]
        verify_dispatch(r, bank)
        source = [x['status'] for x in smb_evaluation._ordered(labels[r['trial']], 34)]
        check(all(source[j] == b['source_label'] for j, b in bank.items()), 'source disagreement')
        original.append(source)
        durations.append([bank[j]['duration_s'] for j in range(34)])
        candidates.append([bank[j]['candidate_key'] for j in range(34)])
    status = np.asarray(original)
    return dict(y=status == 'BLOCK', contact=status == 'CONTACT'), np.asarray(durations), candidates


def main(p0, root, out):
    check(out.is_dir() and not any(out.iterdir()), 'need an empty run output directory')
    rows, eligible = roster(p0, root)
    groups = grouping(rows)
    counts = overlap(groups)
    check([counts[k]['total'] for k in ('group', 'parent', 'asset', 'component')]
          == [61, 40, 56, 35], 'group coverage')
    public, index, plans = prepare_inputs(rows, eligible, root, out)
    labels, duration, candidates = targets(p0, root, rows)
    # The native 13-node plan has no per-node timestamp. Keep the registered
    # one-second duration separate from request_index and observed t_s.
    plans_sha = save(out/'plans.npz', dict(**plans, duration_s=duration))
    targets_sha = save(out/'targets.npz', dict(**labels, **groups))
    store(out/'private.json', dict(rows=rows, candidate_keys=candidates))
    block, contact = (int(labels[k].sum()) for k in ('y', 'contact'))
    store(out/'done.json', dict(histories=len(rows), candidates=duration.size, split='train',
          protocol='diverse/HSSD', by_family=FAMILIES, overlap=counts,
          labels=dict(BLOCK=block, CONTACT=contact, FREE=duration.size-block-contact),
          history_frames=49, query_frame=48, history_hz=24, plan_nodes=13, duration_s=1.,
          order=ORDER, public=public, index=index, plans=plans_sha, targets=targets_sha,
          private=sha(out/'private.json'), f3=dict(order=F_ORDER, index=F_INDEX, public=F_PUBLIC),
          rows=ROWS, mapping=MAPPING, train_only=TRAIN_ONLY))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
