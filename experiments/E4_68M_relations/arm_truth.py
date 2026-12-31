"""M18b scoring only. Never import in a model, fit, or nomination process.

load(data) returns 48 F2 rows ordered by M3 index. All keys, membership,
poses, motion and outcomes are privileged. No contact-selected pixel is read.
"""
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from experiments.E4_68F_relations.score import check, digest


DATA = '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'
R4 = 'a14dc005b8b67c9156530b67a99314af1f6d9df3d6d0689c4da4e509a8e24f98'
FRAMES = (24, 36, 42)
STATES = ('outside', 'missing', 'nearer', 'mixed', 'other_support', 'active_support', 'pass')
ARMS = dict(A='decrease', B='increase', C='hold', D='increase')


def status(lo, hi):
    """The only nullable upper bound is the censored fixed mesh at 0.75 m."""
    check(np.isfinite(lo), 'invalid lower bound')
    if hi is None:
        check(lo == .75, 'invalid fixed censoring')
        return 'FREE'
    check(np.isfinite(hi) and lo <= hi, 'invalid clearance bounds')
    if hi < -.001:
        return 'BLOCK'
    if lo > .001:
        return 'FREE'
    if -.001 <= lo and hi <= .001:
        return 'CONTACT'
    return 'REVIEW'


def outcome(row, expected):
    """Check the physical interval against each source and the M3 action label."""
    active, fixed, gap = (row[k] for k in ('active_gap_m', 'fixed_gap_m', 'gap_m'))
    censored = row['fixed_censored']
    check(active[1] is not None and gap[1] is not None and row['duration_s'] == 1.
          and censored is (fixed[1] is None) and censored == (fixed[0] >= .75)
          and (censored or fixed[0] == fixed[1]),
          'physical duration or censoring')
    a, f, g = (status(*x) for x in (active, fixed, gap))
    merged = [min(active[0], fixed[0]), active[1] if censored else min(active[1], fixed[1])]
    check(np.allclose(gap, merged, rtol=0, atol=1.e-12), 'combined physical interval')
    check(g == expected and set(row['labels']) == {'archive', 'lecs', 'original_catalog',
                                                  'recomputed'}
          and set(row['labels'].values()) == {g}, 'physical label disagreement')
    return dict(active_gap_m=active, fixed_gap_m=[fixed[0], np.nan if censored else fixed[1]],
                gap_m=gap, fixed_censored=censored, status=g, active_status=a, fixed_status=f)


def dispatch(row, keys, route, request):
    """Raw arm and dispatch, independent of directory letter and native slot."""
    check(row['arm'] in ARMS and route['raw_arm'] == row['arm']
          and route['raw_group'] == row['raw_group'] and route['trial'] == row['trial'],
          'raw arm mapping')
    for record in (route, request):
        check((record['split'], record['family'], record['protocol'], record['query_frame'])
              == ('train', 'F2', 'diverse', 48), 'F2 training records only')
        for field in ('history', 'request', 'branch', 'decision', 'parent', 'trial'):
            check(record[field+'_key'] == row[field if field != 'trial' else 'trial_key'],
                  'mismatched '+field)
        check(record['group_key'] == row['event'] and
              Path(row['path']).relative_to(Path(row['path']).parents[1]).as_posix()
              == record['observation_path'], 'history observation')
    bank = request['candidates']
    slots = [c['bank_row'] for c in bank]
    native = [c['native_idx'] for c in bank]
    check(request['duration_s'] == 1. and len(bank) == len(set(keys)) == 34
          and [c['dispatch_idx'] for c in bank] == list(range(34))
          and [c['candidate_key'] for c in bank] == keys
          and native == route['order_dispatch_to_native'] and sorted(native) == list(range(34))
          and len(set(slots)) == 34 and min(slots) >= 0 and max(slots) < 136,
          'candidate order')
    return slots


def check_joint(q, arm, model):
    """Verify the archived 49-step native schedule in metres or radians."""
    limit, gamma = model['joint_limit'], model['gamma']
    times = (np.arange(49)-48)/24.
    x = np.clip((times+1)*.5, 0., 1.)
    smooth = x*x*(3.-2.*x)
    ref = {'A': 1.-smooth, 'B': smooth, 'C': .5, 'D': .5+gamma*(smooth-.5)}[arm]
    check(q.shape == (49,) and np.isfinite(q).all() and limit > 0 and gamma > 0
          and np.allclose(q, limit*ref, rtol=0, atol=1.e-6), 'joint schedule')


def visibility(xyz, k, depth, instance, active_id):
    """r4d_rel.probe_batch on historical camera coordinates. A proxy, not identity."""
    uvw = xyz @ k.T
    z = uvw[:, 2]
    x, y = np.rint(uvw[:, :2]/np.where(z > 0., z, 1.)[:, None]).astype(int).T
    height, width = depth.shape
    ix = np.flatnonzero((z > 0) & (x >= 1) & (x < width-1) & (y >= 1) & (y < height-1))
    result = np.zeros(len(z), np.int8)
    x, y = x[ix], y[ix]
    patch = np.stack([depth[y+j, x+i] for j in (-1, 0, 1) for i in (-1, 0, 1)], axis=1)
    valid = (np.isfinite(patch) & (patch > 0)).all(1)
    lo, hi = patch.min(1)-z[ix], patch.max(1)-z[ix]
    support = (lo >= -.02) & (hi <= .02)
    result[ix] = np.select([~valid, lo > .02, hi < -.02,
                            support & (instance[y, x] == active_id), support],
                           [1, 6, 2, 5, 4], default=3)
    # A rounded pixel can be supported but never sampled by the 12-pixel grid.
    sampled = np.full(len(z), -1, np.int32)
    centre = (x % 12 == 6) & (y % 12 == 6) & (depth[y, x] > 0)
    sampled[ix[centre]] = (y[centre]//12)*(width//12) + x[centre]//12
    return result, sampled


def transform(matrix, xyz):
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def centres(camera, link, depth, k, instance, active_id):
    """Rigid propagation from every measured frame-48 active centre, in camera 48."""
    check(camera.shape == link.shape == (49, 4, 4) and instance.shape == depth.shape
          and depth.shape[0] == 49 and k.shape == (3, 3), 'pose or sensor shape')
    poses = np.concatenate([camera, link])
    rotation = poses[:, :3, :3]
    check(np.isfinite(poses).all() and np.allclose(poses[:, 3], [0., 0., 0., 1.])
          and np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1.e-5)
          and np.allclose(np.linalg.det(rotation), 1., atol=1.e-5), 'rigid poses')
    y, x = np.mgrid[6:depth.shape[1]:12, 6:depth.shape[2]:12].reshape(2, -1)
    z = depth[48, y, x]
    active = (instance[48, y, x] == active_id) & np.isfinite(z) & (z > 0)
    uv = np.stack((x, y, np.ones_like(x)), axis=1)
    xyz = (uv @ np.linalg.inv(k).T)*z[:, None]
    now = xyz[active]
    local = transform(np.linalg.inv(link[48]) @ camera[48], now)
    delta = np.full((len(FRAMES), len(x), 3), np.nan)
    seen = np.full(delta.shape[:2], -1, np.int8)
    sampled = np.full(delta.shape[:2], -1, np.int32)
    for j, t in enumerate(FRAMES):
        old = transform(link[t], local)
        delta[j, active] = transform(np.linalg.inv(camera[48]), old)-now
        old_camera = transform(np.linalg.inv(camera[t]), old)
        seen[j, active], sampled[j, active] = visibility(old_camera, k, depth[t], instance[t],
                                                        active_id)
    return dict(xyz=xyz, active=active, delta=delta, visibility=seen, sampled=sampled)


def stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def index(records):
    result = {r['history_key']: r for r in records}
    check(len(records) == len(result) == 4, 'four unique histories')
    return result


def release(root):
    """Bind all accessed files to the immutable r4 inventory."""
    file = root/'FILES.sha256'
    check(root.name == 'SMB_upgrade_20261230_r4' and digest(file) == R4, 'r4 edition')
    pins = {}
    with file.open() as fp:
        for line in fp:
            pin, name = line.rstrip('\n').split('  ', 1)
            if name.startswith('Sample_0000'):
                pins[name] = pin

    def verified(path):
        key = path.relative_to(root).as_posix()
        check(path.resolve(strict=True) == path and digest(path) == pins[key], 'r4 file '+key)
        return path
    return verified


def history(verified, row, model, public):
    path = Path(row['path'])
    scoring = path.parents[1]/'scoring'
    name = row['history']+'.npz'
    kind = model['kind']
    unit = {'prismatic': 'm', 'revolute': 'rad'}[kind]
    check(row['motion'] == kind+'_'+ARMS[row['arm']] and model['joint_unit'] == unit,
          'joint type')
    with np.load(verified(scoring/'part_poses'/name)) as part, \
            np.load(verified(scoring/'object_poses'/name)) as obj:
        q = part['q_'+unit]
        camera, link = obj['sensor_world'], part['link_world']
        active_id = obj['active_id'].item()
        check(active_id == model['instance']
              and np.array_equal(part['sim_time'], obj['sim_time'])
              and np.allclose(part['sim_time'], (np.arange(49)-48)/24., atol=1.e-7, rtol=0)
              and np.allclose(np.linalg.inv(camera[48]) @ camera, public['pose'],
                              atol=1.e-6, rtol=0), 'camera, part or clock alignment')
    check_joint(q, row['arm'], model)
    with np.load(verified(scoring/'instance_masks'/name)) as z:
        instance = z['instance']
    source = verified(path/'depth/frames.npy.zst')
    raw = subprocess.run(['zstd', '-dc', '--', str(source)], check=True, stdout=subprocess.PIPE)
    depth = np.load(io.BytesIO(raw.stdout), allow_pickle=False)
    check(depth.shape == (49, 360, 624)
          and np.array_equal(depth[:, 6::12, 6::12], public['z']), 'M3 depth order')
    points = centres(camera, link, depth, public['k'], instance, active_id)
    return dict(kind=kind, q=q, amplitude=q[48]-q[24], delta_q=q[list(FRAMES)]-q[48],
                **points)


def load(data):
    """Read only pinned M3 and the matching 12 r4 F2 train events.

    All arrays have 48 leading rows. index selects M3 predictions. group and
    component use M3 codes. arm gives the native A/B/C/D. kind determines the
    units of q[49], signed amplitude q48-q24 and delta_q[3] (past minus now).
    The three [34,2] gap_m intervals have their own status[34]. Censored fixed
    uppers are NaN. REVIEW is unresolved. xyz[1560,3] is in camera 48 in metres
    with zero depth invalid. active[1560] is valid centre membership.
    delta[3,1560,3] is displacement in camera 48 at FRAMES minus position at 48
    in metres, NaN outside active. visibility[3,1560] is -1 there. Only code 5
    supports a historical return from the part, without proving material identity.
    sampled[3,1560] gives the valid old centre index only if the projected pixel
    rounds to an M3 grid centre, else -1. It does not assert depth agreement.
    """
    data = Path(data)
    check(digest(data/'done.json') == DATA, 'M3 edition')
    meta = json.loads((data/'done.json').read_bytes())
    for key, suffix in [('private', '.json'), ('public', '.npz'), ('targets', '.npz')]:
        check(digest(data/(key+suffix)) == meta[key], 'M3 '+key)
    private = json.loads((data/'private.json').read_bytes())
    with np.load(data/'targets.npz') as z:
        ids = np.flatnonzero(z['family'] == 2)
        labels = {k: z[k] for k in ('group', 'component', 'y', 'contact')}
    check(len(ids) == 48 and len(set(labels['group'][ids])) == 12, 'F2 roster')
    with np.load(data/'public.npz') as z:
        public = {k: z[k][ids] for k in ('pose', 'k', 'z', 'action')}
    rows = [private['rows'][i] for i in ids]
    check(all((r['family'], r['split'], r['protocol']) == ('F2', 'train', 'diverse/HSSD')
              for r in rows), 'F2 training histories only')
    root = Path(rows[0]['path']).parents[2]
    verified = release(root)
    output = []
    for j, (i, row) in enumerate(zip(ids, rows)):
        sample = Path(row['path']).parents[1]
        check(sample.parent == root, 'inconsistent r4 root')
        def read(name):
            return json.loads(verified(sample/name).read_bytes())

        h = row['history']
        keys = private['candidate_keys'][i]
        route = index(read('audit/route.json')['records'])[h]
        req = index(read('actions/request.json')['requests'])[h]
        slots = dispatch(row, keys, route, req)
        bank = np.load(verified(sample/'actions/candidates.npy'), allow_pickle=False)
        check(bank.shape == (136, 3) and np.array_equal(bank[slots], public['action'][j]),
              'M3 candidate vectors')
        physical = read('scoring/physical_truth.json')
        truths = {v['candidate_key']: v for v in physical['rows']}
        check(len(truths) == len(physical['rows']) == 136 and physical['active_hz'] == 1920
              and physical['static_limit_m'] == .75, 'r4 truth coverage')
        expected = np.select([labels['y'][i], labels['contact'][i]], ['BLOCK', 'CONTACT'],
                             default='FREE')
        values = stack([outcome(truths[k], label) for k, label in zip(keys, expected)])
        motion = history(verified, row, read('scoring/geometry/model.json'),
                         {k: v[j] for k, v in public.items()})
        output.append(dict(index=i, group=labels['group'][i], component=labels['component'][i],
                           arm=row['arm'], **values, **motion))
    result = stack(output)
    for g in np.unique(result['group']):
        ix = np.flatnonzero(result['group'] == g)
        check(sorted(result['arm'][ix]) == list('ABCD')
              and len(set(result['kind'][ix])) == len(set(result['component'][ix])) == 1
              and (public['action'][ix] == public['action'][ix[0]]).all()
              and (public['z'][ix, 48] == public['z'][ix[0], 48]).all(), 'event alignment')
    return result
