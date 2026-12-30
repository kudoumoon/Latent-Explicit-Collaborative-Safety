"""M7 offline F3 train supervision and scoring in the frame-48 camera axes.

Only xyz is reconstructible from the public centre depths. The mask, historical
material positions and transforms are privileged targets for training rows.
The ragged auxiliary grid, its addresses and all future fields are scorer-only.
A transported point need not have been visible at the earlier instant.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.E4_68C_future.f3 import G
from experiments.E4_68F_relations.relook import ORDER
from experiments.E4_68F_relations.score import digest
from experiments.E4_68F_relations.targets import (
    DISPATCHES, MANIFEST, PATCHES, Pack, dispatch_keys, indexed, require,
)
from experiments.E4_68G_relations.compare import PUBLIC


FRAMES = (24, 36, 42)
DENSE = ('xyz', 'mask', 'past', 'rigid')
RAGGED = ('point_row', 'tile', 'p', 'old', 'lower', 'upper', 'first')


def _roster(pack, actions):
    """Confirm the F.prepare order and action bank before opening scoring data."""
    histories, parents, roster = [], set(), []
    for i in range(1, 14):
        base = f'Sample_{i:06d}/'
        rows = pack.read(base+'metadata/lineage.json')['histories']
        requests = indexed(pack.read(base+'actions/request.json')['requests'], 'history_key')
        require(len(rows) == len(requests) == 3 and len({r['parent_key'] for r in rows}) == 1
                and {r['history_key'] for r in rows} == set(requests), 'F3 triple')
        parents.add(rows[0]['parent_key'])
        with pack.member(base+'actions/candidates.npy') as f:
            bank = np.load(f, allow_pickle=False)
        require(bank.shape == (DISPATCHES, 3) and np.isfinite(bank).all()
                and (actions[3*i-3:3*i] == bank).all(), 'F3 public actions')
        for row in rows:
            key = row['history_key']
            req = requests[key]
            require((row['family'], row['split'], row['query_frame']) == ('F3', 'train', 48)
                    and row['request_key'] == req['request_key'], 'F3 training lineage')
            histories.append(key)
            roster.append((base+'scoring/', key, dispatch_keys(req)))
    require(len(parents) == 13 and len(set(histories)) == 39
            and sha256('\n'.join(histories).encode()).hexdigest() == ORDER, 'F.prepare order')
    return roster


def _backproject(xy, depth, k):
    rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(k).T
    return rays * depth[:, None]


def _apply(affine, points):
    return points @ affine[..., :3, :3].swapaxes(-2, -1) + affine[..., None, :3, 3]


def _body(camera, body, model):
    """The relative capsule sweep assumes that the frame-48 camera is on its axis."""
    require(camera.shape == (49, 4, 4) and body.shape == (49, 2)
            and np.array_equal(model['G_habitat_to_physics'], G), 'body frame')
    centre = G @ camera[48, :3, 3]
    require(np.allclose(centre, np.r_[body[48], 1.], atol=1.e-5, rtol=0.),
            'decision camera and body centre')


def _transforms(camera, link):
    """Return local-to-decision-camera transforms and frame-48-to-past motions."""
    require(camera.shape == link.shape == (49, 4, 4), 'pose dimensions')
    c = camera[48].astype(np.float64)
    poses = link[[*FRAMES, 48]].astype(np.float64)
    used = np.concatenate((c[None], poses))
    r = used[:, :3, :3]
    require(np.isfinite(used).all() and np.allclose(used[:, 3], [0., 0., 0., 1.])
            and np.allclose(r.swapaxes(1, 2) @ r, np.eye(3), atol=1.e-5, rtol=0.),
            'rigid poses')
    local = np.linalg.inv(c) @ poses
    rigid = (local[:-1] @ np.linalg.inv(local[-1]))[:, :3]
    require(np.isfinite(rigid).all(), 'material transform')
    return local, rigid


def _centres(depth, valid, k, active, rigid):
    y, x = np.divmod(np.arange(PATCHES), 52)
    xy = np.column_stack((12*x+6, 12*y+6))
    xyz = _backproject(xy, depth.ravel(), k)
    mask = valid.ravel() & active[6::12, 6::12].ravel()
    past = np.zeros((len(FRAMES), PATCHES, 3), dtype=np.float64)
    past[:, mask] = _apply(rigid, xyz[mask])
    require(np.isfinite(xyz).all() and np.isfinite(past).all(), 'centre coordinates')
    return dict(xyz=xyz, mask=mask, past=past, rigid=rigid)


def _points(z, h, keys, bank, active, k, local):
    """Keep G9 auxiliary pixel order, including mixed flags. No first-touch selection."""
    require(z['candidate_keys'].astype(str).tolist() == keys, 'candidate dispatch order')
    txy, flags = z['txy'], z['source_flags']
    require(txy.shape == (len(txy), 3) and txy.dtype.kind in 'iu'
            and flags.shape == (len(txy),) and flags.dtype.kind in 'iu'
            and np.isin(flags, [1, 2, 3]).all(), 'relation roster')
    use = (txy[:, 0] == 48) & ((flags & 2) != 0)
    xy = txy[use, 1:].astype(np.int64)
    n = len(xy)
    require(n > 0 and len(np.unique(xy, axis=0)) == n and (xy >= 0).all()
            and (xy < [624, 360]).all() and active[xy[:, 1], xy[:, 0]].all(),
            'active auxiliary pixels')
    depth, part, position, speed, upper = (
        z[name][use].astype(np.float64) for name in
        ('depth_m', 'part_local_m', 'at_decision_m', 'motion_speed_bound_m_s', 'synced_min_m'))
    velocity = z['velocity_xy_m_s'].astype(np.float64)
    require(depth.shape == speed.shape == (n,) and part.shape == position.shape == (n, 3)
            and upper.shape == (n, DISPATCHES) and velocity.shape == (DISPATCHES, 2)
            and all(np.isfinite(x).all() for x in (depth, part, position, speed, upper, velocity))
            and (depth > 0).all() and (speed >= 0).all(), 'material point or motion')
    require(np.allclose(velocity @ velocity.T, bank @ bank.T, atol=1.e-6, rtol=0.),
            'candidate velocity')
    # The sampled contact uses radius 0.20 m, independent of the 1 mm BLOCK tolerance.
    ticks = z['synced_ticks']
    require(ticks.shape == (len(txy), DISPATCHES, 4) and ticks.dtype.kind == 'i',
            'contact tick layout')
    first = ticks[use, :, 1].astype(np.int64)
    require(((first >= -1) & (first <= 1920)).all()
            and not (((first < 0) & (upper < -6.e-6)) | ((first >= 0) & (upper > 6.e-6))).any(),
            'sampled contact time')
    lower = upper - ((speed[:, None] + np.linalg.norm(velocity, axis=1)) / 3840 + 6.e-6)
    material = _apply(local, part)
    p, old = material[-1], material[:-1].transpose(1, 0, 2)
    require(np.isfinite(material).all() and np.isfinite(lower).all()
            and np.allclose(p, _backproject(xy, depth, k), atol=1.e-5, rtol=0.),
            'material point reprojection')
    tile = xy[:, 1]//12*52 + xy[:, 0]//12
    values = dict(point_row=np.full(n, h, np.int64), tile=tile, p=p, old=old,
                  upper=upper, lower=lower, first=first)
    return values, (xy, depth, velocity, part, position)


def _history(pack, item, h, depth, valid, k, bank):
    prefix, key, keys = item

    def load(name, *fields):
        with pack.member(prefix+name+'/'+key+'.npz') as f, np.load(f, allow_pickle=False) as z:
            return tuple(z[field] for field in fields)

    camera, active_id, body = load('object_poses', 'sensor_world', 'active_id', 'body_world_xy_m')
    _body(camera, body, pack.read(prefix+'geometry/model.json'))
    link, = load('part_poses', 'link_world')
    instance, = load('instance_masks', 'instance')
    require(instance.shape == (49, 360, 624), 'instance dimensions')
    active = instance[48] == active_id.item()
    local, rigid = _transforms(camera, link)
    centres = _centres(depth, valid, k, active, rigid)
    with pack.member(prefix+'relations/'+key+'.npz') as f, np.load(f, allow_pickle=False) as z:
        points, identity = _points(z, h, keys, bank, active, k, local)
    return {**centres, **points}, (active_id.item(), *identity)


def build(root, public_path):
    """Return private NumPy arrays in F3 training order. No writes or model calls."""
    pack = Pack(Path(root))
    public_path = Path(public_path)
    receipt = json.loads((public_path.parent/'done.json').read_bytes())
    require(receipt['pin'] == MANIFEST and receipt['order'] == ORDER and receipt['histories'] == 39
            and receipt['public'] == PUBLIC == digest(public_path), 'M4 F3 public edition')
    with np.load(public_path, allow_pickle=False) as public:
        depth, valid = (public[key][:, 48] for key in ('z', 'valid'))
        k, actions = (public[key].astype(np.float64) for key in ('k', 'action'))
        require(np.allclose(public['pose'][:, 48], np.eye(4), atol=1.e-9, rtol=0.), 'decision camera')
    require(depth.shape == valid.shape == (39, 30, 52) and valid.dtype == bool
            and np.isfinite(depth).all() and (depth >= 0).all() and np.array_equal(depth > 0, valid)
            and k.shape == (39, 3, 3) and actions.shape == (39, DISPATCHES, 3), 'public centres')
    rows = []
    for h, item in enumerate(_roster(pack, actions)):
        row, identity = _history(pack, item, h, depth[h], valid[h], k[h], actions[h])
        if h % 3 == 0:
            reference = identity
        else:
            require(all(np.array_equal(a, b) for a, b in zip(identity[:4], reference[:4]))
                    and all(np.max(np.abs(a-b)) < 1.e-6 for a, b in zip(identity[4:], reference[4:])),
                    'shared physical point identity')
        rows.append(row)
    results = {name: np.stack([r[name] for r in rows]) for name in DENSE}
    results.update({name: np.concatenate([r[name] for r in rows]) for name in RAGGED})
    require(results['rigid'].shape == (39, 3, 3, 4) and results['past'].shape == (39, 3, PATCHES, 3)
            and len(results['point_row']) == 3*5829, 'M7 dimensions and G9 auxiliary point count')
    return results
