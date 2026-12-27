"""C11-B5. Check eight frozen nominations against a second historical observation.

Both observations belong to one history. Constant-velocity agreement and a
pair of sweep votes neither identify an object nor establish its current state.
"""
import numpy as np

from wms.safemove import require
from . import motion_votes as votes
from .motion_votes import STATIC
from .ray import HEIGHT, TICKS, VELOCITIES, WIDTH


LAG = 12
ANCHORS = TICKS[4:-1]
NEIGHBOURS = tuple((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
BUDGET = len(ANCHORS) * (1 + len(VELOCITIES) + len(NEIGHBOURS))


def _calibration(K_rgb, camera_cv, t_s):
    """B0 camera and clock contract, independent of any depth values."""
    k, pose, time = (np.asarray(x, dtype=np.float64) for x in (K_rgb, camera_cv, t_s))
    require(k.shape == (3, 3) and pose.shape == (49, 4, 4) and time.shape == (49,)
            and all(np.isfinite(x).all() for x in (k, pose, time))
            and k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
            and np.array_equal(k[2], [0, 0, 1])
            and np.allclose(time, np.arange(49)/24, atol=1e-6, rtol=0),
            'B5 calibration or clock')
    rot = pose[:, :3, :3]
    require(np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            and np.allclose(pose[-1], np.eye(4), atol=1e-5, rtol=0)
            and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5, rtol=0)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-5, rtol=0), 'B5 camera pose')
    return k, pose, time


def _read(depth_m, tick, row, col):
    depth = np.asarray(depth_m[tick, row, col], dtype=np.float64)
    require(np.isfinite(depth).all() and (depth >= 0.).all(), 'B5 sampled axial depth')
    return depth


def _xyz(k, pose, tick, row, col, depth):
    rays = np.stack(((col-k[0, 2])/k[0, 0], (row-k[1, 2])/k[1, 1], np.ones_like(depth)), -1)
    local = rays * depth[..., None]
    xyz = np.einsum('...ij,...j->...i', pose[tick, :3, :3], local) + pose[tick, :3, 3]
    xyz[depth == 0.] = 0.
    require(np.isfinite(xyz).all(), 'B5 measured coordinates')
    return xyz


def _project(k, pose, earlier, predicted, valid):
    camera = pose[earlier]
    inverse = np.linalg.inv(camera[:, :3, :3])
    local = np.einsum('nij,nvj->nvi', inverse, predicted-camera[:, None, :3, 3])
    require(np.isfinite(local).all(), 'B5 projected coordinates')
    z = local[..., 2]
    front = valid[:, None] & (z > .05)
    uv = np.divide(local[..., :2], z[..., None], where=front[..., None],
                   out=np.zeros_like(local[..., :2]))
    col, row = np.moveaxis(np.rint(uv * np.diag(k)[:2] + k[:2, 2]), -1, 0)
    inside = front & (col >= 0) & (col < WIDTH) & (row >= 0) & (row < HEIGHT)
    row, col = (np.where(inside, x, -1).astype(np.int32) for x in (row, col))
    return row, col, np.where(valid[:, None], z, 0.)


def verify(indices, K_rgb, camera_cv, t_s, depth_m, actions_m):
    """Preserve input order, with one global B4 address per tick 16,20,...,44.

    xyz is the anchor in query CV coordinates. row, col, z and depth refer to
    the earlier frame, in B0 velocity order. Missing addresses use -1. Use
    available before interpreting distance. The static centre is shared with
    its patch and can match at the image edge. Only complete patches can
    certify deeper. Each read is charged even if two projections coincide.
    """
    k, pose, time = _calibration(K_rgb, camera_cv, t_s)
    require(depth_m.shape == (49, HEIGHT, WIDTH), 'B5 depth shape')
    ids, tick, y, x = votes._addresses(indices)
    require(np.array_equal(np.sort(tick), ANCHORS), 'B5 one address per anchor tick')
    earlier = tick - LAG
    velocity = np.asarray(VELOCITIES)
    anchor_depth = _read(depth_m, tick, y, x)
    valid = anchor_depth > 0.
    xyz = _xyz(k, pose, tick, y, x, anchor_depth)
    predicted = xyz[:, None] + (time[earlier]-time[tick])[:, None, None] * velocity
    row, col, z = _project(k, pose, earlier, predicted, valid)

    depth = np.zeros_like(z)
    i, v = np.nonzero(row >= 0)
    depth[i, v] = _read(depth_m, earlier[i], row[i, v], col[i, v])
    available = depth > 0.
    sy, sx = row[:, STATIC], col[:, STATIC]
    visible = (sy >= 1) & (sy < HEIGHT-1) & (sx >= 1) & (sx < WIDTH-1)
    j = np.flatnonzero(visible)
    dy, dx = np.asarray(NEIGHBOURS).T
    neighbours = np.zeros((len(ids), len(NEIGHBOURS)))
    neighbours[j] = _read(depth_m, earlier[j, None], sy[j, None]+dy, sx[j, None]+dx)
    near = np.minimum(depth[:, STATIC], neighbours.min(axis=1))
    observed = visible & (near > 0.)
    deeper = observed & (near > z[:, STATIC]+.16)
    reads = len(ids) + len(i) + len(j)*len(NEIGHBOURS)
    require(reads <= BUDGET, 'B5 depth read budget')

    measured = _xyz(k, pose, earlier[:, None], row, col, depth)
    distance = np.where(available, np.linalg.norm(measured-predicted, axis=-1), 0.)
    matched = available & (distance <= .010)
    # Propagate both measurements independently. Neither sweep can change the
    # point selection or use another velocity's agreement with the old depth.
    x0 = xyz[:, None] - (time[tick]-time[-1])[:, None, None] * velocity
    x0[~valid] = 0.
    second = measured - (time[earlier]-time[-1])[:, None, None] * velocity
    second[~matched] = 0.
    first = votes.sweep(dict(x0=x0, valid=valid), actions_m)
    both = first & matched & votes.sweep(dict(x0=second, valid=valid), actions_m)
    return dict(indices=ids, tick=tick, earlier=earlier, anchor_depth=anchor_depth, xyz=xyz,
                row=row, col=col, z=z, depth=depth, neighbours=neighbours, distance=distance,
                budget=np.asarray(BUDGET), reads=np.asarray(reads), valid=valid, visible=visible,
                observed=observed, deeper=deeper, available=available, matched=matched,
                first=first, both=both)
