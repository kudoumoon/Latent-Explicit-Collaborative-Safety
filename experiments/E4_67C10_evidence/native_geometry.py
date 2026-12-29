"""C10-C. Evaluator only. Physical witnesses for one released request per history."""
import numpy as np

from experiments.E4_67C8G_memory.v3 import strict, points
from experiments.E4_67C8H_validity.timeline import (
    DEEPER, OCCLUDED, OUTSIDE, STATES, SUPPORT, project)
from wms.safemove import require

TILES = 390
SIDE = 32
PROBE = np.array([8, 24])
TOL = 2e-6


def registered(x, slots, world_slots):
    """Align approved camera observations. Keep this world frame out of blind inputs."""
    pose = x['camera_cv'].astype(float)
    path = x['request_cv']
    require(path.shape[0] == 1 and 'command_m' in x and 'actions_m' not in x, 'single request')
    require(world_slots.shape == (len(slots), 4, 4), 'saved poses')
    anchor = world_slots[0] @ np.linalg.inv(pose[slots[0]])
    rot = anchor[:3, :3]
    require(np.max(np.abs(anchor[:3, 3])) <= TOL and
            np.allclose(rot.T @ rot, np.eye(3), atol=TOL, rtol=0) and
            abs(np.linalg.det(rot)-1) <= TOL, 'world transform')
    anchor[:3, 3] = 0.
    world = anchor @ pose
    residual = float(np.max(np.abs(world[slots]-world_slots)))
    require(residual <= TOL, 'camera pose conflict')
    nodes = path[0, :, :3, 3].astype(float) @ rot.T
    move = nodes[-1, :2]
    length2 = move @ move
    require(length2 > 0 and np.linalg.norm(nodes[0]) <= TOL, 'stationary or displaced start')
    # Only a single straight, horizontal, monotone translation admits this reduction.
    f = nodes[:, :2] @ move / length2
    offset = float(np.linalg.norm(nodes[:, :2]-f[:, None]*move, axis=1).max())
    vertical = float(np.abs(nodes[:, 2]).max())
    require(offset <= TOL and vertical <= TOL and (np.diff(f) >= 0.).all() and
            np.allclose(path[0, -1, :3, 3], x['command_m'], atol=TOL, rtol=0),
            'unregistered path: nonhorizontal, bent, prefix or nonmonotone')
    return world, move, dict(camera_error=residual, lateral_error=offset, height_error=vertical)


def first(points_xyz, move):
    """Infimum along the proposal where a point enters the open C2 witness tube."""
    length = np.linalg.norm(move)
    require(length > 0 and np.isfinite(points_xyz).all(), 'invalid sweep')
    u, v = move / length
    x, y, z = points_xyz.T
    along = u*x + v*y
    endcap = np.maximum(np.abs(z)-.30, 0.)**2
    r2 = .195**2 - ((v*x-u*y)**2 + endcap)
    close = r2 > 0
    entry = along - np.sqrt(np.maximum(r2, 0.))
    # The .205 start exclusion implies any forward hit has strictly positive entry.
    live = (x*x+y*y+endcap > .205**2) & close & (along > 0.) & (entry < length)
    require(np.array_equal(strict(points_xyz, move), live) and (entry[live] > 0).all(),
            'analytic vs clamped-segment witness disagreement')
    return np.where(live, entry, np.inf)


def tiled(image):
    """Unflatten without averaging. Pixel order within a tile is row-major."""
    return image.reshape(15, SIDE, 26, SIDE, *image.shape[2:]).swapaxes(1, 2).reshape(
        TILES, SIDE, SIDE, *image.shape[2:])


def four(blocks):
    return blocks[:, PROBE[:, None], PROBE].reshape(len(blocks), 4)


def postcheck(k, world, depth, move, old, tiles):
    """Reproject fixed old points into the last 16 observations, all after the last slot."""
    confirmed = np.zeros(len(old), dtype=bool)
    visible = np.zeros_like(confirmed)
    latest = np.zeros_like(confirmed)
    states = np.zeros((16, len(STATES)), dtype=np.int64)
    for i, (pose, frame) in enumerate(zip(world[-16:], depth[-16:], strict=True)):
        e, _, _ = project(k, pose, frame, move, old)
        states[i] = np.bincount(e, minlength=len(STATES))
        confirmed |= e == SUPPORT
        visible |= e != OUTSIDE
        latest[e >= DEEPER] = e[e >= DEEPER] == SUPPORT

    def counts(mask):
        return np.bincount(tiles[mask], minlength=TILES)

    return dict(post_states=states, ever=counts(confirmed), final=counts(e == SUPPORT),
                latest=counts(latest), outside_all=counts(~visible),
                final_occluded=counts(e == OCCLUDED), final_deeper=counts(e == DEEPER))


def physical(k, world, depth, slots, move):
    """Independent exhaustive scan. Evaluate old witnesses, never label current safety."""
    require(len(depth) == len(world) == slots[-1]+17, 'post window')
    y, x = np.indices((480, 832)).reshape(2, -1)
    rows = []
    for t in slots:
        xyz = points(k, world[t], depth[t], x, y)
        d = first(xyz, move)
        ok = np.isfinite(d)
        require((depth[t].ravel()[ok] > 0).all(), 'invalid depth hit')
        b = tiled(d.reshape(480, 832))
        hit = (y[ok]//SIDE)*26+x[ok]//SIDE
        stats = postcheck(k, world, depth, move, xyz[ok], hit)
        rows.append(dict(first=b.min((1, 2)), count=np.isfinite(b).sum((1, 2)),
                         sparse=four(b).min(1), **stats))
    data = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    data['post_states'] = data['post_states'].reshape(len(slots), 16, len(STATES))
    require((data['sparse'] >= data['first']).all() and
            (data['final'] <= data['latest']).all() and (data['latest'] <= data['ever']).all()
            and (data['ever']+data['outside_all'] <= data['count']).all()
            and np.all(data['post_states'].sum((0, 2)) == data['count'].sum()),
            'physical accounting')
    return data
