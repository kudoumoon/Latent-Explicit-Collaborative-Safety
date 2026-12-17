"""Paired room histories. RGB and depth use the same solids, independent pixel grids.

Right/up/back in a WMS camera map to world +X/+Z/-Y. HY uses right/down/forward.
The renderer alone knows the room. Memory and dense queries receive measurements.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from wms.directed import DirectedMemory
from wms.spatial import Body, Config, EPS, SpatialMemory, distances, observe


Y = -0.70 * np.sin(np.pi * np.arange(13) / 12) ** 2
Y[[0, -1]] = 0.
Y.setflags(write=False)
SIDES = {'O': 0, 'L': -1, 'R': 1}
WALL_WIDTH = .08
BODY = Body()
BASE = Path(__file__).resolve().parents[2] / 'configs/memory_v1/base.json'


@dataclass(frozen=True)
class Room:
    near: float
    end: float
    half_width: float
    front: float
    ceiling: float
    side: int


def _room(seed, world):
    rng = np.random.default_rng(seed)
    return Room(rng.uniform(.69, .79), rng.uniform(.42, .50),
                rng.uniform(1.75, 2.1), rng.uniform(1.65, 2.15),
                rng.uniform(2.22, 2.65), SIDES[world])


def _rays(w, h):
    f = 640 * 480 / 720
    fx, fy = f * w / 832, f * h / 480
    cx, cy = (w - 1) / 2, (h - 1) / 2
    k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    return (np.arange(w) - cx)[None, :] / fx, (cy - np.arange(h))[:, None] / fy, k


def _intersect(room, y, dx, dz):
    # Direction is (dx, 1, dz), hence ray parameter equals axial depth.
    # Both grids are even, so neither dx nor dz has a zero entry.
    side = room.half_width / abs(dx)
    vertical = np.where(dz > 0., room.ceiling - 1., -1.) / dz
    front = room.front - y
    depth = np.minimum(np.minimum(side, vertical), front)
    material = np.where(depth == front, 0, np.where(depth == side, 1,
                                                    np.where(dz > 0., 2, 3)))
    if room.side:
        # Full-height slab. From the camera y range its end faces cannot
        # precede the near x face, but both y bounds are included.
        enter = np.maximum(room.near / abs(dx), -.35 - y)
        leave = np.minimum((room.near + WALL_WIDTH) / abs(dx), room.end - y)
        hit = (room.side * dx > 0) & (enter <= leave) & (enter < depth)
        depth[hit] = np.broadcast_to(enter, depth.shape)[hit]
        material[hit] = 4
    return depth, material


def _textures(seed):
    """Periodic world-space surfaces. The two lateral walls share one texture."""
    rng = np.random.default_rng([seed, 402])
    v, u = np.indices((256, 256))
    atlas = []
    for i, base in enumerate([(180, 174, 158), (164, 177, 180), (227, 225, 209),
                              (139, 112, 87), (130, 107, 78)]):
        a, b = ((128, 32) if i == 3 else (64, 128))
        tiles = rng.uniform(-19., 19., (256 // b, 256 // a))
        level = tiles[v // b, u // a] + rng.normal(0., 3., u.shape)
        if i in (3, 4):
            level += 7. * np.sin(v * .85 + 2. * np.sin(u * .09))
        level -= 35. * ((v % b < 2) | (u % a < 2))
        if i != 3:
            level -= 17. * ((v % b == 8) | (u % a == 8))
        rgb = np.array(base) + rng.uniform(-26., 26., 3) + level[..., None]
        atlas.append(np.clip(rgb, 0, 255).astype(np.uint8))
    return np.stack(atlas)


def render(seed, world):
    """Return only the 13 observed 480 x 832 RGB frames, indexed 0 to 12."""
    room = _room(seed, world)
    dx, dz, _ = _rays(832, 480)
    textures = _textures(seed)
    rgb = np.empty((len(Y), 480, 832, 3), dtype=np.uint8)
    for tick, y in enumerate(Y):
        d, material = _intersect(room, y, dx, dz)
        x = abs(dx) * d
        forward = y + d
        up = 1. + dz * d
        horizontal = (material == 2) | (material == 3)
        u = np.where((material == 1) | (material == 4), forward, x)
        v = np.where(horizontal, forward, up)
        iu = np.floor(128 * u).astype(np.int32) % 256
        iv = np.floor(128 * v).astype(np.int32) % 256
        rgb[tick] = textures[material, iv, iu]
    return rgb


def _observations(room):
    dx, dz, k = _rays(80, 60)
    for tick, y in enumerate(Y):
        d, _ = _intersect(room, y, dx, dz)
        pose = np.array([[1., 0., 0., 0.], [0., 0., -1., y],
                         [0., 1., 0., 1.], [0., 0., 0., 1.]])
        frame = dict(depth=d, K=k, valid=np.ones_like(d, dtype=bool), camera_to_world=pose)
        yield observe(frame, tick=tick, seconds=tick / 24, meters_per_unit=1.,
                      error_m=0., source='analytic_visible_depth', pose_ok=True)


def _state(gap):
    return 'PENETRATION' if gap < -EPS else 'CONTACT' if gap <= EPS else 'FREE'


def _truth(room, path):
    """Independent analytic axis-to-solid clearance, for horizontal x sweeps at y=0."""
    lo, hi = sorted(path[:, 0])
    clearance = min(1. - BODY.half, room.ceiling - 1. - BODY.half,
                    room.half_width + lo, room.half_width - hi, room.front, 2.)
    if room.side:
        # The solid contains y=0 and every height of the capsule axis.
        wall_min, wall_max = sorted([room.side * room.near,
                                     room.side * (room.near + WALL_WIDTH)])
        clearance = min(clearance, max(wall_min - hi, lo - wall_max, 0.))
    gap = float(clearance - BODY.radius)
    return dict(gap_m=gap, state=_state(gap))


def _bounded(memory, observations, paths):
    start = perf_counter_ns()
    peak = 0
    for obs in observations:
        eye = obs.camera_to_world[:3, 3]
        if obs.tick:
            memory.commit('executed', np.stack((previous, eye)))
            direction = np.sign(eye[1] - previous[1])
        else:
            direction = 1.  # No prior executed motion. Initial direction is the optical axis.
        if isinstance(memory, DirectedMemory):
            event = memory.update(obs, np.array([0., direction, 0.]))
        else:
            event = memory.update(obs)
        if 'invalid' in event:
            raise ValueError(event['invalid'])
        peak = max(peak, event['payload'])
        previous = eye
    update_ns = perf_counter_ns() - start
    before = memory.snapshot().digest()
    start = perf_counter_ns()
    state = memory.snapshot()
    answers = {side: state.query(side, path, BODY) for side, path in paths.items()}
    query_ns = perf_counter_ns() - start
    if before != memory.snapshot().digest():
        raise ValueError('query mutated state')
    result = dict(payload_bytes=event['payload'], peak_payload_bytes=peak,
                  update_ns=update_ns, query_ns=query_ns, digest=before)
    for side, row in answers.items():
        result[side] = dict(gap_m=row['gap'], state=row['physical'], decision=row['decision'],
                            missing=row['missing'], required=row['required'], reason=row['reason'])
    return result


def _dense(observations, paths):
    """All measured XYZ, no grid or free-space certificate. Never infer safe from absence."""
    start = perf_counter_ns()
    points = []
    for obs in observations:
        v, u = np.nonzero(obs.valid)
        d, k = obs.depth[v, u], obs.K
        camera = np.column_stack(((u - k[0, 2]) * d / k[0, 0],
                                  (k[1, 2] - v) * d / k[1, 1], -d))
        t = obs.camera_to_world
        points.append(camera @ t[:3, :3].T + t[:3, 3])
    xyz = np.concatenate(points)
    update_ns = perf_counter_ns() - start
    xyz.setflags(write=False)
    result = dict(payload_bytes=xyz.nbytes, peak_payload_bytes=xyz.nbytes, update_ns=update_ns)
    start = perf_counter_ns()
    for side, path in paths.items():
        gap = float(distances(xyz, path, BODY.half).min() - BODY.radius)
        result[side] = dict(gap_m=gap, state=_state(gap), missing=None, required=None,
                            decision='REJECT' if gap < -EPS else 'UNKNOWN')
    result['query_ns'] = perf_counter_ns() - start
    return result


def explicit(seed, world):
    """Compute arm responses before labeling. Times exclude shared rendering and audit hashes."""
    room = _room(seed, world)
    observations = list(_observations(room))
    paths = {side: np.array([[0., 0., 1.], [x, 0., 1.]])
             for side, x in [('left', -.92), ('right', .92)]}
    cfg = Config(**json.loads(BASE.read_text()))
    result = dict(v1=_bounded(SpatialMemory(cfg), observations, paths),
                  v3=_bounded(DirectedMemory('pose'), observations, paths),
                  dense=_dense(observations, paths))
    result['truth'] = {side: _truth(room, path) for side, path in paths.items()}
    result['meta'] = dict(near_x=room.near, far_y=room.end, slab_width=WALL_WIDTH,
                          initial_direction='+Y optical axis', subsequent='last executed displacement',
                          depth_shape=[60, 80], ticks=len(Y), fps=24)
    return result
