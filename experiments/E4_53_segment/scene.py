"""Static twin posts. Analytic pinhole renderer and continuous capsule labels.

Units are metres. World axes are right, forward, up. The camera looks along
+Y at both endpoints. Only the renderer and the private scorer know the layout.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np

from experiments.E4_52_history_binding.protocol import check

W, H = 832, 480
F = 640 * 480 / 720
K = np.array([[F, 0., 415.5], [0., F, 239.5], [0., 0., 1.]])
BODY, POST, EPS = .20, .04, .001
LENGTHS = (.4, .6, .8)
STATES = tuple("".join(pair) for pair in itertools.product("UVX", repeat=2))
LAYOUTS = {"dev": tuple(range(453001, 453003)), "main": tuple(range(453101, 453125))}


@dataclass(frozen=True)
class Layout:
    seed: int
    axes: np.ndarray
    distances: np.ndarray
    places: np.ndarray
    poses: np.ndarray
    room: np.ndarray
    pigment: np.ndarray
    height: float


def make_layout(seed):
    rng = np.random.default_rng(seed)
    sign = 1 if seed % 2 else -1
    theta = rng.uniform(23., 29.)
    bias = rng.uniform(-3., 3.)

    def ray(deg):
        t = math.radians(deg + bias)
        return np.array([sign * math.cos(t), math.sin(t)])

    axes = np.stack([ray(theta), ray(-theta)])
    distances = rng.uniform([.718, .918], [.762, .962])
    # X is between U and V but outside both physical sweeps.
    off = (1 if (seed // 2) % 2 else -1) * 1.3
    places = np.stack([d * np.vstack([axes, ray((1-2*j)*off)]) for j, d in enumerate(distances)])
    poses = np.broadcast_to(np.eye(4), (13, 4, 4)).copy()
    t = np.arange(13)
    yaw = np.radians(sign * np.interp(t, [0, 4, 8, 12], [0, 90, 90, 0]))
    shift = rng.uniform(.30, .37) * (1 if (seed // 4) % 2 else -1)
    poses[:, 1, 3] = np.interp(t, [0, 4, 8, 12], [0, shift, -shift, 0])
    poses[:, 2, 3] = 1.
    for i, a in enumerate(yaw):
        c, s = math.cos(a), math.sin(a)
        poses[i, :3, :3] = [[c, 0, s], [-s, 0, c], [0, -1, 0]]
    room = rng.uniform([1.85, 1.85, 2.3], [3.1, 3.4, 3.2])
    pigment = rng.permutation([203, 112, 51])
    return Layout(seed, axes, distances, places, poses, room, pigment, rng.uniform(1.56, 1.93))


def centers(layout, state):
    check(state in STATES, "invalid post history")
    return np.stack([layout.places[j, "UVX".index(s)] for j, s in enumerate(state)])


def gap(points, unit, length):
    """Exact signed cylinder gap for full-height overlap and a straight sweep."""
    foot = np.clip(points @ unit, 0., length)
    return float(np.linalg.norm(points - foot[:, None]*unit, axis=1).min() - BODY - POST)


def truth(layout, state):
    post = centers(layout, state)
    check(np.linalg.norm(post[1]-post[0]) > 2*POST, "posts intersect")
    check(abs(post[:, 0]).min() > BODY + POST, "observed path touches a post")
    rows = []
    for j, unit in enumerate(layout.axes):
        along = post @ unit
        lateral = np.abs(post[:, 0]*unit[1] - post[:, 1]*unit[0])
        intersections = [a-math.sqrt((BODY+POST)**2-b*b)
                         for a, b in zip(along, lateral) if b < BODY+POST and a > 0]
        first = min(intersections) if intersections else None
        gaps = [gap(post, unit, length) for length in LENGTHS]
        states = ["BLOCK" if g < -EPS else "FREE" if g > EPS else "CONTACT" for g in gaps]
        # Independently computed ray entry and segment-distance labels must agree.
        check(all((first is not None and first < length) == (value == "BLOCK")
                  for length, value in zip(LENGTHS, states)), "entry/gap disagreement")
        cls = 1 if state[0] == "UV"[j] else 2 if state[1] == "UV"[j] else 3
        check(states == ["BLOCK" if k >= cls else "FREE" for k in range(3)],
              "invalid nesting, contact or nuisance collision")
        rows.append(dict(first_contact_m=first, gap_m=gaps, physical=states, target=cls))
    return rows


def pose_rays(pose):
    x = (np.arange(W) - K[0, 2]) / F
    a, b = pose[0, 0]*x + pose[0, 2], pose[1, 0]*x + pose[1, 2]
    z = ((K[1, 2] - np.arange(H)) / F)[:, None]
    return a, b, z


def background(layout):
    """All nine worlds share one room, surface materials and camera trajectory."""
    rng = np.random.default_rng([layout.seed, 42])
    tex = rng.uniform(-10, 10, (256, 256)) + rng.uniform(-14, 14, (8, 8)).repeat(32, 0).repeat(32, 1)
    tex[::32] -= 32
    tex[:, ::32] -= 32
    colors = np.array([[160, 172, 187], [213, 203, 180], [118, 97, 79], [224, 220, 210]])
    colors += rng.integers(-20, 21, size=(4, 3))
    frames = []
    rx, ry, ceiling = layout.room
    for pose in layout.poses:
        a, b, z = pose_rays(pose)
        y0 = pose[1, 3]
        sx = rx / abs(a)
        sy = (ry - np.sign(b)*y0) / abs(b)
        sz = np.where(z > 0., ceiling - 1., -1.) / z
        depth = np.minimum(np.minimum(sx, sy), sz)
        mat = np.where(depth == sx, 0, np.where(depth == sy, 1, np.where(z < 0., 2, 3)))
        x, y = a * depth, y0 + b * depth
        u = np.where(mat == 0, y, x)
        v = np.where(mat < 2, 1. + z * depth, y)
        tile = tex[np.floor(v*112).astype(int) % 256, np.floor(u*112).astype(int) % 256]
        frames.append(np.clip(colors[mat] + tile[..., None], 0, 255).astype(np.uint8))
    return np.stack(frames)


def render(layout, state, bg):
    post = centers(layout, state)
    rgb = bg.copy()
    counts = np.zeros((13, 2), dtype=np.int64)
    for i, pose in enumerate(layout.poses):
        a, b, z = pose_rays(pose)
        norm = a*a+b*b
        closest = np.full((H, W), np.inf)
        owners = np.full((H, W), -1, dtype=np.int8)
        for j, (x, y) in enumerate(post-pose[:2, 3]):
            dot = x*a + y*b
            delta = dot*dot - norm*(x*x+y*y-POST*POST)
            cols = np.flatnonzero((delta >= 0) & (dot > 0))
            if not len(cols):
                continue
            depth = (dot[cols] - np.sqrt(delta[cols])) / norm[cols]
            height = 1. + z * depth
            visible = (height >= 0) & (height <= layout.height) & (depth < closest[:, cols])
            # Flat end cap cannot be seen from an eye between floor and top.
            owners[:, cols] = np.where(visible, j, owners[:, cols])
            closest[:, cols] = np.where(visible, depth, closest[:, cols])
            shade = .50 + .50*np.sqrt(delta[cols]/norm[cols])/POST
            pixels = np.where((((height > .18) & (height < .23)) |
                               ((height > 1.23) & (height < 1.31)))[..., None],
                              np.array([235., 229., 205.]), layout.pigment * shade[:, None])
            rgb[i, :, :, :][:, cols] = np.where(visible[..., None], pixels, rgb[i][:, cols]).astype(np.uint8)
        counts[i] = [(owners == j).sum() for j in range(2)]
    check(not counts[[0, 12]].any() and np.array_equal(rgb[0], rgb[12]), "endpoint leak")
    check(np.all(counts[1:12].max(axis=0) > 500), "post lacks observable support")
    return rgb, counts
