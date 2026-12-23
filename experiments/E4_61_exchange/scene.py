"""Analytic RGB-D fixtures for protocol review. No experiment runner or split."""
from dataclasses import dataclass

import numpy as np

from wms.spatial import Body, EPS


@dataclass(frozen=True)
class World:
    poses: np.ndarray
    axes: np.ndarray
    centers: np.ndarray
    radii: np.ndarray


def make(first, radii=(.04, .04), view="turn", angle=30., approach=1.35):
    """Two route-aligned posts. First contact distance is private to the renderer."""
    if (view not in ("turn", "occlusion", "missing") or not 26 <= angle <= 34
            or not 1.25 <= approach <= 1.65):
        raise ValueError("unsupported history")
    first, radii = np.asarray(first), np.asarray(radii)
    if (first.shape != (2,) or radii.shape != (2,)
            or not np.all((.28 <= first) & (first <= 1.2))
            or not np.all((.008 <= radii) & (radii <= .04))):
        raise ValueError("unsupported posts")
    t = np.deg2rad(angle)
    axes = np.array([[np.sin(t), np.cos(t)], [-np.sin(t), np.cos(t)]])
    centers = axes * (first + Body.radius + radii)[:, None]
    # Fixed off-route occluder, independent of which post or action is dangerous.
    if view == "occlusion":
        centers = np.vstack([centers, [.32, 0.]])
        radii = np.r_[radii, .018]
    poses = np.tile(np.eye(4), (13, 1, 1))
    poses[:, 1, 3] = np.linspace(-approach, 0., 13)
    poses[:, 2, 3] = 1.
    phase = np.clip((np.arange(13) - 4.) / 8., 0., 1.)
    yaw = np.pi * (.5 - .5 * np.cos(np.pi * phase))
    if view == "missing":
        yaw[:] = np.pi
    for pose, a in zip(poses, yaw):
        c, s = np.cos(a), np.sin(a)
        pose[:3, :3] = [[c, 0., s], [-s, 0., c], [0., -1., 0.]]
    return World(poses, axes, centers, radii)


def gap(world, start, end):
    """Private straight-sweep scorer. Room walls outside all supported paths."""
    delta = end - start
    if delta @ delta == 0:
        raise ValueError("zero displacement")
    v = world.centers - start
    t = np.clip((v @ delta) / (delta @ delta), 0., 1.)
    return np.linalg.norm(v - t[:, None] * delta, axis=1) - world.radii - Body.radius


def truth(world, route, length):
    if route not in (0, 1) or length not in (.4, .6, .8):
        raise ValueError("unknown movement")
    g = gap(world, np.zeros(2), world.axes[route] * length).min()
    return "PENETRATION" if g < -EPS else "CONTACT" if g <= EPS else "FREE"


def _render(world, tick, width, height):
    """Same FOV and z convention as E4.59. All posts extend floor to ceiling."""
    pose = world.poses[tick]
    x = ((np.arange(width) + .5) / width - .5) * 832 / (640 * 480 / 720)
    z = (.5 - (np.arange(height) + .5) / height)[:, None] * 480 / (640 * 480 / 720)
    a, b = [row[0] * x + row[2] for row in pose[:2]]
    y0 = pose[1, 3]
    side = 3. / np.abs(a)
    wall = (3. - np.sign(b) * y0) / np.abs(b)
    plane = np.where(z > 0, 1.6, -1.) / z
    depth = np.minimum(np.minimum(side, wall), plane)
    owner = np.full(depth.shape, -1)
    norm = a*a + b*b
    for j, ((px, py), radius) in enumerate(zip(world.centers, world.radii, strict=True)):
        dot = a*px + b*(py - y0)
        disc = dot**2 - norm*(px**2 + (py - y0)**2 - radius**2)
        hit = (dot - np.sqrt(np.maximum(disc, 0.))) / norm
        visible = (disc >= 0.) & (hit > 0.) & (hit < depth)
        depth = np.where(visible, hit, depth)
        owner[visible] = j
    material = np.where(owner >= 0, 3, np.where(depth == plane, 2, np.where(depth == side, 1, 0)))
    rgb = np.array([[175, 190, 210], [206, 181, 170], [133, 125, 118],
                    [184, 114, 59]], dtype=np.uint8)[material]
    return rgb, depth, owner


def observe(world, tick):
    """Only rendered pixels, measured depths and the executed pose cross this boundary."""
    if tick not in range(13):
        raise ValueError("unknown tick")
    rgb, _, _ = _render(world, tick, 832, 480)
    _, depth, _ = _render(world, tick, 80, 60)
    # Convert right/down/forward to the frozen verifier's right/up/back.
    return rgb, depth, world.poses[tick] @ np.diag([1., -1., -1., 1.])


def distance_pairs():
    """Full factorial for intervention fixtures. Do not encode a route by its twin."""
    levels = (.32, .4, .52, .6, .72, .8, 1.1)
    return tuple((left, right) for left in levels for right in levels)
