"""E4.03 observed prefix. The public sensor returns RGB and axial depth only."""
from functools import lru_cache

import numpy as np

from experiments.E4_02_history import scene as room


_RADIUS = .10


@lru_cache(maxsize=1)
def _background(seed):
    frames = room.render(seed, 'O')
    frames.setflags(write=False)
    return frames


@lru_cache(maxsize=1)
def _field(seed):
    """Isotropic random waves at three spatial scales, fixed to the material."""
    rng = np.random.default_rng([seed, 403])
    waves = rng.normal(size=(3, 36))
    waves /= np.linalg.norm(waves, axis=0)
    waves *= np.repeat([6., 14., 29.], 12)
    phase = rng.uniform(0., 2*np.pi, waves.shape[1])
    amplitude = np.repeat([1., .65, .35], 12) / np.sqrt(6.)
    return waves, phase, amplitude


def _pigment(seed, normals):
    # Continuous 3D coordinates avoid a texture seam or a special spin axis.
    waves, phase, amplitude = _field(seed)
    value = np.sin(normals @ waves + phase) @ amplitude
    mix = .5 + .5*np.tanh(value)
    return np.rint([50., 32., 22.] + mix[:, None]*[188., 179., 133.]).astype(np.uint8)


def _hits(dx, dz, center):
    """Nearest intersections with rays (dx,1,dz) from the camera at the origin."""
    x, y, z = center
    # Conservative culling using distance to each ray plane through the eye.
    cols = np.flatnonzero((x - y*dx)**2 <= _RADIUS**2 * (1 + dx**2))
    rows = np.flatnonzero((z - y*dz)**2 <= _RADIUS**2 * (1 + dz**2))
    u, v = np.meshgrid(cols, rows)
    a, b = dx[0, u], dz[v, 0]
    norm2 = 1 + a*a + b*b
    projection = x*a + y + z*b
    discriminant = projection**2 - norm2*(center @ center - _RADIUS**2)
    valid = (discriminant >= 0.) & (projection > 0.)
    depth = (projection[valid] - np.sqrt(discriminant[valid])) / norm2[valid]
    return v[valid], u[valid], depth


def observation(seed: int, side: int, sign: int, tick: int):
    """A 24 Hz frame in world coordinates (+X right, +Y forward, +Z up)."""
    if side not in (-1, 1) or sign not in (-1, 1) or not 0 <= tick < len(room.Y):
        raise ValueError('expected side/sign ±1 and tick 0..12')
    t = tick / 24
    y = room.Y[tick]
    center = np.array([side*.60, .24 - y, .50 - 4.905*t*t])
    # All room surfaces are beyond 1.4 m. The ball is at most 1.04 m in axial depth.
    dx, dz, _ = room._rays(80, 60)
    depth, _ = room._intersect(room._room(seed, 'O'), y, dx, dz)
    v, u, d = _hits(dx, dz, center)
    depth[v, u] = d

    rgb = _background(seed)[tick].copy()
    dx, dz, _ = room._rays(832, 480)
    v, u, d = _hits(dx, dz, center)
    if d.size:
        points = np.column_stack((dx[0, u]*d, d, dz[v, 0]*d))
        normal = (points - center) / _RADIUS
        theta = sign * 19.25 * t
        c, s = np.cos(theta), np.sin(theta)
        # Row vectors: applying R_x(-theta) to each world normal recovers material coordinates.
        body = normal @ np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        rgb[v, u] = _pigment(seed, body)
    return rgb, depth
