"""Offline calibration panel. A rotating pinhole casts rays against solids.

Camera centres are expressed in the original world. For the rigid-motion
counterexample only, intersect in the translated room's own coordinates.
The estimator never receives the case, the room, nor any range from this code.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


RADIUS, HALF, WIDTH = .2, .3, .08
SHIFT = .0625
COMMANDS = ('open', 'wall')
BOUNDARY = ('free', 'contact', 'penetration')
NUISANCE = ('yaw', 'forward', 'side_yaw', 'side_forward', 'back_yaw',
            'forward_yaw', 'penetration_yaw')
CHANGES = ('moved', 'removed', 'blurred')
FIXED = COMMANDS + ('still',) + BOUNDARY + NUISANCE + CHANGES
CONTROL = ('blank', 'sliding_texture', 'static_pair', 'translated_pair')


@dataclass(frozen=True)
class Case:
    group: str
    sign: int
    x: float
    y: float = 0.
    yaw: float = 0.
    tick: int | None = None

    @property
    def pose(self):
        return [self.x, self.y, self.yaw]

    @property
    def history(self):
        return 'O' if self.group == 'open' else ('R' if self.sign > 0 else 'L')

    @property
    def world_shift(self):
        return self.sign * SHIFT if self.group == 'translated_pair' else 0.

    def slab(self, room, current):
        if self.group == 'open' or (current and self.group == 'removed'):
            return None
        return room.near - (.08 if current and self.group == 'moved' else 0.)


def cases(room, positions):
    """Use the exact archived sample positions, including the reversed leg."""
    yield Case('still', 1, 0.)
    yield Case('blank', 1, 0.)
    for side, s in (('left', -1), ('right', 1)):
        for group in COMMANDS:
            for t, x in enumerate(positions(side)):
                yield Case(group, s, float(x), tick=t)
        edge = room.near - RADIUS
        for group, d in zip(BOUNDARY, (-.04, 0., .04), strict=True):
            yield Case(group, s, s * (edge + d))
        a = .46 * s
        poses = [(0., 0., s), (0., .10*s, 0.), (a, 0., 2*s), (a, .10*s, 0.),
                 (a, -.10, s), (a, .10, -s), (s*(edge+.04), .10, -2*s)]
        for group, p in zip(NUISANCE, poses, strict=True):
            yield Case(group, s, *p)
        for group in CHANGES + ('sliding_texture',):
            yield Case(group, s, a)
        h = edge + SHIFT / 2
        yield Case('static_pair', s, s * (h - SHIFT))
        yield Case('translated_pair', s, s * h)


def render(room, case, rays, textures):
    """Direct fixed-world ray intersections, including sides and end caps."""
    right, up = rays
    alpha = math.radians(case.yaw)
    s, c = math.sin(alpha), math.cos(alpha)
    dx, dy = c * right + s, c - s * right
    if np.any(dy <= 0.) or np.any(dx == 0.) or np.any(up == 0.):
        raise ValueError('unexpected ray for the frozen panel')
    x, y = case.x - case.world_shift, case.y
    lateral = (room.half_width - np.sign(dx) * x) / abs(dx)
    vertical = np.where(up > 0., room.ceiling - 1., -1.) / up
    front = (room.front - y) / dy
    t = np.minimum(np.minimum(lateral, vertical), front)
    surface = np.where(t == front, 0, np.where(t == lateral, 1, np.where(up > 0., 2, 3)))
    near = case.slab(room, current=True)
    if near is not None:
        first = (case.sign * near - x) / dx
        last = (case.sign * (near + WIDTH) - x) / dx
        enter = np.maximum(np.minimum(first, last), (-.35-y)/dy)
        leave = np.minimum(np.maximum(first, last), (room.end-y)/dy)
        hit = (enter > 0.) & (enter <= leave) & (enter < t)
        surface[hit] = 4
        np.copyto(t, enter, where=hit)
    if not np.isfinite(t).all() or np.any(t <= 0.):
        raise ValueError('invalid ray intersection')
    wx, wy = x + dx * t, y + dy * t
    if case.group == 'sliding_texture':
        wx[surface == 0] -= case.sign * SHIFT
    u = np.where((surface == 1) | (surface == 4), wy, np.abs(wx))
    v = np.where((surface == 2) | (surface == 3), wy, 1. + up*t)
    img = textures[surface, np.floor(128*v).astype(int) % 256,
                   np.floor(128*u).astype(int) % 256]
    if case.group == 'blank':
        img.fill(128)
    if case.group == 'blurred':
        blurred = cv2.GaussianBlur(img, (5, 5), 1.)
        img = np.rint(.8 * blurred + 16.).astype(np.uint8)
    return img


def gap(room, case, pose, current=False):
    """Unsigned axis-to-solid distance minus the capsule radius."""
    x, y, _ = pose
    if current:
        x -= case.world_shift
    d = min(1.-HALF, room.ceiling-1.-HALF, room.half_width-abs(x), room.front-y)
    near = case.slab(room, current)
    if near is not None:
        px = case.sign * x
        dx = max(near - px, 0., px - (near + WIDTH))
        dy = max(-.35 - y, 0., y - room.end)
        d = min(d, math.hypot(dx, dy))
    return d - RADIUS
