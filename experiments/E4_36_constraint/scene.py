"""Procedural development views for E4.36 D02. Only RGB leaves the renderer."""
from dataclasses import dataclass, replace

import numpy as np

from .observer import F, HEIGHT, WIDTH


CLASSES = ('wall', 'door', 'passage', 'rail')
SLOTS = ((24, -.04), (25, -.02), (26, 0.), (27, .02), (28, .04), (24, 0.))
POSES = (('minus', -.06), ('plus', .06))
CHANGES = ('same', 'edit')
STANDARD = ('same', 'appearance', 'edit', 'hidden_same', 'hidden_edit',
            'outside', 'flat', 'half')
POSE_GROUPS = tuple(tag + '_' + kind for tag, _ in POSES for kind in CHANGES)
GROUPS = (*STANDARD, *POSE_GROUPS, *('corrected_' + g for g in POSE_GROUPS), 'dynamic')
SCREEN = ((-.85, .50, .65), (.85, .52, 1.35))


@dataclass(frozen=True)
class View:
    seed: int
    state: int
    b: float = 0.
    new_texture: bool = False
    hidden: bool = False
    flat: bool = False
    half: bool = False


def requests(history):
    """For each observation return its label, render spec, and supplied b."""
    edit = replace(history, state=1 - history.state)
    yield 'same', history, 0.
    yield 'appearance', replace(history, new_texture=True), 0.
    yield 'edit', edit, 0.
    yield 'hidden_same', replace(history, hidden=True), 0.
    yield 'hidden_edit', replace(edit, hidden=True), 0.
    yield 'outside', replace(history, b=3.5), 3.5
    yield 'flat', replace(history, flat=True), 0.
    yield 'half', replace(edit, half=True), 0.
    for tag, b in POSES:
        for kind, item in zip(CHANGES, (history, edit), strict=True):
            name = tag + '_' + kind
            render = replace(item, b=b)
            yield name, render, 0.
            yield 'corrected_' + name, render, b
    if layout(history.seed)[0] == 'door':
        yield 'dynamic', edit, 0.


def layout(seed):
    if seed not in range(43601, 43625):
        raise ValueError('only D02 development seeds')
    k, i = divmod(seed - 43601, 6)
    return CLASSES[k], i


def boxes(view):
    family, slot = layout(view.seed)
    if view.state not in (0, 1):
        raise ValueError('invalid physical state')
    d, c = SLOTS[slot]
    y = 48. / (d + .5 * view.half)
    result = []

    def add(x0, x1, z0=0., z1=2., thickness=.06):
        result.append(((c + x0, y, z0), (c + x1, y + thickness, z1)))

    if family == 'wall':
        if not view.state:
            add(-.80, .80)
    elif family == 'door':
        if view.state:
            add(-1.2, -.44)
            add(.44, 1.2)
        else:
            add(-1.2, 1.2)
    elif family == 'passage':
        width = .32 if view.state else .16
        add(-1.2, -width, thickness=.40)
        add(width, 1.2, thickness=.40)
    elif family == 'rail':
        z0, z1 = (1.70, 1.78) if view.state else (1.38, 1.46)
        add(-.96, .96, z0, z1)
    if view.hidden:
        result.append(SCREEN)
    return tuple(result)


def render(eye_x, solids, texture):
    """Slab intersections. At equal entry times the first of x, y, z wins."""
    dx = (np.arange(WIDTH)[None, :] + .5 - 208.) / F
    dz = (120. - np.arange(HEIGHT)[:, None] - .5) / F
    depth = np.full((HEIGHT, WIDTH), 4.)
    axis = np.ones((HEIGHT, WIDTH), np.uint8)
    for lo, hi in solids:
        x0, x1 = (lo[0] - eye_x) / dx, (hi[0] - eye_x) / dx
        z0, z1 = (lo[2] - 1.) / dz, (hi[2] - 1.) / dz
        tx, tz = np.minimum(x0, x1), np.minimum(z0, z1)
        entry = np.maximum(np.maximum(tx, lo[1]), tz)
        exit_at = np.minimum(np.minimum(np.maximum(x0, x1), hi[1]), np.maximum(z0, z1))
        hit = (entry > 0.) & (entry <= exit_at) & (entry < depth)
        normal = np.where(entry == tx, 0, np.where(entry == lo[1], 1, 2))
        depth[hit] = entry[hit]
        axis[hit] = normal[hit]

    def cell(values):
        return np.floor(values.round(9) / .006).astype(np.int64) % 1024

    column = cell(np.where(axis == 0, depth, eye_x + dx * depth))
    row = cell(np.where(axis == 2, depth, 1. + dz * depth))
    return texture[row, column]


def triplet(view):
    solids = boxes(view)
    if view.flat:
        return tuple(np.full((HEIGHT, WIDTH, 3), 128, np.uint8) for _ in range(3))
    rng = np.random.default_rng(view.seed + 100000 * view.new_texture)
    texture = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    return tuple(render(view.b + offset, solids, texture) for offset in (-.225, 0., .225))
