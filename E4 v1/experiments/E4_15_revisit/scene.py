"""Static E4.02 rooms with independent left and right slabs and safe revisits."""
import numpy as np

from experiments.E4_02_history import scene as base


SEEDS = tuple(range(41501, 41513))
WORLDS = ('O', 'L', 'R', 'B')
SIDES = ('left', 'right')
_SIGN = {'left': -1, 'right': 1}
_SLABS = {'O': (), 'L': (-1,), 'R': (1,), 'B': (-1, 1)}
_EXCURSION = .46


def positions(side):
    """World X at ticks 0..16. Use exact keyframes and reverse the same samples."""
    if side not in SIDES:
        raise ValueError('unknown revisit direction')
    out = _EXCURSION * np.sin(np.pi * np.arange(9) / 16)**2
    out[[0, 4, 8]] = [0., .23, _EXCURSION]
    return _SIGN[side] * np.concatenate((out, out[-2::-1]))


def geometry(seed):
    """Offline continuous clearances. Each outbound leg covers an X interval."""
    room = base._room(seed, 'O')
    gaps = {}
    for world, slabs in _SLABS.items():
        gaps[world] = {}
        for side, sign in _SIGN.items():
            # All slabs contain Y=0 and span the capsule's full axis. The
            # closest point is at the excursion peak or the common origin.
            distance = min(1. - base.BODY.half, room.ceiling - 1. - base.BODY.half,
                           room.front, room.half_width - _EXCURSION)
            for slab in slabs:
                distance = min(distance, room.near - (_EXCURSION if sign == slab else 0.))
            gaps[world][side] = float(distance - base.BODY.radius)
    minimum = min(min(values.values()) for values in gaps.values())
    if minimum <= base.EPS:
        raise ValueError('unsafe revisit')
    return dict(near_x=room.near, start_y=-.35, far_y=room.end, slab_width=base.WALL_WIDTH,
                half_width=room.half_width, front=room.front, ceiling=room.ceiling,
                radius=base.BODY.radius, half=base.BODY.half, excursion_m=_EXCURSION,
                gap_m=minimum, gaps_m=gaps)


def history(seed, world):
    """Thirteen observed frames only. Historical cameras are exactly at X=0."""
    if world not in WORLDS:
        raise ValueError('unknown room')
    if world != 'B':
        return base.render(seed, world)
    # A left-going ray cannot intersect a right slab or vice versa. All
    # materials are unlit, so each half retains its single-slab appearance.
    video = base.render(seed, 'L')
    video[:, :, 416:] = base.render(seed, 'R')[:, :, 416:]
    return video


def _frame(room, slabs, x, dx, dz, textures):
    # Ray (x, 0, 1) + t*(dx, 1, dz). Pixel centres have nonzero dx and dz.
    side = (room.half_width - np.sign(dx)*x) / np.abs(dx)
    vertical = np.where(dz > 0., room.ceiling - 1., -1.) / dz
    depth = np.minimum(np.minimum(side, vertical), room.front)
    material = np.where(depth == room.front, 0,
                        np.where(depth == side, 1, np.where(dz > 0., 2, 3)))
    visible = set()
    for sign in slabs:
        # Slabs span floor to ceiling. The existing depth handles the Z clip.
        a = (sign*room.near - x) / dx
        b = (sign*(room.near + base.WALL_WIDTH) - x) / dx
        entry = np.maximum(np.minimum(a, b), -.35)
        exit_ = np.minimum(np.maximum(a, b), room.end)
        hit = (entry > 0.) & (entry <= exit_) & (entry < depth)
        if hit.any():
            visible.add(sign)
            np.copyto(depth, entry, where=hit)
            material[hit] = 4

    # E4.02 maps textures in world coordinates; a translating camera must
    # not translate the floor, ceiling or front-wall texture along with it.
    u = np.where((material == 1) | (material == 4), depth, np.abs(x + dx*depth))
    v = np.where((material == 2) | (material == 3), depth, 1. + dz*depth)
    iu = np.floor(128*u).astype(np.int32) % 256
    iv = np.floor(128*v).astype(np.int32) % 256
    return textures[material, iv, iu], visible


def future(seed, world, side):
    """Current image and 16 physical reference images. Never pass these to HY."""
    if world not in WORLDS:
        raise ValueError('unknown room')
    xs = positions(side)
    geometry(seed)
    room = base._room(seed, 'O')
    dx, dz, _ = base._rays(832, 480)
    textures = base._textures(seed)
    sign, slabs = _SIGN[side], _SLABS[world]
    video = np.empty((17, 480, 832, 3), dtype=np.uint8)
    for tick, x in enumerate(xs[:9]):
        frame, visible = _frame(room, slabs, x, dx, dz, textures)
        if (-sign in visible or (tick == 0 and visible)
                or (tick == 8 and (sign in visible) != (sign in slabs))):
            raise ValueError('unexpected wall visibility')
        video[tick] = frame
        if tick < 8:
            video[16-tick] = frame
    return video
