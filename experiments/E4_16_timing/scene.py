"""E4.16. Same spatial excursion at different times in a moving scene.

History runs at 24 Hz and ends at t=0. Proposals start there, with linear
6 Hz segments, including waits. In the blind stress test the obstacle's
velocity jumps to zero immediately after t=0 with no observable cue.
"""
import numpy as np

from experiments.E4_02_history.scene import _intersect, _rays, _room
from experiments.E4_09_recheck.scene import _checked_gap


SEEDS = tuple(range(41601, 41613))
WORLDS = tuple(f'{i:04b}' for i in range(16)) + ('empty',)
X0 = .075  # Shift the entire room and both trajectories on the world grid.


def paths():
    result = {}
    for side, sign in (('left', -1), ('right', 1)):
        for when, peak in (('early', 1), ('late', 3)):
            p = np.zeros((5, 3))
            p[:, 2] = 1.
            p[:, 0] = X0
            p[peak, 0] += .18*sign
            result[f'{side}_{when}'] = p
    return result


def generate(seed, world):
    """Evaluator metadata. Bits select +X, tangency, fast, and abrupt stop."""
    if world not in WORLDS:
        raise ValueError('unknown world')
    y0 = float(np.random.default_rng(seed).uniform(.295, .305))
    poses = [[X0, float(y), 90.] for y in np.linspace(-1.20, 0., 13)]
    solids = [[] for _ in poses]
    velocity_y = 0.
    if world != 'empty':
        positive, tangent, fast, blind = map(int, world)
        x = X0+(1 if positive else -1)*(.42 if tangent else .39)
        sign = 1 if fast else -1
        for i, boxes in enumerate(solids):
            t = (i-12)/24
            y = y0-4*y0*t-sign*2*y0*t*(1+2*t)
            boxes.append([x-.04, y-.04, 0., x+.04, y+.04, 1.6])
        if not blind:
            velocity_y = -(4+2*sign)*y0
    return dict(seed=int(seed), world=world, y0=y0, velocity_y=velocity_y,
                poses=poses, solids=solids)


def render(meta):
    """Pixel-centred +Y rays. Sensor fields alone leave the simulator."""
    room = _room(meta['seed'], 'O')
    dx, dz, k = _rays(80, 60)
    frames = []
    if len(meta['poses']) != 13 or len(meta['solids']) != 13:
        raise ValueError('expected 13 frames')
    for tick, ((x, y, yaw), boxes) in enumerate(zip(meta['poses'], meta['solids'])):
        if x != X0 or yaw != 90. or len(boxes) > 1:
            raise ValueError('invalid camera or obstacle count')
        depth, _ = _intersect(room, y, dx, dz)
        rgb = np.full((60, 80, 3), 192, dtype=np.uint8)
        if boxes:
            xmin, ymin, zmin, xmax, ymax, zmax = boxes[0]
            # Neither dx nor dz has a zero at this even resolution.
            a, b = (xmin-x)/dx, (xmax-x)/dx
            c, d = (zmin-1.)/dz, (zmax-1.)/dz
            enter = np.maximum(np.maximum(np.minimum(a, b), np.minimum(c, d)), ymin-y)
            leave = np.minimum(np.minimum(np.maximum(a, b), np.maximum(c, d)), ymax-y)
            hit = (enter > 0.) & (enter <= leave) & (enter < depth)
            if tick == 12:
                # Check the continuous horizontal aperture as well as pixel centres.
                if hit.any() or min(abs(xmin-x), abs(xmax-x)) <= (ymax-y)*40/k[0, 0]:
                    raise ValueError('obstacle still in view')
            depth[hit] = enter[hit]
            rgb[hit] = 128
        valid = np.isfinite(depth) & (depth > 0.)
        if not valid.all():
            raise ValueError('invalid depth')
        pose = np.array([[1., 0., 0., x], [0., 0., -1., y],
                         [0., 1., 0., 1.], [0., 0., 0., 1.]])
        frames.append(dict(rgb=rgb, depth=depth, valid=valid, K=k.copy(), camera_to_world=pose))
    return frames


def _walls(room):
    """E4.02 room interior, including its rear limit Y=-2."""
    w, f, h = room.half_width, room.front, room.ceiling
    left, right = X0-w, X0+w
    return ((left-1, -2., 0., left, f, h), (right, -2., 0., right+1, f, h),
            (left, -3., 0., right, -2., h), (left, f, 0., right, f+1, h),
            (left, -2., -1., right, f, 0.), (left, -2., h, right, f, h+1))


def truth(meta, paths):
    """Cross-check exact and sampled continuous clearance in relative coordinates."""
    room = _walls(_room(meta['seed'], 'O'))
    eye = np.array([[x, y, 1.] for x, y, _ in meta['poses']])
    if eye.shape != (13, 3) or len(meta['solids']) != len(eye):
        raise ValueError('invalid prefix')
    # For both speed signs dy/dt is strictly negative throughout [-.5, 0].
    # The endpoint envelope therefore covers the entire curved prefix.
    initial, final = meta['solids'][0], meta['solids'][-1]
    envelope = [final[0][:3]+initial[0][3:]] if final else []
    if _checked_gap(eye, (*room, *envelope)) <= .001:
        raise ValueError('unsafe executed prefix')
    result = {}
    for cid, path in paths.items():
        path = np.asarray(path, dtype=float)
        if path.shape != (5, 3) or not np.array_equal(path[0], eye[-1]):
            raise ValueError('candidate shape or origin')
        gap = _checked_gap(path, room)
        if final:
            # Subtract the box translation at every knot, even during waits.
            # Both future motions are affine on each corresponding interval.
            relative = path.copy()
            relative[:, 1] -= meta['velocity_y']*(np.arange(5)/6)
            gap = min(gap, _checked_gap(relative, final))
        result[cid] = gap
    return result
