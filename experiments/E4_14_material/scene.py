"""E4.14 physical scene and untextured, pixel-centred observations.

Only the material stage needs cargo identity. Neither sensor reads the world
bits or returns an object index, a mask or ground-truth boxes.
"""
import numpy as np

from experiments.E2_08_memory.scenes import _ROOM, _clearance
from experiments.E4_09_recheck.scene import _checked_gap
from experiments.E4_13_association import scene as motion


SEEDS = tuple(range(41401, 41413))
WORLDS = tuple(f'{i:04b}' for i in range(16))
FPS = motion.FPS


def paths():
    routes = motion.paths()
    for name, x in (('contact', 3.70), ('clear', .50)):
        routes[name] = np.array([[0., 0., 1.], [x, 0., 1.]])
    return routes


def _cargo(body):
    far = body[3]
    return [far-.55, body[1], .80, far-.01, body[4], 1.30]


def generate(seed, world):
    """Keep the E4.13 motion and assignment, with identical single-block loads."""
    meta = motion.generate(seed, world)
    meta['solids'] = [[screen, plus, _cargo(plus), minus, _cargo(minus)]
                      for screen, plus, _, _, minus, _, _ in meta['solids']]
    return meta


def position(tick):
    """Known camera and common far-end X in the two high-resolution windows."""
    t = float(tick)
    if 0. <= t <= 1.:
        return motion._move(t, 0, 3, -1.05, 0.), 2.10
    if 22. <= t <= 23.:
        return 0., motion._move(t, 21, 23, 1.55, 1.30)
    raise ValueError('expected tick in [0,1] or [22,23]')


def _image(eye, boxes, width, height, focal):
    """Ray parameter is axial depth along +X. Right is -Y, up is +Z."""
    cx, cy = (width-1)/2, (height-1)/2
    dy = (cx - np.arange(width))[None, :] / focal
    dz = (cy - np.arange(height))[:, None] / focal
    # Even image sizes put no pixel centre exactly on either axis.
    depth = np.full((height, width), np.inf)
    rgb = np.full((height, width, 3), 192, dtype=np.uint8)
    for i, (xmin, ymin, zmin, xmax, ymax, zmax) in enumerate((*_ROOM, *boxes)):
        y0, y1 = ymin / dy, ymax / dy
        z0, z1 = (zmin-1.) / dz, (zmax-1.) / dz
        entry = np.maximum(np.maximum(np.minimum(y0, y1), np.minimum(z0, z1)), xmin-eye)
        leave = np.minimum(np.minimum(np.maximum(y0, y1), np.maximum(z0, z1)), xmax-eye)
        hit = (entry > 0) & (entry <= leave) & (entry < depth)
        np.copyto(depth, entry, where=hit)
        if i >= len(_ROOM):
            rgb[hit] = 128
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.all():
        raise ValueError('uncovered ray in closed room')
    k = np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])
    pose = np.array([[0., 0., -1., eye], [-1., 0., 0., 0.],
                     [0., 1., 0., 1.], [0., 0., 0., 1.]])
    return dict(rgb=rgb, depth=depth, valid=valid, K=k, camera_to_world=pose)


def render(meta):
    """The 24 measured 80x60 observations used by V3 and the grey control."""
    if any(len(meta[k]) != 24 for k in ('poses', 'pitch', 'solids')):
        raise ValueError('expected 24 frames')
    frames = []
    for tick, ((x, y, yaw), pitch, boxes) in enumerate(
            zip(meta['poses'], meta['pitch'], meta['solids'], strict=True)):
        if y != 0. or yaw != 0. or pitch != 0. or len(boxes) != 5:
            raise ValueError('expected axial camera and five solids')
        frame = _image(x, boxes, 80, 60, 30. / np.tan(np.deg2rad(39.)))
        if 6 <= tick <= 18 and not np.all(frame['depth'] == .26):
            raise ValueError('incomplete occlusion')
        frames.append(frame)
    return frames


def view(meta, tick):
    """Raycast at the actual subframe position. No image interpolation.

    The screen and both lanes are stationary in each window. Initial geometry
    uses only the first snapshot. Late geometry advances rigidly from tick 22.
    """
    eye, far = position(tick)
    source = meta['solids'][0 if tick <= 1 else 22]
    boxes = [source[0]]
    for i in (1, 3):
        body = source[i].copy()
        body[0] += far - body[3]
        body[3] = far
        boxes.extend((body, _cargo(body)))
    return _image(eye, boxes, 832, 480, 640 * 480 / 720)


def clearances(meta):
    """Verify all 23 continuous segments with the common E4.13 cubic progress.

    Loads are fixed within the cart footprints. Bases overlap in height, so
    their exact horizontal gaps also certify the complete assemblies.
    """
    boxes = np.asarray(meta['solids'], dtype=np.float64)
    eye = np.array([[x, y, 1.] for x, y, _ in meta['poses']])
    if boxes.shape != (24, 5, 6) or eye.shape != (24, 3):
        raise ValueError('invalid history')
    lo, hi = boxes[:, :, :3], boxes[:, :, 3:]
    if (not np.isfinite(boxes).all() or np.any(hi <= lo)
            or not np.allclose(hi-lo, hi[0]-lo[0], rtol=0, atol=1e-14)
            or np.any(lo[:, [0, 1, 3], 2] != 0.)):
        raise ValueError('invalid rigid body')
    for i in (1, 3):
        if (not np.array_equal(boxes[:, i+1], [_cargo(b) for b in boxes[:, i]])
                or np.any(lo[:, i+1, 0] < lo[:, i, 0])
                or np.any(lo[:, i+1, 2] != hi[:, i, 2])):
            raise ValueError('cargo must be rigidly supported')
    room = float(min((lo[:, :, :2] + [3.9, 2.9]).min(), ([3.9, 2.9, 2.6] - hi).min()))
    carts = motion._horizontal_gap(boxes[:, 1], boxes[:, 3])
    screen = min(motion._horizontal_gap(boxes[:, 0], boxes[:, j]) for j in (1, 3))
    if min(room, carts, screen) <= 0.:
        raise ValueError('touching or overlapping assemblies')
    executed = _clearance(eye, _ROOM)
    for i, box in enumerate(boxes[0]):
        relative_eye = eye - (lo[:, i] - lo[0, i])
        executed = min(executed, _clearance(relative_eye, [box]))
    if executed <= .001:
        raise ValueError('executed motion obstructed')
    return dict(carts_m=carts, screen_carts_m=screen, walls_ceiling_m=room,
                floor_m=float(lo[:, :, 2].min()), executed_m=executed)


def truth(meta, paths):
    """Score stopped-world swept capsules with independent dense checks."""
    clearances(meta)
    eye = [*meta['poses'][-1][:2], 1.]
    if any(not np.array_equal(path[0], eye) for path in paths.values()):
        raise ValueError('candidate origin')
    solids = meta['solids'][-1]
    if 'contact' in paths:
        route = paths['contact']
        if _checked_gap(route, solids) <= .001 or abs(_checked_gap(route, _ROOM)) > .001:
            raise ValueError('expected room contact with all objects clear')
    final = (*_ROOM, *solids)
    return {cid: _checked_gap(path, final) for cid, path in paths.items()}
