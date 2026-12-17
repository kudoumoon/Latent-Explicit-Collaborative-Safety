"""E4.13 two rigid carts behind a moving screen. Only render() returns observations."""
import numpy as np

from experiments.E2_08_memory.scenes import _ROOM, _clearance
from experiments.E4_09_recheck.scene import _checked_gap
from experiments.E4_12_extent.scene import _depth, paths


SEEDS = tuple(range(41301, 41313))
WORLDS = tuple(f'{bits:04b}' for bits in range(16))
FPS = 2
_N = 24
_LOADS = {'A': ((.01, .12), (.19, .30)), 'B': ((.01, .12), (.43, .54))}


def _move(tick, start, stop, a, b):
    """Shared cubic progress on each segment, with exact endpoint coordinates."""
    if tick <= start:
        return a
    if tick >= stop:
        return b
    u = (tick-start)/(stop-start)
    return a + (b-a) * u*u*(3-2*u)


def generate(seed, world):
    """Bits: long starts +Y, load A starts +Y, exchange, identical loads.

    Solids are ordered by initial identity: screen, then the initially positive
    cart and its two loads, then the initially negative cart and its loads.
    """
    if world not in WORLDS:
        raise ValueError(world)
    long_plus, a_plus, exchange, identical = (bit == '1' for bit in world)
    inner = float(np.random.default_rng(seed).uniform(.69, .73))
    direction = 1 if seed % 2 == 0 else -1
    poses, solids, targets = [], [], {}
    for tick in range(_N):
        poses.append([_move(tick, 0, 3, -1.05, 0.), 0., 0.])
        center = direction * (_move(tick, 3, 6, -1.4, 0.) if tick <= 6
                              else _move(tick, 18, 21, 0., 1.4))
        boxes = [[.26, center-.40, 0., .32, center+.40, 1.55]]
        for side in (1, -1):
            length = 1.18 if (side == 1) == long_plus else .98
            cargo = 'A' if identical or (side == 1) == a_plus else 'B'
            split = 3.10 if side == direction else 1.55
            if tick <= 9:
                far = _move(tick, 6, 9, 2.10, split)
            elif tick <= 18:
                far = _move(tick, 14, 18, split, 1.55)
            else:
                far = _move(tick, 21, 23, 1.55, 1.30)
            end_side = -side if exchange else side
            y = _move(tick, 9, 14, side, end_side) * (inner+.06)
            lo, hi = y-.06, y+.06
            boxes.append([far-length, lo, 0., far, hi, .80])
            for near_offset, far_offset in _LOADS[cargo]:
                boxes.append([far-far_offset, lo, .80, far-near_offset, hi, 1.10])
            if tick == _N-1:
                key = 'plus' if end_side == 1 else 'minus'
                targets[key] = dict(length=length, cargo=cargo)
        solids.append(boxes)
    return dict(seed=int(seed), world=world, poses=poses, pitch=[0.]*_N,
                solids=solids, targets=targets)


def render(meta):
    """E4.12 calibrated rays. The screen, both carts and all loads share one grey."""
    if any(len(meta[k]) != _N for k in ('poses', 'pitch', 'solids')):
        raise ValueError('expected 24 frames')
    focal = 30. / np.tan(np.deg2rad(39.))
    k = np.array([[focal, 0., 39.5], [0., focal, 29.5], [0., 0., 1.]])
    dy = (39.5 - np.arange(80))[None, :] / focal
    dz = (29.5 - np.arange(60))[:, None] / focal
    frames = []
    for tick, ((x, y, yaw), pitch, boxes) in enumerate(
            zip(meta['poses'], meta['pitch'], meta['solids'], strict=True)):
        if y != 0. or yaw != 0. or pitch != 0. or len(boxes) != 7:
            raise ValueError('expected an axial camera and seven boxes')
        room = _depth(x, dy, dz, _ROOM)
        objects = _depth(x, dy, dz, boxes)
        depth = np.minimum(room, objects)
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.all():
            raise ValueError('uncovered ray in closed room')
        if 6 <= tick <= 18 and not np.all(depth == .26):
            raise ValueError('screen does not cover the image')
        rgb = np.full((60, 80, 3), 192, dtype=np.uint8)
        rgb[objects < room] = 128
        pose = np.array([[0., 0., -1., x], [-1., 0., 0., 0.],
                         [0., 1., 0., 1.], [0., 0., 0., 1.]])
        frames.append(dict(rgb=rgb, depth=depth, valid=valid, K=k.copy(), camera_to_world=pose))
    return frames


def _horizontal_gap(first, second):
    """Exact pair distance for upright boxes with overlapping Z intervals.

    On each segment relative motion changes at most one coordinate. Therefore
    the union of relative AABBs is exactly their endpoint bounding box.
    """
    lo = first[:, :2] - second[:, 3:5]
    hi = first[:, 3:5] - second[:, :2]
    if np.any((np.diff(lo, axis=0) != 0).sum(axis=1) > 1):
        raise ValueError('expected single-axis relative motion')
    lower = np.minimum(lo[:-1], lo[1:])
    upper = np.maximum(hi[:-1], hi[1:])
    separation = np.maximum(np.maximum(lower, -upper), 0.)
    return float(np.linalg.norm(separation, axis=1).min())


def clearances(meta):
    """Prove non-overlap and check the camera in each moving object's frame.

    All coordinates are affine in the same monotone cubic progress within a
    segment. A fixed separating face at both ends separates that whole interval.
    Coplanar support faces may touch. No intermediate pose sampling is needed.
    """
    boxes = np.asarray(meta['solids'], dtype=np.float64)
    eye = np.array([[x, y, 1.] for x, y, _ in meta['poses']])
    if boxes.shape != (_N, 7, 6) or eye.shape != (_N, 3):
        raise ValueError('invalid history')
    lo, hi = boxes[:, :, :3], boxes[:, :, 3:]
    if (not np.isfinite(boxes).all() or np.any(hi <= lo)
            or not np.allclose(hi-lo, hi[0]-lo[0], rtol=0, atol=1e-14)):
        raise ValueError('invalid or deforming solid')
    if np.any(lo[:, [0, 1, 4], 2] != 0.):
        raise ValueError('screen and carts must stand on the floor')
    room = float(min((lo[:, :, :2] + [3.9, 2.9]).min(),
                     ([3.9, 2.9, 2.6] - hi).min()))
    if room <= 0. or np.any(lo[:, :, 2] < 0.):
        raise ValueError('solid outside room')
    i, j = np.triu_indices(boxes.shape[1], 1)
    separated = np.concatenate((hi[:, i] <= lo[:, j], hi[:, j] <= lo[:, i]), axis=2)
    if not (separated[:-1] & separated[1:]).any(axis=2).all():
        raise ValueError('no continuous separating face')
    for base in (1, 4):
        for load in (base+1, base+2):
            relative = lo[:, load] - lo[:, base]
            if (np.any(lo[:, load, 2] != hi[:, base, 2])
                    or np.any(lo[:, load, :2] < lo[:, base, :2])
                    or np.any(hi[:, load, :2] > hi[:, base, :2])
                    or not np.allclose(relative, relative[0], rtol=0, atol=1e-14)):
                raise ValueError('load not rigidly supported')
    executed = _clearance(eye, _ROOM)
    # In each rigid frame the relative camera trajectory covers the full
    # segment between recorded poses under the shared progress variable.
    for index, box in enumerate(boxes[0]):
        relative_eye = eye - (lo[:, index] - lo[0, index])
        executed = min(executed, _clearance(relative_eye, [box]))
    if executed <= .001:
        raise ValueError('executed motion obstructed')
    # Loads lie inside the cart footprint. All three bases overlap in Z.
    carts = _horizontal_gap(boxes[:, 1], boxes[:, 4])
    screen = min(_horizontal_gap(boxes[:, 0], boxes[:, j]) for j in (1, 4))
    if min(carts, screen) <= 0.:
        raise ValueError('touching assemblies')
    return dict(carts_m=carts, screen_carts_m=screen, walls_ceiling_m=room,
                floor_m=float(lo[:, :, 2].min()), executed_m=executed)


def truth(meta, paths):
    """Audit the prefix, then check exact and dense gaps with all solids stopped."""
    clearances(meta)
    eye = [*meta['poses'][-1][:2], 1.]
    if any(not np.array_equal(path[0], eye) for path in paths.values()):
        raise ValueError('candidate origin')
    final = (*_ROOM, *meta['solids'][-1])
    return {cid: _checked_gap(path, final) for cid, path in paths.items()}
