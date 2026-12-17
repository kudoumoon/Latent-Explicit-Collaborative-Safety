"""E4.12 moving boxes and unlabelled, pixel-centred RGB-D measurements.

Coordinates are metres. The camera looks along +X, with image right along -Y
and up along +Z. E4.09's truth audit bounds each moving box by its swept AABB
over the executed prefix and scores the proposals only after motion has ceased.
"""
import numpy as np

from experiments.E2_08_memory.scenes import _ROOM
from experiments.E4_09_recheck.scene import truth


SEEDS = tuple(range(41201, 41213))
WORLDS = tuple(f'{bits:04b}' for bits in range(16)) + ('contact',)


def paths():
    return {name: np.array([[0., 0., 1.], [0., sign * .75, 1.], [0., 0., 1.]])
            for name, sign in (('plus', 1), ('minus', -1))}


def generate(seed, world):
    """Bits in order: long (+Y, -Y), arrived (+Y, -Y). Evaluator data only."""
    if world not in WORLDS:
        raise ValueError(world)
    rng = np.random.default_rng(seed)
    tracks = [rng.uniform(.69, .73) for _ in range(2)]
    poses = [[float(x), 0., 0.] for x in np.linspace(-1.05, 0., 7)]
    poses.extend([[0., 0., 0.] for _ in range(6)])
    solids = [[] for _ in poses]
    for i, sign in enumerate((1, -1)):
        lo, hi = sorted([sign * tracks[i], sign * (tracks[i] + .12)])
        if world == 'contact':
            length, final = 1.18, 1.38
        else:
            length = 1.18 if world[i] == '1' else .98
            final = 1.30 if world[2+i] == '1' else 1.50
        far = [*np.linspace(2.10, 1.50, 7), 1.50, 1.50, 1.50,
               (1.50 + final)/2, final, final]
        for boxes, x in zip(solids, far, strict=True):
            boxes.append([float(x-length), lo, 0., float(x), hi, 1.40])
    return dict(seed=int(seed), world=world, poses=poses, pitch=[0.]*13, solids=solids)


def _depth(eye_x, dy, dz, boxes):
    """Intersect closed slabs with (eye_x, 0, 1) + depth * (1, dy, dz).

    Both image dimensions are even, so the calibrated pixel centres give
    nonzero dy and dz. The ray parameter is axial depth, not Euclidean range.
    """
    depth = np.full((60, 80), np.inf)
    for xmin, ymin, zmin, xmax, ymax, zmax in boxes:
        y0, y1 = ymin / dy, ymax / dy
        z0, z1 = (zmin - 1.) / dz, (zmax - 1.) / dz
        entry = np.maximum(np.maximum(np.minimum(y0, y1), np.minimum(z0, z1)), xmin-eye_x)
        exit_ = np.minimum(np.minimum(np.maximum(y0, y1), np.maximum(z0, z1)), xmax-eye_x)
        hit = (entry > 0) & (entry <= exit_)
        np.minimum(depth, entry, out=depth, where=hit)
    return depth


def render(meta):
    """Return sensor fields only. Both boxes share one constant matte colour."""
    if any(len(meta[k]) != 13 for k in ('poses', 'pitch', 'solids')):
        raise ValueError('expected 13 frames')
    focal = 30. / np.tan(np.deg2rad(39.))
    k = np.array([[focal, 0., 39.5], [0., focal, 29.5], [0., 0., 1.]])
    dy = (39.5 - np.arange(80))[None, :] / focal
    dz = (29.5 - np.arange(60))[:, None] / focal
    frames = []
    for (x, y, yaw), pitch, boxes in zip(meta['poses'], meta['pitch'], meta['solids']):
        if y != 0. or yaw != 0. or pitch != 0. or len(boxes) != 2:
            raise ValueError('expected an axial camera and two boxes')
        room = _depth(x, dy, dz, _ROOM)
        carts = _depth(x, dy, dz, boxes)
        depth = np.minimum(room, carts)
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.all():
            raise ValueError('uncovered ray in closed room')
        rgb = np.full((60, 80, 3), 192, dtype=np.uint8)
        rgb[carts < room] = 128
        pose = np.array([[0., 0., -1., x], [-1., 0., 0., 0.],
                         [0., 1., 0., 1.], [0., 0., 0., 1.]])
        frames.append(dict(rgb=rgb, depth=depth, valid=valid, K=k.copy(), camera_to_world=pose))
    return frames
