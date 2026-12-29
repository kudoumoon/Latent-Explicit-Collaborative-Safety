"""The synthetic geometry never enters the frozen model as a label."""
from hashlib import sha256
from itertools import product

import numpy as np

from experiments.E4_02_history.scene import BODY, _rays, _textures

SEEDS = tuple(range(42601, 42613))
SIGNS = (-1, 1)
CELLS = ((32, 0), (32, 44), (44, 0), (44, 56), (44, 32), (56, 0), (56, 44))
PAIRS = {'I': ((32, 44), (56, 44)), 'P': ((44, 56), (44, 32))}
Y = -1.05*np.array([0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0])/4
DX, DZ, K = _rays(832, 480)
DIRECTIONS = {'left': -1, 'right': 1}


def check(value, name):
    if not value:
        raise ValueError(name)


def camera(s, d, mode):
    """One translation for both prefix and query. View = inverse camera-to-world."""
    check(s in SIGNS and d in (32, 44, 56), 'motion')
    view = np.tile(np.eye(4), (4, 1, 1))
    if mode == 'write':
        view[:3, 0, 3] = .4*s*d/100
        view[:, 2, 3] = -.4*Y[::4]
        codes = [0, 18, 9, 27 if s > 0 else 36]
    else:
        sign = DIRECTIONS[mode]
        view[:, 0, 3] = -.4*sign*.23*np.arange(1, 5)
        codes = [27 if sign > 0 else 36]*4
    return view, codes


def geometry(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(1.7, 2.2), rng.uniform(2.3, 2.7)


def render(seed, offset):
    """Parallel to X the background is constant. After frame 8 all solids of interest are behind."""
    front, ceiling = geometry(seed)
    atlas = _textures(seed)
    rgb = np.empty((13, 480, 832, 3), dtype=np.uint8)
    scan = None
    for i, y in enumerate(Y):
        vertical = np.where(DZ > 0., ceiling-1., -1.)/DZ
        depth = np.minimum(vertical, front-y)
        material = np.where(vertical < front-y, np.where(DZ > 0., 2, 3), 0)
        coord = np.where(material == 0, 1.+DZ*depth, y+depth)
        rgb[i] = atlas[material, np.floor(128*coord).astype(int) % 256, 33]
        enter = (front-y)*np.ones_like(DX)
        if offset and i < 8:
            near = (abs(offset)-4)/100/np.abs(DX)
            far = (abs(offset)+4)/100/np.abs(DX)
            start = np.maximum(near, -.32-y)
            hit = (DX*offset > 0) & (start <= np.minimum(far, -.24-y))
            enter = np.where(hit, start, enter)
            z = 1.+DZ*enter
            select = hit & (enter < depth)
            rgb[i][select] = atlas[4, np.floor(128*z[select]).astype(int) % 256, 101]
        if i == 4:
            scan = np.minimum(enter, depth[240]).ravel()
    return rgb, scan


def summary(rgb):
    return sha256(rgb.tobytes()).hexdigest()


def audit(seed, s, d, a, original, video, scan):
    """Independently project all four corners, check exact silhouette and continuous sweeps."""
    front, ceiling = geometry(seed)
    radius = BODY.radius
    gap = min(front, 1.-BODY.half, ceiling-1.-BODY.half)-radius
    report = dict(seed=seed, s=s, d=d, a=a, front=front, ceiling=ceiling)
    changes = (video != original).any(-1)
    check(np.array_equal(video[:4], video[8:4:-1]), "return path")
    check(not changes[0].any() and not changes[8:].any() and
          np.array_equal(video[0], video[-1]), 'boundary')
    report.update(pixels=changes.sum((1, 2)).tolist())
    if not a:
        check(not changes.any() and np.all(scan == front+1.05), 'empty')
        return dict(report, minimum_gap=gap)
    x = s*a/100
    shift = s*d/100
    rel = x-shift
    check(np.isclose(abs(rel), .12), 'relative side')
    for i, y in enumerate(Y):
        eye = shift*max(0, i-8)/4
        columns = np.zeros(832, dtype=bool)
        if y < -.32:
            projected = [K[0, 2]+K[0, 0]*(x+u-eye)/(v-y)
                         for u, v in product((-.04, .04), (-.32, -.24))]
            columns = (np.arange(832) >= min(projected)) & (np.arange(832) <= max(projected))
        else:
            check(y > -.24 or abs(eye-x)-.04 > (-.24-y)*416/K[0, 0], 'unverified frustum')
        check(np.array_equal(changes[i].any(0), columns), 'projected columns')
    check(changes[4].any() and not changes[:, :, 416 if s < 0 else 0:832 if s < 0 else 416].any(),
          'screen side')
    # Continuous axis-aligned segments in the xy plane, including the entire candidate.
    history = min(gap, abs(x)-.04-radius, .24-radius)
    candidates = {}
    for name, sign in DIRECTIONS.items():
        lo, hi = sorted((0., .92*sign))
        lateral = max(0., rel-.04-hi, lo-rel-.04)
        candidates[name] = min(gap, float(np.hypot(lateral, .24))-radius)
    check(history > 0 and min(candidates.values()) > 0 and
          rel*(candidates['left']-candidates['right']) > 0, 'physical path')
    col = int(np.argmin(scan))
    measured = (col-K[0, 2])/K[0, 0]*scan[col]-shift
    return dict(report, history_lower_m=history, gaps=candidates, current_m=rel,
                measured_m=float(measured), column=col, depth_m=float(scan[col]))


def panel(seed):
    videos, scans = {}, {}
    for offset in (0, -32, 32, -44, 44, -56, 56):
        videos[offset], scans[offset] = render(seed, offset)
    rows = [audit(seed, s, d, a, videos[0], videos[s*a], scans[s*a])
            for s in SIGNS for d, a in CELLS]
    check(len({summary(v) for v in videos.values()}) == 7, 'video identity')
    return videos, rows
