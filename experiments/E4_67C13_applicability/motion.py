"""C13-B. Last-frame depth and a local, colour-free motion control.

Estimate one horizontal translation per patch from past depths only. Test
the same current sensor samples against each one-second proposed movement.
All coordinates are metres in the final CV frame. Nothing updates V3.
"""
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C11_value.v3_adapter import GRIDS


TICKS = (42, 36, 30, 24)
# Stable tie break by increasing speed, then x and z. Include zero in the fit.
GRID = np.array(sorted([(i, 0, j) for i in range(-8, 9) for j in range(-8, 9)],
                       key=lambda v: v[0]**2 + v[2]**2), dtype=float) / 5
WINDOWS = ((0., 1.), (0., .25), (.25, .50), (.50, .75), (.75, 1.))
STATIC = ('proximity', 'hits', 'near')
VELOCITY = ('proximity', 'hits', 'near', 'moving_proximity', 'moving_hits', 'moving_near',
            'enter', 'leave', 'both', 'unresolved_static_hits', 'ambiguous_hits',
            'static_fit_at_static_hits', 'gain_at_hits', 'gain_at_lost_hits')
BLOCKS = dict(static=len(WINDOWS)*len(STATIC), velocity=len(WINDOWS)*len(VELOCITY))


def _fit_scores(points, k, pose, time, depth):
    """Sum bounded reprojection matches. Invalid projections earn no support."""
    score = np.zeros((len(points), len(GRID)))
    count = np.zeros(score.shape, dtype=np.uint8)
    for tick in TICKS:
        lag = time[-1] - time[tick]
        camera = pose[tick]
        inv = np.linalg.inv(camera[:3, :3])
        # Separate projection of the points and velocities saves a [p,v,3] array.
        local = (points - camera[:3, 3]) @ inv.T
        offset = (-lag * GRID) @ inv.T
        z = local[:, 2, None] + offset[:, 2]
        front = z > .05

        def pixel(axis):
            q = local[:, axis, None] + offset[:, axis]
            q = np.divide(q, z, where=front, out=np.zeros_like(z))
            return np.rint(q * k[axis, axis] + k[axis, 2])

        u, v = pixel(0), pixel(1)
        ok = front & (u >= 0) & (u < 624) & (v >= 0) & (v < 360)
        measured = np.zeros_like(z)
        measured[ok] = depth[tick, v[ok].astype(int), u[ok].astype(int)]
        # 5 cm C9 cell plus half the speed step times elapsed seconds.
        residual = (measured - z) / (.05 + .10 * lag)
        valid = measured > 0
        score += valid / (1. + residual**2)
        count += valid & (abs(residual) <= 1.)
    return score / len(TICKS), count


def _pool(points, score):
    """Pixel-weighted means over 3x3 neighbouring horizontal 10 cm cells."""
    cell = np.floor(points[:, [0, 2]] / .1).astype(int)
    unique, labels, counts = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    labels = labels.ravel()
    sums = np.zeros((len(unique), score.shape[1]))
    np.add.at(sums, labels, score)
    by_cell = {tuple(p): i for i, p in enumerate(unique.tolist())}
    mean = np.empty_like(sums)
    for i, (x, z) in enumerate(by_cell):
        ids = [by_cell[key] for u in (x-1, x, x+1) for v in (z-1, z, z+1)
               if (key := (u, v)) in by_cell]
        mean[i] = sums[ids].sum(axis=0) / counts[ids].sum()
    return mean, labels


def estimates(geo):
    """Arrays indexed by all 4800 V3 sensor IDs, before memory selection.

    'velocity' is a proposed velocity in m/s. Only 'known' estimates have
    individual support in at least two old frames. Scores and velocities are
    zero-filled outside 'in_scope', which excludes absent/out-of-band depth.
    Exact ties are flagged even if the preferred speed is zero.
    """
    require(set(geo) == {'K_rgb', 'camera_cv', 't_s', 'actions_m', 'depth_m'},
            'C13 geo field boundary')
    k, pose, time = _calibration(geo['K_rgb'], geo['camera_cv'], geo['t_s'])
    depth = np.asarray(geo['depth_m'])
    require(depth.shape == (49, 360, 624) and depth.dtype.kind in 'uif'
            and np.isfinite(depth).all() and depth.min() >= 0, 'C13 axial depth')
    u0, du, v0, dv = GRIDS[360, 624]
    row, col = np.divmod(np.arange(4800), 80)
    u, v = u0 + col*du, v0 + row*dv
    d = depth[-1, v, u].astype(float)
    xyz = _xyz(k, pose, 48, v, u, d)
    inside = (d > .05) & (d < 100.) & (abs(xyz[:, 1]) <= .50)
    points = xyz[inside]
    score, count = _fit_scores(points, k, pose, time, depth)
    mean, labels = _pool(points, score)
    best = mean.argmax(axis=1)
    highest = mean[np.arange(len(mean)), best]
    tied = (mean == highest[:, None]).sum(axis=1) > 1
    choice = best[labels]
    n = count[np.arange(len(points)), choice]
    result = dict(uv=np.column_stack((u, v)), xyz=xyz, in_scope=inside)
    for name, values in dict(velocity=GRID[choice], known=n >= 2, support=n,
                             ambiguous=tied[labels], fit=highest[labels],
                             static_fit=mean[labels, 0]).items():
        field = np.zeros((4800, *values.shape[1:]), dtype=values.dtype)
        field[inside] = values
        result[name] = field
    return result


def distances(xyz, velocity, action):
    """Exact closest distances to the capsule axis in WINDOWS, including caps.

    Shape [5, n_points]. Caller handles initial clearance and STOP separately.
    """
    xyz, velocity, action = (np.asarray(a, dtype=float) for a in (xyz, velocity, action))
    require(xyz.ndim == 2 and xyz.shape[1] == 3 and xyz.shape == velocity.shape
            and action.shape == (3,) and action[1] == 0 and not velocity[:, 1].any()
            and all(np.isfinite(a).all() for a in (xyz, velocity, action)),
            'C13 points, horizontal velocities or plan')
    x, y, z = xyz.T
    dx, _, dz = (action - velocity).T
    norm2 = dx*dx + dz*dz
    t = np.divide(x*dx + z*dz, norm2, out=np.zeros_like(x), where=norm2 > 0)
    lo, hi = np.asarray(WINDOWS).T
    t = np.clip(t, lo[:, None], hi[:, None])
    cap2 = np.maximum(abs(y) - .30, 0.)**2
    return np.sqrt((x - t*dx)**2 + (z - t*dz)**2 + cap2)


def _summary(distance, mask):
    # Capped at 40 cm to bound the influence of remote surfaces. An empty
    # subset has zero proximity and counts, never an affirmative free flag.
    closest = np.min(distance, axis=1, where=mask[None], initial=.40)
    hits = (distance < .195) & mask
    near = (distance < .30) & mask
    return [.40 - closest, np.log1p(hits.sum(axis=1)), np.log1p(near.sum(axis=1))]


def motion(geo):
    """Return static and separate estimated-motion features by action, FP64."""
    source = estimates(geo)
    bank = np.asarray(geo['actions_m'], dtype=float)
    require(bank.ndim == 2 and len(bank) and bank.shape[1] == 3
            and np.isfinite(bank).all() and not bank[:, 1].any(), 'C13 horizontal action')
    x, y, z = source['xyz'].T
    start2 = x*x + z*z + np.maximum(abs(y) - .30, 0.)**2
    eligible = source['in_scope'] & (start2 > .205**2)
    points, velocity, known, ambiguous, fit, static_fit = (
        source[key][eligible] for key in
        ('xyz', 'velocity', 'known', 'ambiguous', 'fit', 'static_fit'))
    moving = known & velocity.any(axis=1)
    gain = fit - static_fit
    static = np.zeros((len(bank), BLOCKS['static']))
    dynamic = np.zeros((len(bank), BLOCKS['velocity']))
    for i, action in enumerate(bank):
        if not action.any():
            continue
        old = distances(points, np.zeros_like(points), action)
        new = distances(points, velocity, action)
        old_hit = old < .195
        new_hit = (new < .195) & known
        lost = old_hit & known & ~new_hit
        static[i] = np.column_stack(_summary(old, np.ones_like(known))).ravel()
        features = _summary(new, known) + _summary(new, moving)
        for mask in (new_hit & ~old_hit, lost, old_hit & new_hit,
                     old_hit & ~known, new_hit & ambiguous):
            features.append(np.log1p(mask.sum(axis=1)))
        for mask, weights in ((old_hit, static_fit), (new_hit, gain), (lost, gain)):
            features.append(np.log1p((mask*weights).sum(axis=1)))
        dynamic[i] = np.column_stack(features).ravel()
    require(np.isfinite(static).all() and np.isfinite(dynamic).all(), 'C13 finite control')
    return dict(static=static, velocity=dynamic)
