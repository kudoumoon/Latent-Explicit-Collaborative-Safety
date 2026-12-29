"""Independent evaluation, run only after all RGB measurements are sealed."""
from math import ceil, dist, hypot

import numpy as np

from .observer import F, HEIGHT, MANY, NONE, WIDTH
from .scene import SCREEN


def gap(solids, s):
    """Continuous swept-axis rectangles vs. solids and the y=4 plane."""
    x0, x1 = sorted((0., s))
    sweeps = (((x0, 1., .7), (x1, 1., 1.3)), ((s, 1., .7), (s, 2.7, 1.3)))
    distance = 4. - 2.7
    for start, end in sweeps:
        for lower, upper in solids:
            sep = [max(a - h, l - b, 0.) for a, b, l, h in
                   zip(start, end, lower, upper, strict=True)]
            distance = min(distance, hypot(*sep))
    return distance - .2


def sampled_gap(solids, s):
    x = np.linspace(0., s, ceil(abs(s) / .0005) + 1)
    y = np.linspace(1., 2.7, ceil(1.7 / .0005) + 1)
    px, py = np.r_[x, np.full_like(y, s)], np.r_[np.ones_like(x), y]
    d2 = (4. - py) ** 2
    for lower, upper in solids:
        dx = px - np.clip(px, lower[0], upper[0])
        dy = py - np.clip(py, lower[1], upper[1])
        z = np.clip(1., lower[2], upper[2])
        dz = z - np.clip(z, .7, 1.3)
        d2 = np.minimum(d2, dx * dx + dy * dy + dz * dz)
    return float(np.sqrt(d2.min()) - .2)


def physical(solids, s):
    exact, sampled = gap(solids, s), sampled_gap(solids, s)
    if not -1.e-12 <= sampled - exact <= .000251:
        raise ValueError(f'sweep disagreement at {s}: {exact}, {sampled}')
    return dict(label='P' if exact < -.001 else 'F' if exact > .001 else 'C',
                gap=exact, sampled_gap=sampled)


def first_hits(solids, b):
    """Intersect individual finite faces, without using the renderer's slab routine."""
    i, j = np.indices((HEIGHT, WIDTH))
    rays = ((j - 207.5) / F, np.ones_like(i, dtype=float), (119.5 - i) / F)
    camera = (b, 0., 1.)
    depth = np.full((HEIGHT, WIDTH), 4.)
    kind = np.zeros_like(i, dtype=np.uint8)
    for solid in solids:
        lo, hi = solid
        for axis in range(3):
            for face in solid:
                t = (face[axis] - camera[axis]) / rays[axis]
                valid = (t > 0.) & (t < depth)
                for k in range(3):
                    if k != axis:
                        point = camera[k] + rays[k] * t
                        valid &= (lo[k] <= point) & (point <= hi[k])
                depth[valid] = t[valid]
                kind[valid] = 2 if solid == SCREEN else 1
    return depth, kind


def distance_to_axis(point, s):
    x, y, z = point
    z0 = max(.7, min(z, 1.3))
    first = (max(min(s, 0.), min(x, max(s, 0.))), 1., z0)
    second = (s, max(1., min(y, 2.7)), z0)
    return min(dist(point, first), dist(point, second))


def rectangle(s, camera):
    """Project eight bounding vertices and select pixel centres independently."""
    coords = [(208. + F * (x - camera) / y, 120. - F * (z - 1.) / y)
              for x in (s - .217, s + .217)
              for y in (1.68, 2.) for z in (.483, 1.517)]
    us, vs = zip(*coords)
    u, v = np.arange(WIDTH) + .5, np.arange(HEIGHT) + .5
    cols = (u >= min(us)) & (u <= max(us))
    rows = (v >= min(vs)) & (v <= max(vs))
    return np.ix_(rows, cols)


def depth_summary(hits, qmap, region):
    depth, kind = (item[region] for item in hits)
    qs = qmap[region]
    valid = (qs != NONE) & (qs != MANY)
    q, y = qs[valid].astype(float), depth[valid]
    miss = (y < 48 / (q + .5) - 1.e-9) | (y > 48 / (q - .5) + 1.e-9)
    error = np.abs(y - 48 / q)
    return dict(pixels=depth.size, background=int((kind == 0).sum()),
                target=int((kind == 1).sum()), foreground=int((kind == 2).sum()),
                valid=len(q), missed_interval=int(miss.sum()),
                missed_rate=float(miss.mean()) if len(q) else None,
                median_error=float(np.median(error)) if len(q) else None,
                p95_error=float(np.percentile(error, 95)) if len(q) else None)


def audit_witness(depth, p, s, actual_b, supplied_b):
    i, j, q = p['i'], p['j'], p['q']
    y = float(depth[i, j])
    lower, upper = 48 / (q + .5), 48 / (q - .5)
    dx, dz = (j - 207.5) / F, (119.5 - i) / F
    point = (actual_b + y * dx, y, 1. + y * dz)
    estimate = (supplied_b + 48 / q * dx, 48 / q, 1. + 48 / q * dz)
    real = distance_to_axis(point, s)
    estimated = distance_to_axis(estimate, s)
    return dict(true_depth=y, true_point=point,
                true_depth_in_interval=lower - 1.e-9 <= y <= upper + 1.e-9,
                true_axis_distance=real, estimated_axis_distance=estimated,
                distance_error=estimated - real, point_error=dist(point, estimate),
                actual_penetration=real < .199)


def verify(result, qmap, hits, actual_b, supplied_b):
    s = result['s']
    truth_window = rectangle(s, actual_b)
    data = depth_summary(hits, qmap, truth_window)
    data['evidence_ok'] = True
    depth = hits[0]
    if result['witness']:
        witness = audit_witness(depth, result['witness'], s, actual_b, supplied_b)
        data['witness'] = witness
        data['evidence_ok'] &= witness['actual_penetration']
    if result['free']:
        # Audit the actual rays used for the decision, even if the assumed b is wrong.
        rays = depth[rectangle(s, supplied_b)]
        if rays.size == 0 or rays.size != result['pixels']:
            raise ValueError('free footprint disagreement')
        failures = int((rays <= 2.901).sum())
        data['far'] = dict(pixels=rays.size, min_y=float(rays.min()), failed=failures)
        data['evidence_ok'] &= failures == 0
    return data
