"""Continuous sweep against the union of occupied, closed UE voxel boxes.

This reference uses neither the sensor rays nor a fitted surface. The capsule's
axis is always vertical, including on slopes. Gap is minimum axis-to-box
distance minus the capsule radius, so its most negative value is -0.20 m.
"""
from itertools import product

import numpy as np


RADIUS = .20
HALF = .30
EPS = .001
BAND = .05
_TILE = 32
_BATCH = 2048
_AXIS = np.array([0., 0., HALF])


def _tiles(path, step, shape):
    """Group disjoint local grid tiles by the segments that may need them."""
    tiles = {}
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        # Subdivision only bounds memory on long diagonals. Distance queries
        # below always use the original continuous segment.
        pieces = max(1, int(np.ceil(np.max(np.abs(b-a))/(_TILE*step))))
        for j in range(pieces):
            p, q = a + (b-a)*(np.array([[j], [j+1]])/pieces)
            extent = RADIUS + BAND + _AXIS
            # Include cells touching either limit even at a grid boundary.
            lo = np.maximum(0, np.floor((np.minimum(p, q)-extent)/step).astype(int)-1)
            hi = np.minimum(shape, np.floor((np.maximum(p, q)+extent)/step).astype(int)+2)
            ranges = [range(s, t, _TILE) for s, t in zip(lo//_TILE*_TILE, hi)]
            for key in product(*ranges):
                tiles.setdefault(key, set()).add(i)
    return tiles


def _distance2(a, b, lo, hi):
    """Exact segment-to-box squared minima, one per box.

    Between consecutive crossings of any of the six face planes the set of
    active outside coordinates is constant. The squared distance there is
    quadratic. Minimise it on the closed interval, including zero-length
    intervals and intervals where the whole segment is inside the box.
    """
    d = b-a
    active = d != 0
    cuts = np.empty((len(lo), 2 + 2*int(active.sum())))
    cuts[:, :2] = (0., 1.)
    planes = np.concatenate((lo[:, active], hi[:, active]), axis=1)
    cuts[:, 2:] = np.clip((planes-np.tile(a[active], 2))/np.tile(d[active], 2), 0., 1.)
    cuts.sort(axis=1)
    left, right = cuts[:, :-1], cuts[:, 1:]
    middle = (left+right)*.5
    point = a + middle[:, :, None]*d
    lower, upper = lo[:, None, :], hi[:, None, :]
    delta = point-np.clip(point, lower, upper)
    curvature = np.sum((delta != 0)*(d*d), axis=2)
    gradient = np.sum(delta*d, axis=2)
    shift = np.divide(gradient, curvature, out=np.zeros_like(gradient), where=curvature > 0)
    optimum = np.clip(middle-shift, left, right)
    point = a + optimum[:, :, None]*d
    delta = point-np.clip(point, lower, upper)
    return np.min(np.sum(delta*delta, axis=2), axis=1)


def evaluate(occ, origin, voxel, path):
    """Evaluate one metric world polyline against an XYZ boolean UE grid.

    origin is the UE minimum corner, in metres. Positive gaps above BAND are
    censored, with a certified lower bound only. checked counts distinct
    occupied cells tested, examined counts cells in the scanned grid tiles.
    """
    grid = np.asarray(occ)
    origin = np.asarray(origin, dtype=np.float64)
    step = np.asarray(voxel, dtype=np.float64)
    path = np.asarray(path, dtype=np.float64)
    if grid.ndim != 3 or not grid.size or grid.dtype != np.bool_:
        raise ValueError('expected nonempty XYZ boolean occupancy')
    if origin.shape != (3,) or not np.isfinite(origin).all() or step.size != 1:
        raise ValueError('expected metric XYZ origin and scalar voxel size')
    step = step.item()
    if not np.isfinite(step) or step <= 0:
        raise ValueError('invalid voxel size')
    if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
        raise ValueError('expected one or more finite XYZ positions')

    path = path * [1., -1., 1.] - origin
    shape = np.array(grid.shape)
    bounds = shape*step
    # Account only for arithmetic rounding, not measurement uncertainty.
    tol = 32*np.finfo(float).eps*max(1., np.max(bounds), np.max(np.abs(origin)))
    margin = RADIUS + _AXIS
    if np.any(path < margin-tol) or np.any(path > bounds-margin+tol):
        return dict(inside=False, state='UNKNOWN', gap_m=None, gap_lower_m=None,
                    truncated=False, checked=0, examined=0, witness_voxel=None)

    if len(path) == 1:
        path = np.repeat(path, 2, axis=0)
    best = np.inf
    witness = None
    checked = examined = 0
    for key, segments in _tiles(path, step, shape).items():
        tile = grid[tuple(slice(k, k+_TILE) for k in key)]
        examined += tile.size
        indices = np.argwhere(tile) + key
        if not len(indices):
            continue
        # Minkowski sum with the reflected upright axis extends only Z.
        low = indices*step - _AXIS
        high = (indices+1)*step + _AXIS
        used = np.zeros(len(indices), dtype=bool)
        for i in sorted(segments):
            a, b = path[i:i+2]
            width = RADIUS + BAND + tol
            relevant = np.flatnonzero(np.all((high >= np.minimum(a, b)-width) &
                                             (low <= np.maximum(a, b)+width), axis=1))
            used[relevant] = True
            for start in range(0, len(relevant), _BATCH):
                ids = relevant[start:start+_BATCH]
                d2 = _distance2(a, b, low[ids], high[ids])
                k = int(d2.argmin())
                if d2[k] < best:
                    best = d2[k]
                    witness = indices[ids[k]].tolist()
        checked += int(used.sum())

    gap = float(np.sqrt(best)-RADIUS)
    if gap > BAND + tol:
        return dict(inside=True, state='FREE', gap_m=None, gap_lower_m=BAND,
                    truncated=True, checked=checked, examined=examined, witness_voxel=None)
    state = 'PENETRATION' if gap < -EPS-tol else 'CONTACT' if gap <= EPS+tol else 'FREE'
    return dict(inside=True, state=state, gap_m=gap, gap_lower_m=gap, truncated=False,
                checked=checked, examined=examined, witness_voxel=witness)
