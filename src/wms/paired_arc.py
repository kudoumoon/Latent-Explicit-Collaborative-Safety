"""Recover a two-return arc only under the C6 separated, persistent post contract."""
import numpy as np

from .track_certificate import Disk, ERROR, GUARD, fit, require


def chord(pair, anchor, camera):
    """The two intersections must be front-facing. Anchor supplies radius only."""
    require(pair.shape == (2, 2) and np.isfinite(pair).all(), 'arc shape')
    mid = pair.mean(0)
    vec = pair[1]-pair[0]
    length = np.linalg.norm(vec)
    if length <= 2*ERROR+GUARD:
        return None
    radius = anchor.radius
    err = anchor.error+ERROR+GUARD
    lo, hi = radius-err, radius+err
    if lo <= length/2+ERROR or radius > .04+err or radius < .008-err:
        return None
    normal = np.array([-vec[1], vec[0]])/length
    direction_error = 4*ERROR/(length-2*ERROR)+GUARD
    sight = camera-mid
    sign = normal@sight
    if abs(sign) <= np.linalg.norm(sight)*direction_error+ERROR+GUARD:
        return None
    # For both visible ends (P-C).(camera-P) >= 0. Summing the two
    # inequalities puts the camera strictly opposite C across this chord.
    low = np.sqrt(lo**2-(length/2+ERROR)**2)
    high = np.sqrt(hi**2-(length/2-ERROR)**2)
    center = mid-np.sign(sign)*normal*((high+low)/2)
    width = ERROR+(high-low)/2+high*direction_error+GUARD
    if width >= .008:
        return None
    return Disk(center, radius, float(max(width, err)))


def clusters(points, camera):
    near = points[np.linalg.norm(points-camera, axis=1) < 2.]
    while len(near):
        take = np.linalg.norm(near-near[0], axis=1) < .1
        group = near[take]
        yield group, fit(group)
        near = near[~take]


def paired(past, now, camera, t):
    """One-way radius transfer. Two incomplete clusters cannot certify each other."""
    require(0 < t <= .625, 'pairing horizon')
    left, right = [list(clusters(frame, camera)) for frame in (past, now)]

    def recover(a, b):
        found = [disk for _, disk in a if disk is not None]
        for group, disk in a:
            if len(group) != 2:
                continue
            # Same post: <= 2 Rmax + V t + 2 e. Different: >= .25 - V t - 2 e.
            matches = [p for other, p in b if p is not None and
                       np.linalg.norm(group[0]-other[0]) < .16]
            if len(matches) == 1:
                candidate = chord(group, matches[0], camera)
                if candidate is not None:
                    found.append(candidate)
        return found

    return recover(left, right), recover(right, left)
