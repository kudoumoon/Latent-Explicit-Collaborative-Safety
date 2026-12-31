"""M25 geometry-only cues for straight Movement proposals in the query camera frame.

Historical points are held fixed for comparison. Local continuations and sampled
ray comparisons are hypotheses. None of these features authorizes a movement.
"""
import numpy as np


RADIUS = .20
HALF_AXIS = .30
DEPTH_BAND = .02
NAMES = ('length', 'right', 'forward') + tuple(
    f'{source}_{measure}'
    for source in ('all', 'current', 'stable', 'extend_1r', 'extend_3r')
    for measure in ('sweep', 'endpoint', 'approach')
) + tuple(
    f'{source}_{measure}'
    for source in ('current', 'ever')
    for measure in ('in_view', 'measured', 'foreground', 'near_depth')
)


def _distance2(x, y, u, v):
    """Squared distance from each (x,y) to each segment from 0 to (u,v)."""
    dot = x*u + y*v
    speed2 = u*u + v*v
    t = np.divide(dot, speed2, out=np.zeros_like(dot), where=speed2 > 0).clip(0., 1.)
    return (x-t*u)**2 + (y-t*v)**2


def _proximity(start, sweep, end, height):
    """Encode axis distances monotonically. Contact is .5, absent support is 0."""
    cap2 = np.maximum(np.abs(height)-HALF_AXIS, 0.)**2

    def score(d2):
        return RADIUS/(RADIUS+np.sqrt(d2+cap2))

    peak = score(sweep)
    return tuple(s.max(axis=1, initial=0.) for s in (peak, score(end), peak-score(start)))


def _centres(points, motion):
    x, y, height = points.T
    u, v = motion.T[:, :, None]
    return _proximity(x*x+y*y, _distance2(x, y, u, v), (x-u)**2+(y-v)**2, height)


def _planes(points, valid):
    """Horizontal tangent of a near-vertical triangle at a measured centre."""
    p = points[:-1, :-1]
    dx, dy = points[:-1, 1:]-p, points[1:, :-1]-p
    n = np.cross(dx, dy)
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    ok &= (np.linalg.norm(dx, axis=-1) <= RADIUS) & (np.linalg.norm(dy, axis=-1) <= RADIUS)
    norm = np.linalg.norm(n, axis=-1)
    ok &= (norm > 0.) & (np.abs(n[..., 2]) <= .5*norm)
    normal = n[ok, :2]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    tangent = np.stack([-normal[:, 1], normal[:, 0]], axis=1)
    return p[ok], tangent, normal


def _extension(planes, motion, length):
    """Exact distance between the proposal and a finite tangent at constant height."""
    p, tangent, normal = planes
    x, y = ((p[:, :2]*axis).sum(-1) for axis in (tangent, normal))
    u, v = motion @ tangent.T, motion @ normal.T
    # In local coordinates the tangent segment runs from (x-L,y) to (x+L,y).
    # Segment minima are at an endpoint of either segment or an interior crossing.
    start = np.maximum(np.abs(x)-length, 0.)**2 + y*y
    end = np.maximum(np.abs(x-u)-length, 0.)**2 + (y-v)**2
    left = _distance2(x-length, y, u, v)
    right = _distance2(x+length, y, u, v)
    crossing = ((v != 0.) & (v*y >= 0.) & (np.abs(y) <= np.abs(v))
                & (np.abs(u*y-v*x) <= length*np.abs(v)))
    closest = np.minimum(np.minimum(start, end), np.minimum(left, right))
    return _proximity(start, np.where(crossing, 0., closest), end, p[:, 2])


def _coverage(z, k, pose, action, axis):
    """Project 12 times × 3 leading angles × 3 heights into the historical cameras."""
    speed = np.linalg.norm(action, axis=1, keepdims=True)
    forward = np.divide(action, speed, out=np.zeros_like(action), where=speed > 0.)
    lateral = np.cross(axis, forward)
    t, angle, h = np.meshgrid(np.arange(1, 13)/12., np.deg2rad([-60., 0., 60.]),
                              [-HALF_AXIS, 0., HALF_AXIS], indexing='ij')
    q = (action[:, None]*t.reshape(-1, 1) + axis*h.reshape(-1, 1)
         + RADIUS*(forward[:, None]*np.cos(angle.reshape(-1, 1))
                   + lateral[:, None]*np.sin(angle.reshape(-1, 1))))
    pixels = ((q.reshape(-1, 3)-pose[:, None, :3, 3]) @ pose[:, :3, :3]) @ k.T
    depth = pixels[..., 2]
    uv = pixels[..., :2]/np.where(depth > 0., depth, 1.)[..., None]
    inside = (depth > 0.) & ((uv >= 0.) & (uv < (624., 360.))).all(-1)
    # A stop has no leading edge.
    inside &= np.repeat(speed[:, 0] > 0., t.size)
    x, y = (np.where(inside[..., None], uv, 0.)/12.).astype(int).transpose(2, 0, 1)
    measured = z[np.arange(len(z))[:, None], y, x]
    known = inside & (measured > 0.)
    masks = (inside, known, known & (measured < depth-DEPTH_BAND),
             known & (np.abs(measured-depth) <= RADIUS))
    return tuple(a.reshape(len(action), -1).mean(1)
                 for group in ([m[-1] for m in masks], [m.any(0) for m in masks])
                 for a in group)


def features(z, k, pose, action):
    """Return [34, len(NAMES)] float64. Only the common body axis uses other actions."""
    z, k, pose, action = (np.asarray(a, dtype=float) for a in (z, k, pose, action))
    if (z.shape != (49, 30, 52) or k.shape != (3, 3) or pose.shape != (49, 4, 4)
            or action.shape != (34, 3)
            or not all(np.isfinite(a).all() for a in (z, k, pose, action))
            or (z < 0.).any() or not (z[-1] > 0.).any()):
        raise ValueError('public depth and proposal inputs')
    rot = pose[:, :3, :3]
    if (not np.allclose(pose[24:], np.eye(4), atol=1.e-8, rtol=0)
            or not np.allclose(pose[:, 3], [0., 0., 0., 1.], atol=1.e-5)
            or not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1.e-5)
            or not np.allclose(np.linalg.det(rot), 1., atol=1.e-5)
            or min(k[0, 0], k[1, 1]) <= 0. or not np.allclose(k[2], [0., 0., 1.])
            or not np.allclose(k[[0, 1], [1, 0]], 0.)):
        raise ValueError('camera calibration or stationary tail')
    _, s, basis = np.linalg.svd(action, full_matrices=False)
    if s[1] <= 1.e-6 or s[2] >= 1.e-6:
        raise ValueError('planar proposals required')
    row, col = np.indices(z.shape[1:])
    rays = np.stack([12*col+6, 12*row+6, np.ones_like(row)], -1) @ np.linalg.inv(k).T
    local = (z[..., None]*rays).reshape(len(z), -1, 3)
    xyz = ((local @ rot.swapaxes(-1, -2)+pose[:, None, :3, 3]) @ basis.T).reshape(*z.shape, 3)
    motion = action @ basis[:2].T
    valid = z > 0.
    stable = valid[24:].all(0) & (np.ptp(z[24:], axis=0) <= DEPTH_BAND)
    planes = _planes(xyz[-1], valid[-1])
    cols = [np.linalg.norm(action, axis=1), action[:, 0], action[:, 2]]
    for points in (xyz[valid], xyz[-1][valid[-1]], xyz[-1][stable]):
        cols.extend(_centres(points, motion))
    for length in (RADIUS, 3*RADIUS):
        cols.extend(_extension(planes, motion, length))
    cols.extend(_coverage(z, k, pose, action, basis[2]))
    result = np.column_stack(cols)
    if result.shape != (34, len(NAMES)) or not np.isfinite(result).all():
        raise ValueError('invalid geometry features')
    return result
