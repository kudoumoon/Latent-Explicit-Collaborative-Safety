"""C14-C. Fit horizontal paths to a single measured depth history.

Coordinates use the final CV frame. Candidate motions, actor models, future
observations and the other histories play no part in either motion estimate.
"""
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.motion_votes import _addresses, CELLS
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C11_value.ray import TICKS, HEIGHT, WIDTH


SUPPORT = ('cv_ok', 'quad_ok', 'cv_count', 'quad_count', 'cv_span_s', 'quad_span_s',
           'cv_score', 'quad_score', 'cv_tie', 'quad_tie')
FUTURE = np.arange(5, dtype=float)/4


def _grid(n):
    return sorted(((x, z) for x in range(-n, n+1) for z in range(-n, n+1)),
                  key=lambda v: v[0]**2+v[1]**2)


# Integer coordinates in units of .2 m/s and .4 m/s². The first 289
# hypotheses are exactly the constant-velocity control, including zero.
VELOCITIES = _grid(8)
BANK = np.array([(*v, *a) for a in _grid(4) for v in VELOCITIES])


def _slope(h, t):
    # Secant from the source at s to t. The parameter v is the secant
    # to t=-1 (instantaneous velocity at s if s=-1).
    return (h[..., :2] + (t+1.)*h[..., 2:])/5.


def _matches(xyz, time, k, poses, clock, depth, hypotheses):
    """Only project distinct slopes once per observation in a shared grid."""
    for tick in TICKS:
        t = clock[tick]-clock[-1]
        dt = (t-time)[:, None]
        p = poses[tick]
        inv = np.linalg.inv(p[:3, :3])
        origin = (xyz-p[:3, 3]) @ inv.T
        slope = _slope(hypotheses, t)
        lookup = None
        if slope.ndim == 2:
            # The same Cartesian product in both axes. Group only exactly
            # equal float64 components, without rounding projected motion.
            values, index = np.unique(slope.ravel(), return_inverse=True)
            lookup = index.reshape(-1, 2) @ [len(values), 1]
            slope = np.stack(np.meshgrid(values, values, indexing='ij'), -1).reshape(-1, 2)
        velocity = slope @ inv[:, (0, 2)].T
        z = origin[:, 2, None]+dt*velocity[..., 2]
        front = z > .05

        def pixel(axis):
            q = origin[:, axis, None]+dt*velocity[..., axis]
            q = np.divide(q, z, where=front, out=np.zeros_like(z))
            return np.rint(q*k[axis, axis]+k[axis, 2])

        u, v = pixel(0), pixel(1)
        ok = (dt != 0.) & front & (u >= 0.) & (v >= 0.) & (u < WIDTH) & (v < HEIGHT)
        measured = np.zeros_like(z)
        measured[ok] = depth[tick, v[ok].astype(int), u[ok].astype(int)]
        err = (measured-z)/(.05+.10*np.abs(dt))
        valid = measured > 0.
        yield t, valid/(1.+err**2), valid & (np.abs(err) <= 1.), lookup


def _best(score):
    idx = score.argmax(axis=1)
    value = score[np.arange(len(idx)), idx]
    return idx, value, (score == value[:, None]).sum(1) > 1


def _search(inputs):
    # Include out-of-view, occluded and missing observations in the denominator.
    score = np.zeros((len(inputs[0]), len(BANK)))
    for _, y, _, lookup in _matches(*inputs, BANK):
        score += np.take(y, lookup, axis=1)
    ic, _, tc = _best(score[:, :len(VELOCITIES)])
    iq, _, tq = _best(score)
    return BANK[np.column_stack([ic, iq])], np.column_stack([tc, tq])


def estimate(geo, anchor, xyz, time):
    """Return cv, quad [144,5,2] metre offsets and support [144,10].

    Rows follow the supplied old addresses. Columns 0 and 1 of support
    indicate availability. Zero-filled missing offsets cannot vote as static.
    """
    require(set(geo) == {'K_rgb', 'camera_cv', 't_s', 'depth_m', 'actions_m'},
            'C14-C geometry boundary')
    k, poses, clock = _calibration(geo['K_rgb'], geo['camera_cv'], geo['t_s'])
    depth = np.asarray(geo['depth_m'])
    require(depth.shape == (49, HEIGHT, WIDTH) and depth.dtype.kind in 'uif'
            and np.isfinite(depth).all() and depth.min() >= 0., 'C14-C depth')
    ids, tick, row, col = _addresses(anchor)
    require(len(ids) == 144 and len(np.unique(ids)) == 144
            and np.array_equal(np.bincount(ids//CELLS), np.full(12, 12)), 'C14-C addresses')
    d = depth[tick, row, col].astype(float)
    xyz, time = np.asarray(xyz, dtype=float), np.asarray(time, dtype=float)
    require(xyz.shape == (144, 3) and time.shape == (144,)
            and np.array_equal(time, clock[tick]-clock[-1])
            and np.allclose(xyz, _xyz(k, poses, tick, row, col, d), rtol=0., atol=1.e-10),
            'C14-C source alignment')

    motion = np.zeros((144, 2, 5, 2))
    support = np.zeros((144, len(SUPPORT)))
    valid = d > 0.
    if valid.any():
        s = time[valid]
        inputs = xyz[valid], s, k, poses, clock, depth
        h, tie = _search(inputs)
        score = np.zeros(tie.shape)
        count = np.zeros(tie.shape)
        lo = hi = s[:, None]
        for t, value, match, _ in _matches(*inputs, h):
            score += value
            count += match
            lo = np.where(match, np.minimum(lo, t), lo)
            hi = np.where(match, np.maximum(hi, t), hi)
        span = hi-lo
        known = (count >= (2, 5)) & (span >= .50-1.e-12)
        support[valid] = np.column_stack([known, count, span, score/12., tie])
        dt = FUTURE[None, :]-s[:, None]
        delta = dt[:, None, :, None]*_slope(h[:, :, None, :], FUTURE[:, None])
        motion[valid] = np.where(known[:, :, None, None], delta, 0.)
    require(np.isfinite(motion).all() and np.isfinite(support).all(), 'C14-C finite estimates')
    return dict(cv=motion[:, 0], quad=motion[:, 1], support=support)
