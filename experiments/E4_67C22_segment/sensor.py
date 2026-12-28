"""C22-B simulator and offline reference. Never give this module to a policy.

The harness owns the history index, branch and clock. Only the requested
depth returns, acquisition time, calibration and candidate axes are public.
Scoring operates directly on the cylinders after execution records are sealed.
"""
from functools import lru_cache

import numpy as np

from experiments.E4_67C18_validity import panel
from wms.safemove import require
from wms.spatial import Body, EPS


SCENARIOS = ('inward', 'fixed', 'outward')
_SPEED = dict(zip(SCENARIOS, (-.1, 0., .1), strict=True))
LENGTHS = panel.c4.LENGTHS
BRAKE = .25
CAMERA = np.array([0., -.3])
_FOCAL = panel.c4.K[0, 0]
_YAW = np.deg2rad([-20., 20.])
_SLOPE = (np.arange(416)-207.5)/(_FOCAL/2)
THETA = np.concatenate([np.arctan(_SLOPE)+a for a in _YAW])


def _rays(x):
    return np.concatenate([np.column_stack((np.sin(a)+np.cos(a)*x, np.cos(a)-np.sin(a)*x))
                           for a in _YAW])


# Preserve the separate floating-point expressions in scene._render and C19-E1.
_PROJECTION = _rays(((np.arange(416)+.5)/416-.5)*832/_FOCAL)
_UNPROJECT = _rays(_SLOPE)
for _array in (CAMERA, THETA, _PROJECTION, _UNPROJECT):
    _array.flags.writeable = False


@lru_cache(maxsize=108)
def _history(i):
    require(isinstance(i, (int, np.integer)) and 0 <= i < 108, 'history')
    group, j = divmod(int(i), 9)
    w, travel = panel.setup(group)
    event = panel.EVENTS[j]
    state = panel.at(w, event, travel, 12)
    sides = np.array([s for s in range(2) if event != 'remove'+str(s)])
    require(len(sides) == len(state.centers)
            and np.array_equal(state.poses[8, :3, 3], [0., -.3, 1.])
            and np.array_equal(state.poses[12, :3, 3], [0., 0., 1.]), 'frame registration')
    return state, sides


def axes(i):
    """Two original candidate directions regardless of which posts survived."""
    return _history(i)[0].axes.copy()


def observe(i, scenario, t, columns=None):
    """Sample the fixed external depth rig once, in the requested column order."""
    require(scenario in SCENARIOS and np.isfinite(t) and t >= 0., 'sensor clock or branch')
    if columns is None:
        columns = slice(None)
    else:
        columns = np.asarray(columns)
        require(columns.ndim == 1 and columns.dtype.kind in 'iu'
                and np.all((0 <= columns) & (columns < len(THETA)))
                and np.unique(columns).size == columns.size, 'column addresses')
    w, sides = _history(i)
    centers = w.centers+(_SPEED[scenario]*t)*w.axes[sides]
    a, b = _PROJECTION[columns].T
    # Row 239 reaches a vertical wall first in an empty room. All posts extend
    # floor to ceiling. Nearest positive intersections implement occlusion.
    depth = np.minimum(3./abs(a), (3.-np.sign(b)*CAMERA[1])/abs(b))
    norm = a*a+b*b
    for (x, y), radius in zip(centers-CAMERA, w.radii, strict=True):
        dot = a*x+b*y
        disc = dot**2-norm*(x**2+y**2-radius**2)
        hit = (dot-np.sqrt(np.maximum(disc, 0.)))/norm
        depth = np.where((disc >= 0.) & (hit > 0.) & (hit < depth), hit, depth)
    xyz = np.column_stack((_UNPROJECT[columns]*depth[:, None]+CAMERA, 1.+.5*depth/_FOCAL))
    require(np.isfinite(xyz).all() and np.all(depth > .05) and np.all(xyz[:, 2] < 1.031),
            'invalid measurement')
    return xyz


# Offline scoring. No depth return, policy decision, or certificate enters here.
def _action(i, scenario, s, j):
    require(scenario in SCENARIOS and s in (0, 1) and j in (0, 1, 2), 'branch or action')
    w, sides = _history(i)
    return w, _SPEED[scenario]*w.axes[sides], LENGTHS[j]*w.axes[s]


def _linear(start, velocity, duration, radii):
    speed2 = (velocity*velocity).sum(1)
    t = np.divide(-(start*velocity).sum(1), speed2,
                  out=np.zeros_like(speed2), where=speed2 > 0.)
    at = start+np.clip(t, 0., duration)[:, None]*velocity
    return float((np.linalg.norm(at, axis=1)-radii-Body.radius).min())


def _braking(start, velocity, quadratic, radii):
    # Relative position is c + b*u + a*u^2. Every interior minimum of
    # squared distance is a real root of its cubic derivative.
    best = np.inf
    a = quadratic
    for c, b, r in zip(start, velocity, radii, strict=True):
        roots = np.roots([2*(a@a), 3*(a@b), b@b+2*(a@c), b@c])
        # Evaluating extra real parts is harmless. This includes near-multiple
        # real roots split into conjugate pairs by floating-point arithmetic.
        u = np.r_[0., BRAKE, roots.real.clip(0., BRAKE)][:, None]
        distance = np.linalg.norm(c+u*(b+u*a), axis=1).min()
        best = min(best, distance-r-Body.radius)
    return float(best)


@lru_cache(maxsize=16384)
def gap_parts(i, scenario, s, j, q):
    """Continuous signed gaps in metres for cruising, braking, and holding."""
    require(0. <= q <= 1.-BRAKE, 'brake start')
    w, velocity, body = _action(i, scenario, s, j)
    relative = velocity-body
    prefix = _linear(w.centers, relative, q, w.radii)
    slowing = _braking(w.centers+q*relative, relative, body/(2*BRAKE), w.radii)
    stop = w.centers+(q+BRAKE)*velocity-(q+BRAKE/2)*body
    hold = _linear(stop, velocity, 1.-q-BRAKE, w.radii)
    return prefix, slowing, hold


@lru_cache(maxsize=16384)
def gap(i, scenario, s, j, q=None):
    """Minimum over [0,1]. None completes, -1 never starts, q>=0 brakes at q."""
    if q is not None and q != -1:
        return min(gap_parts(i, scenario, s, j, q))
    w, velocity, body = _action(i, scenario, s, j)
    return _linear(w.centers, velocity-body if q is None else velocity, 1., w.radii)


@lru_cache(maxsize=1944)
def last_stop(i, scenario, s, j):
    """Latest continuous brake onset with gap >= -EPS through 1 s, or -1."""
    w, _, _ = _action(i, scenario, s, j)
    _, sides = _history(i)
    v, u = LENGTHS[j], _SPEED[scenario]
    last = 1.-BRAKE
    for c, r, side in zip(w.centers, w.radii, sides, strict=True):
        d = np.linalg.norm(c)
        require(np.allclose(c, d*w.axes[side], atol=1.e-12, rtol=0.), 'nonaxial post')
        if side != s:
            # Even the closest possible position stays outside the entire line.
            normal = np.array([-w.axes[s, 1], w.axes[s, 0]])
            require((d+min(u, 0.))*abs(normal@w.axes[side]) > r+Body.radius,
                    'opposite post may interfere')
            continue
        limit = d-r-Body.radius+EPS
        if u <= 0.:
            # Maximum relative advance occurs at the end of the hold.
            bound = (limit+u)/v-BRAKE/2
        else:
            # During braking the body speed equals the outward post speed
            # at q + BRAKE*(1-u/v). This is the maximum relative advance.
            bound = limit/(v-u)-BRAKE*(v-u)/(2*v)
        last = min(last, bound)
    return float(last) if last >= 0. else -1.
