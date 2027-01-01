"""C6. Conditional suffix certificates for separated, rigid, vertical circular posts.

Caller owns the scene contract and the already certified prefix. Never use a fit
to authorize free space outside the residual coverage supplied by the ray ledger.
"""
from dataclasses import dataclass

import numpy as np

from .safemove import require
from .spatial import Body, EPS

ERROR = 1e-7
SPEED = .1
ISOLATION = .25
MAX_RADIUS = .04
GUARD = 1e-9


@dataclass(frozen=True)
class Disk:
    center: np.ndarray
    radius: float
    error: float


def fit(points, noise=ERROR):
    """Outer error on fitted center. Radius error is at most error + noise."""
    p = np.asarray(points, float)
    require(p.ndim == 2 and p.shape[1] == 2 and np.isfinite(p).all()
            and 0 <= noise <= .001, 'unusable arc')
    if len(p) < 3:
        return None
    delta = p[1:] - p[0]
    a = 2*delta
    b = np.sum(delta**2, axis=1)
    off, _, rank, s = np.linalg.lstsq(a, b, rcond=None)
    if rank != 2 or s[-1] <= 1e-10:
        return None
    # For a true center, each squared radius has error <= 2 R e + e^2.
    # Subtraction doubles that bound. Include the fitted residual as well.
    rhs = 2*(2*MAX_RADIUS*noise + noise**2) + 1e-14
    err = (np.linalg.norm(a@off-b) + np.sqrt(len(b))*rhs)/(s[-1]-1e-13) + GUARD
    radius = float(np.linalg.norm(off))
    if err >= .008 or radius+err+noise < .008 or radius-err-noise > MAX_RADIUS:
        return None
    return Disk(p[0]+off, radius, float(err))


def disks(points, camera):
    # Rig walls are outside 2 m. All cross-sections are isolated by >=25 cm.
    near = points[np.linalg.norm(points-camera, axis=1) < 2.]
    found = []
    while len(near):
        take = np.linalg.norm(near-near[0], axis=1) < .1
        disk = fit(near[take])
        if disk is not None:
            found.append(disk)
        near = near[~take]
    return found


def partner(current, old, sampled):
    match = [p for p in old if np.linalg.norm(p.center-current.center)
             <= SPEED*sampled+p.error+current.error+GUARD]
    return match[0] if len(match) == 1 else None


def gap_interval(current, old, action, sampled, decision, bound):
    """Interval enclosing minimum signed clearance in [decision, 1]."""
    require(0 < sampled < decision <= .75 and np.isfinite(action).all(), 'clock')
    lag = 1.-sampled
    radius_error = current.error+ERROR
    if bound == 'speed':
        velocity = np.zeros(2)
        uncertainty = current.error + lag*SPEED
    elif bound == 'stationary':
        # Negative control only. This assumption is not valid for moving posts.
        velocity = np.zeros(2)
        uncertainty = current.error
    else:
        require(old is not None and np.isfinite(bound) and bound >= 0., 'two scans required')
        velocity = (current.center-old.center)/sampled
        uncertainty = (current.error + lag*(current.error+old.error)/sampled
                       + .5*bound*lag*(lag+sampled))
    point = current.center - sampled*velocity
    rel = action-velocity
    denom = rel@rel
    t = decision if denom == 0 else np.clip((point@rel)/denom, decision, 1.)
    gap = np.linalg.norm(point-t*rel)-Body.radius-current.radius
    width = uncertainty+radius_error+GUARD
    return float(gap-width), float(gap+width)


def certify(old, current, cells, half, action, sampled, decision, bound):
    """Cells enclose every still viable material disk center at sampling time."""
    require(len(cells) > 0 and half > 0 and np.isfinite(cells).all(), 'missing cell ledger')
    covered = np.zeros(len(cells), bool)
    intervals = []
    for p in current:
        before = partner(p, old, sampled)
        if before is None and bound not in ('speed', 'stationary'):
            continue
        lo, hi = gap_interval(p, before, action, sampled, decision, bound)
        intervals.append((lo, hi))
        if lo >= -EPS:
            # Any center of an inscribed disk from another obstacle is outside
            # this neighborhood by the surface separation contract.
            covered |= np.linalg.norm(cells-p.center, axis=1)+half+p.error < ISOLATION-GUARD
    hit = any(hi < -EPS for _, hi in intervals)
    require(not (hit and covered.all()), 'contradictory certificate')
    state = 'REJECT' if hit else 'PASS' if covered.all() else 'UNKNOWN'
    contact = state == 'PASS' and any(hi <= EPS for _, hi in intervals)
    return dict(state=state, contact=contact, unresolved=int((~covered).sum()),
                tracks=len(intervals), intervals=intervals)
