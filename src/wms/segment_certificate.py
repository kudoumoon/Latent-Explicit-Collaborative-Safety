"""Continuous swept intervals in the one-second LECS development model."""
import numpy as np

from .safemove import require


def sweep(x, b, length, rate, start, end):
    """Minimum of distance to the moving body axis plus rate times absolute time."""
    require(0 <= start <= end <= 1. and abs(rate) < length and np.isfinite(x).all()
            and np.isfinite(b).all() and np.isfinite(length), 'interval domain')
    t = np.clip((x - np.abs(b)*rate/np.sqrt(length**2-rate**2))/length, start, end)
    return np.hypot(x-length*t, b) + rate*t


def brake_bound(x, b, length, q, speed, duration=.25, steps=8, start=0.):
    """Lower bound on separation from a center at time zero, including waiting."""
    require(0 <= q <= 1.-duration and speed >= 0 and steps >= 1 and duration > 0,
            'braking horizon')
    cost = sweep(x, b, length, -speed, start, q)
    prev = length*q
    for k in range(1, steps+1):
        u = duration*k/steps
        edge = length*(q+u-u*u/(2*duration))
        bound = np.hypot(x-x.clip(prev, edge), b) - speed*(q+u)
        cost = np.minimum(cost, bound)
        prev = edge
    return np.minimum(cost, np.hypot(x-prev, b)-speed)


def live_cells(x, b, length, radius, speed, sampled, decision):
    """A fresh observation may certify only the suffix after receipt."""
    require(0. <= sampled <= decision <= 1. and radius > 0 and speed >= 0, 'sample clock')
    return sweep(x, b, length, -speed, decision, 1.)+speed*sampled <= radius


def select_boundary(feasible, ticks, mode):
    """Schedule from physical feasibility alone, independent of the future branch."""
    require(feasible.shape[-1] == len(ticks) and np.all(np.diff(ticks) > 0.), 'clock grid')
    if mode == 'latest':
        return np.where(feasible, ticks, -1.).max(-1)
    if mode == 'earliest':
        due = np.where(feasible, ticks, 2.).min(-1)
        return np.where(due > 1., -1., due)
    require(mode in ticks, 'unregistered tick')
    return np.where(feasible[..., list(ticks).index(mode)], mode, -1.)


def resolve(start, brake_at, proof):
    """No new physical evidence means a certified stop, never implicit permission."""
    require(start in ('PASS', 'REJECT', 'UNKNOWN') and proof in ('PASS', 'REJECT', 'UNKNOWN'),
            'proof type')
    if start != 'UNKNOWN' or brake_at < 0.:
        require(proof == 'UNKNOWN', 'unrequested evidence')
        return start, 1. if start == 'PASS' else -1.
    require(0 <= brake_at <= .75, 'actuation horizon')
    return proof, 1. if proof == 'PASS' else brake_at
