"""Conditional arrival deadlines for one-second horizontal actions in the cylinder model."""
from dataclasses import dataclass

import numpy as np

from .safemove import require


def extremum(x, b, length, rate):
    """Minimize hypot(x-Lt,b) + rate*t for 0 <= t <= 1 and |rate| < L."""
    require(0 < length and abs(rate) < length and np.isfinite(x).all() and np.isfinite(b).all(),
            'one-second analytic domain')
    t = np.clip((x-abs(b)*rate/np.sqrt(length**2-rate**2))/length, 0., 1.)
    return np.hypot(x-length*t, b)+rate*t, t


def piecewise(x, b, length, rate, n):
    """Conservative lower bound using a constant uncertainty radius per interval."""
    require(isinstance(n, int) and n > 0 and length > abs(rate), 'segments')
    result = np.full(np.broadcast_shapes(x.shape, b.shape), np.inf)
    for j in range(n):
        t = np.clip(x/length, j/n, (j+1)/n)
        bound = rate*(j if rate >= 0 else (j+1))/n
        result = np.minimum(result, np.hypot(x-length*t, b)+bound)
    return result


@dataclass(frozen=True)
class TimedProof:
    """A certificate belongs to one acquisition and one action in a fixed reference frame."""
    source: str
    action: tuple
    speed: float
    sampled: float
    horizon: float
    hit_until: float
    clear_until: float

    def __post_init__(self):
        require(bool(self.source) and bool(self.action) and self.speed > 0 and self.horizon > 0
                and np.isfinite([self.speed, self.sampled, self.horizon, self.hit_until,
                                 self.clear_until]).all()
                and min(self.hit_until, self.clear_until) <= 0, 'incompatible evidence')

    def read(self, action, now, speed, *, persists, no_birth):
        age = now-self.sampled
        require(action == self.action and 0 <= age and np.isfinite(age), 'query registration')
        if speed is not None:
            require(np.isfinite(speed) and speed >= 0., 'velocity')
        if age > self.horizon or speed is None or speed > self.speed:
            return 'UNKNOWN'
        if persists and age < self.hit_until:
            return 'REJECT'
        if no_birth and age < self.clear_until:
            return 'PASS'
        return 'UNKNOWN'
