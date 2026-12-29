"""Finite source support for V4 research. Coordinates are metres in a common frame."""
from dataclasses import dataclass

import numpy as np

from .safemove import require


@dataclass(frozen=True)
class Raster:
    """Sparse ray to exclusion-disc incidence, independent of measured depth."""
    cell: np.ndarray
    pixel: np.ndarray
    need: np.ndarray
    count: int
    width: int
    origin: np.ndarray

    @classmethod
    def build(cls, offsets, theta, tolerance):
        require(offsets.ndim == 2 and offsets.shape[1] == 2 and theta.ndim == 1
                and len(theta) and np.all(np.abs(theta) < np.pi/2) and tolerance > 0.
                and np.isfinite(offsets).all(), 'plan geometry')
        order = np.argsort(theta)
        angles = theta[order]
        norm = np.linalg.norm(offsets, axis=1)
        direction = np.arctan2(offsets[:, 0], offsets[:, 1])
        # A conservative subset. Ignore centers behind the sensor. If the disc includes the source,
        # every positive acquired range reaches it at the ray origin.
        reach = np.arcsin(tolerance/np.maximum(norm, tolerance))
        lo, hi = [np.searchsorted(angles, t) for t in (direction-reach, direction+reach)]
        n = np.where((offsets[:, 1] > 0.) & (norm > tolerance), hi-lo, 0)
        cell = np.repeat(np.arange(len(offsets)), n)
        pixel = order[lo[cell]+np.arange(len(cell))-(np.cumsum(n)-n)[cell]]
        x, y = offsets[cell].T
        s, c = np.sin(theta[pixel]), np.cos(theta[pixel])
        along = x*s+y*c
        remaining = tolerance**2-(x*c-y*s)**2
        ok = (remaining > 0.) & (along > 0.)
        need = along[ok]-np.sqrt(remaining[ok])
        origin = (offsets[:, 1] > 0.) & (norm < tolerance)
        return cls(cell[ok], pixel[ok], need, len(offsets), len(theta), origin)

    def possible(self, certified_range):
        """Zero for unpurchased rays. One valid exclusion is sufficient."""
        require(certified_range.shape == (self.width,) and np.isfinite(certified_range).all()
                and np.min(certified_range) >= 0., 'regular ranges')
        active = np.ones(self.count, bool)
        if certified_range.any():
            active[self.origin] = False
        active[self.cell[certified_range[self.pixel] > self.need]] = False
        return active


class ReviewBook:
    """One registered candidate bank and motion contract per ledger.

    Deadlines are strict. Source receipts are immutable and stored separately.
    Compaction retains the longest-lived proof for each proposition and candidate.
    """
    def __init__(self, shape, horizon):
        require(horizon > 0 and np.isfinite(horizon), 'horizon')
        self.horizon = horizon
        self.until = np.full((2,)+shape, -np.inf)
        self.owner = np.full_like(self.until, -1, dtype=int)
        self.clock = -np.inf
        self.seen = set()

    def write(self, source, sampled, now, life):
        require(isinstance(source, int) and source >= 0 and source not in self.seen
                and self.clock <= now and sampled <= now and np.isfinite([sampled, now]).all()
                and life.shape == self.until.shape and np.isfinite(life).all(), 'proof identity')
        deadline = sampled+np.minimum(life, self.horizon)
        combined = np.maximum(self.until, deadline)
        require(not (combined > now).all(axis=0).any(), 'contradictory proofs')
        self.seen.add(source)
        self.clock = now
        improve = (deadline > self.until) & (deadline > now)
        self.owner[improve] = source
        self.until[improve] = deadline[improve]
        self.owner[self.until <= now] = -1

    def read(self, now):
        require(np.isfinite(now) and self.clock <= now, 'causal clock')
        live = self.until > now
        owners = np.where(live, self.owner, -1)
        return np.where(live[0], 'REJECT', np.where(live[1], 'PASS', 'UNKNOWN')), owners
