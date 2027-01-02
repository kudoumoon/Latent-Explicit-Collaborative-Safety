"""Strict intrusion support for nested horizontal, static sweeps only."""
from dataclasses import dataclass

import numpy as np

from .spatial import Body, EPS


@dataclass(frozen=True)
class StaticPrefix:
    # The caller owns an immutable binding to the snapshot, origin and axis.
    scope: str
    start: float
    pixel: int | None

    def __post_init__(self):
        if (not isinstance(self.scope, str) or not self.scope
                or type(self.start) not in (float, int)):
            raise ValueError("invalid prefix")
        if self.pixel is None:
            if self.start != np.inf:
                raise ValueError("missing witness")
        elif type(self.pixel) is not int or self.pixel < 0 or not np.isfinite(self.start):
            raise ValueError("invalid witness")

    def supports(self, scope, length, *, applicable):
        if (self.scope != scope or type(applicable) is not bool
                or not np.isfinite(length) or length <= 0):
            raise ValueError('out of scope')
        return applicable and self.pixel is not None and length > self.start


def first_entry(scope, offsets, axis):
    """Input is measured world offsets from capsule centre, Z vertical."""
    if (not isinstance(scope, str) or not scope or axis.shape != (2,)
            or offsets.ndim != 2 or offsets.shape[1] != 3
            or not np.isfinite(offsets).all() or not np.isfinite(axis).all()
            or abs(np.linalg.norm(axis)-1.) > 1.e-10):
        raise ValueError('invalid static sweep')
    s = offsets[:, :2] @ axis
    across = offsets[:, :2] @ np.array([-axis[1], axis[0]])
    height = np.maximum(np.abs(offsets[:, 2])-Body.half, 0.)
    delta = (Body.radius-EPS)**2-(across**2+height**2)
    reach = np.sqrt(np.maximum(0., delta))
    lower = np.where((delta > 0) & (s+reach > 0), s-reach, np.inf)
    i = int(lower.argmin()) if len(lower) else None
    if i is None or not np.isfinite(lower[i]):
        return StaticPrefix(scope, np.inf, None), lower
    return StaticPrefix(scope, float(lower[i]), i), lower
