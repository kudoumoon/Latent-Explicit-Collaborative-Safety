"""Scheduling contracts. A missing partner is a query, never a permit."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Support:
    request: str
    tick: int
    arrivals: tuple[int, ...]

    def __post_init__(self):
        if (not self.request or type(self.tick) is not int or not 1 <= self.tick <= 17
                or tuple(sorted(set(self.arrivals))) != self.arrivals
                or any(type(j) is not int or not self.tick+4 <= j <= 24 for j in self.arrivals)):
            raise ValueError("invalid physical support")


def targets(request, tick, previous, mode):
    """Caller supplies only a receipt from the preceding sample of this plan."""
    if not request or type(tick) is not int or not 1 <= tick <= 17:
        raise ValueError("clock")
    if mode not in ('all', 'pair', 'reverse', 'raw'):
        raise ValueError("policy")
    if tick == 1:
        if previous is not None:
            raise ValueError("initial receipt")
        return tuple(range(5, 25))
    if not isinstance(previous, Support) or previous.request != request or previous.tick+1 != tick:
        raise ValueError("receipt binding")
    window = tuple(range(tick+4, 25))
    active = tuple(j for j in previous.arrivals if j >= tick+4)
    if not active or mode in ('all', 'raw'):
        return window
    if mode == 'reverse':
        return tuple(window[0]+24-j for j in reversed(active))
    return active


def proximity(nodes, rotation, motion):
    """Forecasts in the departure camera. Convert to world offsets for the sweep."""
    if nodes.ndim != 3 or nodes.shape[0] != 4 or nodes.shape[2] != 3 or (
            rotation.shape != (3, 3) or motion.shape != (2,)
            or not all(np.isfinite(x).all() for x in (nodes, rotation, motion))):
        raise ValueError("trajectory")
    knots = np.array([0, 6, 12, 24])
    tick = np.arange(1, 25)
    high = np.searchsorted(knots, tick)
    w = ((tick-knots[high-1])/(knots[high]-knots[high-1]))[:, None, None]
    xyz = ((1-w)*nodes[high-1]+w*nodes[high]) @ rotation.T
    x = xyz[..., 0]-tick[:, None]*motion[0]/24
    y = np.maximum(np.abs(xyz[..., 1])-.30, 0.)
    z = xyz[..., 2]+tick[:, None]*motion[1]/24
    return 1./(1.+(x*x+y*y+z*z)/.2**2)

