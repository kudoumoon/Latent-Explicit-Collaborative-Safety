"""C53b. Projection from frozen predictions, no thresholds or grasp of verdicts."""
from dataclasses import dataclass

import numpy as np

from wms.implicit_v2 import SEEDS
from . import bands
from .core import require


@dataclass(frozen=True)
class Projection:
    """Diagnostics for one requested tick. Positive mass does not prove occupancy."""
    score: np.ndarray
    core: tuple
    proposed: tuple
    fill: tuple


def project(fields, fold, tick, k, relative, core, *, motion='hy', vote='hy'):
    """Reproduce C35, separating zero-mass geometric fill from learned suggestions."""
    require(motion in ('hy', 'geometry') and vote in ('hy', 'geometry'), 'source pair')
    require(len(core) == len(set(core)) == 32 and all(0 <= i < 624 for i in core), 'core')
    require(type(tick) is int and 1 <= tick <= 17 and k.shape == (3, 3)
            and relative.shape == (4, 4) and np.isfinite(k).all() and np.isfinite(relative).all(),
            'camera query')
    scores = np.zeros(624)
    for seed in SEEDS:
        base = f'{fold}_{seed}_{motion}'
        mass = fields[base + '_mass'][0]
        votes = fields[f'{fold}_{seed}_{vote}_mass'][1]
        points = fields[base]
        require(points.shape == (4, 1560, 3) and np.isfinite(points).all(), 'motion')
        for x in (mass, votes):
            require(x.shape == (1560,) and np.isfinite(x).all() and (x >= 0).all(), 'field')
        scores += bands.raster(bands.position(points, tick), k, relative, mass * votes)
    extra = bands.select(list(core), scores)[32:]
    return Projection(scores, tuple(core), tuple(c for c in extra if scores[c] > 0),
                      tuple(c for c in extra if scores[c] == 0))
