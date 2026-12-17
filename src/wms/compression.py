"""One-step, subset-only compression for the default V1 swept-cell query."""
from dataclasses import replace
from itertools import product
import numpy as np

from .spatial import Body, EPS, _array, _key

# A centre within sqrt(3) cells of p differs from round(p/h) by at most 2.
_STENCIL = np.array(list(product(range(-2, 3), repeat=3)), dtype=np.int32)


def compress(snapshot, slots, free_slots, mode):
    cfg = replace(snapshot.config, slots=slots, free_slots=free_slots)
    if (cfg.guard or cfg.archive or cfg.points != 'last' or snapshot.reason or
            np.sqrt(3.) * cfg.step / 2 >= Body.radius - EPS):
        raise ValueError('requires valid V1 default-body, sampled-cell evidence')
    if mode not in ('plain', 'local', 'global'):
        raise ValueError(mode)
    lost = snapshot.surface[slots:]['p']
    free = snapshot.free[:free_slots]
    if len(lost) and mode == 'global':
        free = free[:0]
    if len(lost) and mode == 'local' and len(free):
        h = cfg.step
        keys = _key(free['cell'])
        blocked = np.zeros(len(free), dtype=bool)
        for start in range(0, len(lost), 512):
            xyz = lost[start:start+512, None, :]
            cells = np.rint(xyz / h).astype(np.int32) + _STENCIL
            delta = cells * h - xyz
            close = np.einsum('ijk,ijk->ij', delta, delta) <= (np.sqrt(3.) * h + 1e-10)**2
            blocked |= np.isin(keys, _key(cells[close]))
        free = free[~blocked]
    return replace(snapshot, config=cfg, surface=_array(snapshot.surface[:slots]),
                   free=_array(free))
