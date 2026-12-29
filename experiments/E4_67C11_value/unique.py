"""Offline only: foreground unique to one member of an aligned history triad."""
import json

import numpy as np

from wms.safemove import require
from .intake import digest, fingerprint
from .motion_votes import COUNT, CELLS, _addresses
from .ray_extract import CAL, PINS, _npz, _canonical
from .vote_export import decode


def foreground(d):
    d = np.asarray(d, dtype=np.float64)
    require(d.ndim == 2 and d.shape[0] == 3 and np.isfinite(d).all() and (d >= 0.).all(),
            'three axial-depth arrays')
    live = (d > 0.).all(axis=0)
    second = np.minimum(np.roll(d, 1, axis=0), np.roll(d, -1, axis=0))
    mask = live & (d+.16 < second)
    require(not (mask.sum(axis=0) > 1).any(), 'exclusive target')
    return mask, live


def census(prep, ids, groups, actions):
    """Only load the designated split. Output masked labels never passed to inference."""
    n = len(ids)
    require(len(set(ids)) == n and np.array_equal(np.sort(groups.ravel()), np.arange(n))
            and groups.shape == (n//3, 3) and actions.shape == (n, 34, 3), 'roster')
    require((prep/'exit').read_text().strip() == '0' and digest(prep/'done.json') == PINS['prep1'],
            'source')
    src = json.loads((prep/'done.json').read_bytes())
    require(digest(prep/'geo/index.json') == src['geo'], 'geometry')
    ledger = json.loads((prep/'geo/index.json').read_bytes())
    _, t, h, w = _addresses(None)
    d = np.empty((n, COUNT))
    registration = []
    for i, key in enumerate(ids):
        r = _npz(prep/'geo'/(key+'.npz'), ledger[key], (*CAL, 'actions_m', 'depth_m'))
        a = r['actions_m']
        _canonical(a)
        require(np.array_equal(a, actions[i]), 'action order')
        d[i] = r['depth_m'][t, h, w]
        registration.append(fingerprint(dict(**{k: r[k] for k in CAL}, actions=a,
                                             last=r['depth_m'][-1])))
    mask = np.empty_like(d, dtype=bool)
    live = np.empty_like(mask)
    for group in groups:
        require(len({registration[j] for j in group}) == 1, 'unmatched triad')
        m, v = foreground(d[group])
        mask[group] = m
        live[group] = v
        require(np.array_equal(foreground(d[group[::-1]])[0][::-1], m), 'order dependence')
    return mask, live, d > 0.


def counts(data, indices):
    """Counts by temporal third, velocity and B0 status. No motion at STOP."""
    idx = np.asarray(indices)
    require(idx.ndim == 1 and idx.dtype.kind in 'iu' and (idx >= 0).all()
            and (idx < COUNT).all() and len(set(idx)) == len(idx), 'invalid addresses')
    votes = decode(data, idx)
    hit, both = votes['hit'], votes['supported']
    require(not (both & ~hit).any(), 'support')
    stats = np.empty((34, 3, 9, 2), dtype=np.float64)
    for b in range(3):
        select = idx//(4*CELLS) == b
        stats[:, b, :, 0] = hit[:, select].sum(1)
        stats[:, b, :, 1] = both[:, select].sum(1)
    require(np.array_equal(stats[:, :, :, 0].sum(axis=(1, 2)), hit.sum((1, 2))), 'tally')
    return stats.reshape(34, -1)
