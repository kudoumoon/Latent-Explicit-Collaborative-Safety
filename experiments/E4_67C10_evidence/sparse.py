"""C10-E. Equal old-pixel controls using geometry or a training-position prior."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, vstack

from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .separability import records, read

SLOTS, CELLS = 12, 30*52
COST = {'one': 1, 'four': 4}
SIGMA = .20
TRAIN, TOTAL = 231, 321


def action_rows(blind):
    a = blind['actions_m']
    keep = np.flatnonzero(np.linalg.norm(a, axis=-1) > 0.)
    require(a.shape == (34, 3) and np.isfinite(a).all() and not a[:, 1].any()
            and len(keep) == 33 and np.array_equal(blind['ticks'], np.arange(0, 48, 4)),
            'candidate contract')
    return keep, a[keep]


def profiles(rows):
    """One observation per (training history, action, tile, probe grid)."""
    bank, hits = [], {k: [] for k in COST}
    for i in range(TRAIN):
        key = f'{i:03d}'
        keep, actions = action_rows(read(rows[key], key, 'blind'))
        bank.append(actions)
        t = read(rows[key], key, 'targets')
        for k in COST:
            hits[k].append(csr_matrix(t[k][keep].reshape(33, SLOTS*CELLS) > 0))
    return np.stack(bank), {k: vstack(v, format='csr') for k, v in hits.items()}


def geo_choice(origins, rays, action, per_slot):
    """Greedy angular proximity to axial sweep samples. No measured depth."""
    length = np.linalg.norm(action)
    require(length > .01, 'degenerate sweep')
    d = .205 + (length-.01)*(np.arange(per_slot)+.5)/per_slot
    offsets = d[None, :, None]*(action/length)-origins[:, None, :]
    gain = offsets @ rays.transpose(0, 2, 1)
    used = np.zeros((SLOTS, CELLS), bool)
    idx = np.empty((SLOTS, per_slot), np.int32)
    slots = np.arange(SLOTS)
    for k in range(per_slot):
        v = gain[:, k, :]
        v[used] = -np.inf
        idx[:, k] = v.argmax(1)
        used[slots, idx[:, k]] = True
    return (idx + slots[:, None]*CELLS).ravel()


def empirical_choice(bank, hits, action):
    """Closest non-STOP command in each training history. No dev peers."""
    diff = bank - action
    dist2 = np.einsum('ijk,ijk->ij', diff, diff)
    nearest = dist2.argmin(1)
    idx = np.arange(len(bank))
    weight = np.exp(-dist2[idx, nearest]/(2*SIGMA**2))
    require(weight.sum() > 0., 'no training support')
    weight /= weight.sum()
    lookup = bank.shape[1]*idx + nearest
    selected = {}
    for key, pixels in COST.items():
        score = (hits[key][lookup].T @ weight).reshape(SLOTS, CELLS)
        order = np.argsort(-score, axis=1, kind='stable')
        selected[key] = (order[:, :12//pixels]+np.arange(SLOTS)[:, None]*CELLS).ravel()
    return selected


def propose(blind, bank, hits):
    keep, a = action_rows(blind)
    src = blind['origin'].reshape(SLOTS, CELLS, 3)
    rays = blind['direction'].reshape(SLOTS, CELLS, 3)
    norm = np.linalg.norm(rays, axis=2, keepdims=True)
    require((src == src[:, :1]).all() and np.isfinite(src).all()
            and (norm > 0).all() and np.isfinite(norm).all(), 'camera rays')
    rays = rays/norm
    result = {f'{kind}_{k}': [] for kind in ('geo', 'prior') for k in COST}
    for action in a:
        prior = empirical_choice(bank, hits, action)
        for key, pixels in COST.items():
            result['geo_'+key].append(geo_choice(src[:, 0], rays, action, 12//pixels))
            result['prior_'+key].append(prior[key])
    return dict(keep=keep, **{k: np.stack(v) for k, v in result.items()})


def audit(address, pixels):
    require(address.shape == (33, 144//pixels) and address.dtype.kind in 'iu'
            and (address >= 0).all() and (address < SLOTS*CELLS).all()
            and np.all(np.diff(np.sort(address, axis=1), axis=1) > 0)
            and np.all(address.reshape(33, SLOTS, -1)//CELLS ==
                       np.arange(SLOTS)[None, :, None]), 'per-query budget')


def replay(y, sealed, i):
    keep = sealed['keep'][i]
    require(len(np.unique(keep)) == len(keep) == 33, 'keys')
    full = y['count'].reshape(34, -1) > 0
    require(not np.delete(full, keep, axis=0).any(), 'STOP has support')
    any_hit = full[keep].any(1)
    tab = dict(commands=33, stops=1, full=int(any_hit.sum()))
    arrays = dict(full=any_hit)
    for key, pixels in COST.items():
        count = y[key][keep].reshape(33, -1)
        require((count <= pixels).all() and not ((count > 0) & ~full[keep]).any(), 'probe grid')
        pool = count.any(1)
        arrays['pool_'+key] = pool
        tab['pool_'+key] = int(pool.sum())
        for kind in ('geo', 'prior'):
            name = kind+'_'+key
            addr = sealed[name][i]
            audit(addr, pixels)
            chosen = np.take_along_axis(count, addr, axis=1)
            matched = chosen.any(1)
            arrays[name] = matched
            tab[name+'_hits'] = int(matched.sum())
            tab[name+'_physical_points'] = int(chosen.sum())
            tab[name+'_missed_available'] = int((pool & ~matched).sum())
            tab[name+'_unique_pixels'] = int(np.unique(addr).size)*pixels
            tab[name+'_gross_pixels'] = addr.size*pixels
    return tab, arrays


def main(out, *parts):
    require(len(parts) == 3, 'corridor parts')
    rows = records(parts)
    files = [sha(p/'done.json') for p in parts]
    bank, hits = profiles(rows)
    dev = [f'{i:03d}' for i in range(TRAIN, TOTAL)]
    forecast = [propose(read(rows[k], k, 'blind'), bank, hits) for k in dev]
    path = out/'addresses.npz'
    with path.open('xb') as f:
        np.savez(f, **{k: np.stack([r[k] for r in forecast]) for k in forecast[0]})
    pin = sha(path)
    save(out/'sealed.json', dict(parts=files, addresses=pin, sigma_m=SIGMA))
    print('fixed every address before evaluation', pin, flush=True)
    require(sha(path) == pin, 'sealed addresses')
    with np.load(path, allow_pickle=False) as f:
        sealed = dict(f)
    totals, history, cases = Counter(), [], []
    for i, key in enumerate(dev):
        tab, arrays = replay(read(rows[key], key, 'targets'), sealed, i)
        totals.update(tab)
        history.append(tab)
        cases.append(arrays)
    require(totals['commands'] == 2970 and totals['stops'] == 90, 'dev denominator')
    with (out/'cases.npz').open('xb') as f:
        np.savez(f, **{k: np.stack([r[k] for r in cases]) for k in cases[0]})
    save(out/'per_history.json', history)
    save(out/'summary.json', dict(train=TRAIN, dev=len(dev), totals=dict(totals)))
    save(out/'done.json', dict(parts=files, addresses=pin, sealed=sha(out/'sealed.json'),
                               cases=sha(out/'cases.npz'), history=sha(out/'per_history.json'),
                               summary=sha(out/'summary.json')))
    print('verified physical support', dict(totals), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
