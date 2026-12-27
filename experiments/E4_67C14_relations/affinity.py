"""C14-C1. Blinded relations from the same depth nominations for every modality."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.paired_check import _xyz, _calibration
from experiments.E4_67C11_value.ray import ROWS, COLS, TICKS, TILE
from experiments.E4_67C11_value.ray_extract import _npz, _state, CAL, admission, PINS, KEYS
from experiments.E4_67C13_applicability import nominate as nom

METHODS = ('geo', 'H', 'shift', 'shuffle', 'Z', 'rgb')
SLOTS = len(TICKS)
CELLS = ROWS*COLS
ORDER = np.random.default_rng(1403).permutation(SLOTS)
FIELDS = ('id', 'xyz', 'time', 'valid', 'score', 'actions', 'cv', 'quad', 'support', *METHODS)


def association(g, diff, corr):
    """One slot at a time. The same finite geometric support for every method."""
    mask = np.isfinite(g)
    n = mask.sum(1)
    z = g.copy()
    if corr is not None:
        size = np.maximum(n, 1)
        mu = np.where(mask, corr, 0.).sum(1)/size
        dev = np.where(mask, corr-mu[:, None], 0.)
        scale = np.sqrt((dev**2).sum(1)/size)
        z += 2.*dev/np.maximum(.05, scale[:, None])
    peak = z.max(1)
    w = np.exp(z-np.where(n, peak, 0.)[:, None])
    w /= np.where(n, w.sum(1), 1.)[:, None]
    value = np.einsum('ij,ijk->ik', w, diff)
    var = np.einsum('ij,ijk->ik', w, (diff-value[:, None])**2)
    best = diff[np.arange(len(z)), z.argmax(1)]
    return np.column_stack((value, var, w.max(1), np.where(n[:, None], best, 0.), n > 0))


def unit(x):
    x = np.asarray(x, np.float64).reshape(SLOTS, CELLS, -1)
    return x/np.maximum(1.e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def relations(xyz, valid, ids, features):
    """Key and query in the same feature frame. Time and pixel controls only permute features."""
    slot, pixel = np.divmod(ids, CELLS)
    pos = xyz[slot, pixel]
    enabled = valid[slot, pixel]
    result = {name: [] for name in METHODS}
    source = {name: f[slot, pixel] for name, f in features.items()}
    for j in range(SLOTS):
        lag = abs(j-slot)/6.
        axis = xyz[j, :, 1]-pos[:, 1, None]
        offset = xyz[j][:, (0, 2)]-pos[:, None, (0, 2)]
        r2 = (offset*offset).sum(-1)
        mask = ((slot != j) & enabled)[:, None] & valid[j]
        mask &= (abs(axis) <= .20) & (r2 <= (.3+2.*lag[:, None])**2)
        g = np.where(mask, -.5*((axis/.08)**2+r2/(.12+.8*lag[:, None])**2), -np.inf)
        result['geo'].append(association(g, offset, None))
        # Only keys with some spatial support need a dot product. No valid key discarded.
        k = mask.any(0)
        for name, f in features.items():
            corr = np.zeros_like(g)
            corr[:, k] = source[name] @ f[j, k].T
            result[name].append(association(g, offset, corr))
    return {method: np.stack(block, axis=1) for method, block in result.items()}


def init():
    import torch
    torch.set_num_threads(1)


def extract(args):
    import torch
    from experiments.E4_67C10_evidence.field import rgb_visual
    from .velocity import estimate
    job, out = args
    file = job.key+'.npz'
    x = _npz(job.prep/'geo'/file, job.geo, (*CAL, 'depth_m', 'actions_m'))
    y = _npz(job.prep/'vision'/file, job.vision, (*CAL, 'rgb'))
    require(all(np.array_equal(x[k], y[k]) for k in CAL), 'camera frames')
    k, pose, time = _calibration(*(x[key] for key in CAL))
    scores = nom.geometry(x)['near_reveal']
    ids = nom._select(scores[None])[1][0]
    t = np.repeat(TICKS, CELLS)
    r, c = np.divmod(np.arange(len(t)) % CELLS, COLS)
    v, u = r*TILE+TILE//2, c*TILE+TILE//2
    depth = x['depth_m'][t, v, u].astype(float)
    xyz = _xyz(k, pose, t, v, u, depth)
    valid = depth > 0.
    lag = time[t[ids]]-time[-1]
    field = estimate(x, ids, xyz[ids], lag)
    p = _state(job, k)
    h = unit(p['H'].double().numpy())
    f = dict(H=h, Z=unit(p['Z'].double().numpy()),
             rgb=unit(rgb_visual(torch.from_numpy(y['rgb'])).numpy()),
             shift=np.roll(h.reshape(SLOTS, ROWS, COLS, -1), COLS//2, axis=2).reshape(h.shape),
             shuffle=h[ORDER])
    values = relations(xyz.reshape(SLOTS, CELLS, 3), valid.reshape(SLOTS, CELLS), ids, f)
    data = dict(id=ids, xyz=xyz[ids], time=lag, valid=valid[ids], score=scores[ids],
                actions=x['actions_m'], **field, **values)
    require(set(data) == set(FIELDS) and all(np.isfinite(a).all() for a in data.values()),
            'numerical schema')
    with (out/file).open('xb') as stream:
        np.savez(stream, **data)
    return job.key, digest(out/file)


def main(out, prep, pilot, full):
    _, jobs = admission(prep, pilot, full)
    hashes = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn'), initializer=init) as pool:
        for k, value in pool.map(extract, [(j, out) for j in jobs]):
            hashes[k] = value
            if len(hashes) % 10 == 0:
                print(len(hashes), flush=True)
    require(tuple(hashes) == KEYS, 'coverage')
    dump(out/'done.json', dict(pins=PINS, order=ORDER.tolist(), records=hashes))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
