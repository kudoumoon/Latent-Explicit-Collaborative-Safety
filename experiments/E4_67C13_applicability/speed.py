"""C13-F. Blind per-history velocity sweeps under two clocks, using sealed B1 only."""
import io
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import KEYS, PINS, _canonical, _checked, _npz
from wms.safemove import require
from . import content, motion

# C11 pair_run.B4 receipt. Avoid importing the evaluation and training stack.
B4 = 'b68b2ef8dc097be4fccab4b5472ce1ba9e203d107241054c3720d76e7ad9ae57'
POINTS = ('uv', 'xyz', 'in_scope', 'velocity', 'known', 'support', 'ambiguous', 'fit', 'static_fit')
CAP = .40
LIMIT = .199
N = 120
T = np.arange(N+1, dtype=float)/N
Q = T + np.array([[1.], [-1.]])*np.sin(np.pi*T)**2/(2*np.pi)
PAD = 1e-12


def read(bank, key, pins):
    """Authenticate both files. Decode only the actions from the feature file."""
    name = key+'.npz'
    with np.load(io.BytesIO(_checked(bank/name, pins[0])), allow_pickle=False) as f:
        require(sorted(f.files) == sorted((*content.BLOCKS, *motion.BLOCKS, 'actions')),
                'C13-F feature schema')
        actions = f['actions']
    _canonical(actions)
    p = _npz(bank/'points'/name, pins[1], POINTS)
    x, v, support = p['xyz'], p['velocity'], p['support']
    require(x.shape == v.shape == (4800, 3) and np.isfinite(x).all()
            and not v[:, 1].any() and np.isin(v, motion.GRID[:, 0]).all()
            and all(p[k].shape == (4800,) and p[k].dtype == bool
                    for k in ('in_scope', 'known', 'ambiguous'))
            and support.shape == (4800,) and support.dtype.kind in 'ui'
            and (support <= len(motion.TICKS)).all()
            and np.array_equal(p['known'], support >= 2)
            and not (p['known'] & ~p['in_scope']).any(), 'C13-F point estimates')
    keep = p['in_scope'] & p['known'] & ~p['ambiguous']
    return actions.astype(float), x[keep], v[keep]


def segment2(x, z, dx, dz):
    """Squared horizontal distance from zero to a closed segment."""
    denom = dx*dx + dz*dz
    u = np.divide(-(x*dx + z*dz), denom, out=np.zeros_like(denom), where=denom > 0)
    u = np.clip(u, 0., 1.)
    return (x + u*dx)**2 + (z + u*dz)**2


def clocks(xyz, velocity, a):
    """Minimum distance to the closed vertical axis, capped at CAP."""
    x, y, z = xyz.T
    vx, _, vz = velocity.T
    cap2 = np.maximum(abs(y)-.30, 0.)**2
    uniform2 = segment2(x, z, vx-a[0], vz-a[2]) + cap2
    # Stationary points sweep exactly the same path. STOP is linear for every point.
    fixed = ~velocity.any(1) | (not a.any())
    best2 = np.min(uniform2, where=fixed, initial=CAP**2)
    # At any time the interpolated clock moves the axis by at most this
    # much relative to uniform motion. A point farther away cannot improve.
    radius = np.sqrt(best2) + np.linalg.norm(a)/(2*np.pi) + PAD
    keep = ~fixed & (uniform2 <= radius**2)
    if not keep.any():
        return np.full(2, np.sqrt(best2))
    result = []
    for q in Q:
        px = x[keep, None] + vx[keep, None]*T - a[0]*q
        pz = z[keep, None] + vz[keep, None]*T - a[2]*q
        d2 = segment2(px[:, :-1], pz[:, :-1], np.diff(px), np.diff(pz))
        result.append(np.sqrt(np.min(d2 + cap2[keep, None], initial=best2)))
    return np.asarray(result)


def predict(actions, xyz, velocity):
    """Rows are candidates. The last two axes are (+v, -v) and (q+, q-)."""
    require(actions.ndim == 2 and actions.shape[1] == 3 and xyz.ndim == 2
            and xyz.shape == velocity.shape and xyz.shape[1] == 3
            and not actions[:, 1].any() and not velocity[:, 1].any()
            and all(np.isfinite(a).all() for a in (actions, xyz, velocity)), 'C13-F geometry')
    err = np.pi*np.linalg.norm(actions, axis=1)/(8*N*N) + PAD
    gap = np.empty((len(actions), 2, 2))
    for j, v in enumerate((velocity, -velocity)):
        for i, a in enumerate(actions):
            gap[i, j] = clocks(xyz, v, a)-LIMIT
    require(np.isfinite(gap).all() and np.isfinite(err).all(), 'C13-F finite')
    return gap, err


def main(out, bank, bank_sha):
    b = check(bank, bank_sha)
    require(b['pins'] == PINS and b['writer'] == B4 and sorted(b['records']) == list(KEYS),
            'C13-F bank')
    gap, err, count = np.empty((90, 34, 2, 2)), np.empty((90, 34)), np.empty(90, int)
    for h, key in enumerate(KEYS[231:]):
        actions, xyz, v = read(bank, key, b['records'][key])
        count[h] = len(xyz)
        gap[h], err[h] = predict(actions, xyz, v)
        if h % 10 == 9:
            print(h+1, flush=True)
    with (out/'data.npz').open('xb') as f:
        np.savez(f, gap=gap, err=err, count=count, missing=count == 0)
    dump(out/'done.json', dict(data=digest(out/'data.npz'), bank=bank_sha))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
