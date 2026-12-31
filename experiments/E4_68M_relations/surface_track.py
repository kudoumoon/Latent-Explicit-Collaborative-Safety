"""M17. OUT PREP DENSITY. Line transport for a single upright moving face.

No labels, material ids, future frames or paired history during inference.
Motion alerts are not clearance certificates.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68F_relations.relook import motion_basis
from experiments.E4_68G_relations.feedback import seal
from . import material_sweep as ms, ray_motion, signature_targets
from .curve_fit import pinned
from .rigid_oracle import PUBLIC, TOL

BAND = .005
STAMPS = (0, 12, 18, 24)
ARMS = ('hy', 'geometry', 'shifted')
METHODS = ('equal', *ARMS, 'static', 'parallel', 'recent')
SEEDS = (6801, 6802, 6803)


def candidates(z):
    """Only real, positive observations are eligible."""
    check(z.ndim == 2 and len(z) == 25 and np.isfinite(z).all() and (z >= 0).all(),
          'expected stationary depth history')
    ok = z > 0.
    close = ok & (z.max(0)-z > TOL)
    delta = np.diff(z, axis=0)
    run = (ok[:-2] & ok[1:-1] & ok[2:] &
           (((delta[:-1] > TOL) & (delta[1:] > TOL)) |
            ((delta[:-1] < -TOL) & (delta[1:] < -TOL))))
    smooth = np.concatenate([run[:1], run, run[-1:]])
    return close | smooth


def fit_line(points, weights):
    """Two-point consensus then one weighted total least squares refit."""
    check(points.shape == (len(weights), 2) and np.isfinite(points).all()
          and np.isfinite(weights).all() and (weights >= 0).all(), 'line data')
    i, j = np.triu_indices(len(points), 1)
    v = points[j]-points[i]
    scale = np.linalg.norm(v, axis=1)
    use = (scale > 1.e-10) & (weights[i] > 0.) & (weights[j] > 0.)
    if not use.any():
        return None
    v = v[use] / scale[use, None]
    normals = np.stack((-v[:, 1], v[:, 0]), axis=1)
    values = (normals*points[i[use]]).sum(1)
    best, chosen = -1., None
    for start in range(0, len(v), 1024):
        idx = slice(start, start+1024)
        inside = np.abs(normals[idx] @ points.T-values[idx, None]) <= BAND
        scores = inside.astype(float) @ weights
        p = np.argmax(scores)
        if scores[p] > best:
            best, chosen = scores[p], inside[p]
    w = weights * chosen
    w /= w.sum()
    origin = w @ points
    diff = points-origin
    vals, vecs = np.linalg.eigh((diff*w[:, None]).T @ diff)
    if vals[1]-vals[0] <= 1.e-18:
        return None
    n = vecs[:, 0]
    return np.r_[n, n @ origin]


def transport(now, old):
    """Row rotation and shift from now to old about their line intersection."""
    n, a = now[:2], now[2]
    if n @ old[:2] < 0:
        old = -old
    m, b = old[:2], old[2]
    u, v = np.array([-n[1], n[0]]), np.array([-m[1], m[0]])
    rotation = np.outer(n, m)+np.outer(u, v)
    # Resolve translation in the old line frame, no division by sin(theta).
    shift = (b-a)*m - (u @ m)*(a+b)/(1.+n @ m)*v
    return rotation, shift


def predict(points, lines, basis, parallel=False):
    uv = points @ basis
    track = [points]
    for line in lines[-2::-1]:
        r, shift = transport(lines[-1], line)
        if parallel:
            r = np.eye(2)
            shift = (line[2]-line[:2] @ uv.mean(0))*line[:2]
        projected = (uv-shift) @ r.T
        track.append(points+(projected-uv) @ basis.T)
    return np.stack(track, 1)


def solve(z, rays, action, votes):
    """A single history. Missing lines remain unresolved, including in the summary."""
    basis = motion_basis(action)
    support = candidates(z)
    x = z[list(STAMPS), :, None]*rays
    flat = x @ basis
    w = np.ones(len(rays))
    masks = support[list(STAMPS)]
    earlier = [fit_line(p[k], w[k]) for p, k in zip(flat[:3], masks[:3])]
    data = dict(candidates=masks)
    states = {}
    for name, weight in dict(equal=w, **votes).items():
        current = fit_line(flat[-1, masks[-1]], weight[masks[-1]])
        lines = np.array([v if v is not None else np.full(3, np.nan)
                          for v in (*earlier, current)])
        selected = masks[-1] & (np.abs(flat[-1] @ lines[-1, :2]-lines[-1, 2]) <= BAND)
        data[name+'__lines'] = lines
        for m in ([name, 'static', 'parallel', 'recent'] if name == 'equal' else [name]):
            ok = selected.copy()
            if m == 'recent':
                ok &= z[18] > 0.
            hit = np.zeros((len(action), len(z.T)), bool)
            if not support.any() and (z > 0.).all():
                states[m] = 'no_change'
            elif not support.any():
                states[m] = 'incomplete'
            elif not ok.any() or (m not in ('static', 'recent') and not np.isfinite(lines).all()):
                states[m] = 'unresolved'
            elif m not in ('static', 'parallel', 'recent') and np.any(
                    np.abs(lines[:3, :2] @ lines[-1, :2]) <= 16*np.finfo(float).eps):
                states[m] = 'orthogonal'
            else:
                states[m] = 'tracked'
                now = x[-1, ok]
                if m == 'static':
                    path = np.repeat(now[:, None], 4, axis=1)
                elif m == 'recent':
                    path = now[:, None] + 4*(now-x[2, ok])[:, None]*ms.TIMES[None, :, None]
                else:
                    path = predict(now, lines, basis, parallel=m == 'parallel')
                check(np.isfinite(path).all(), 'point path')
                hit[:, ok] = ms.sweep(path, action).T < -TOL
            data[m+'__available'] = states[m] in ('no_change', 'tracked')
            data[m+'__centres'] = ok
            data[m+'__hit'] = hit
    return data, states


def read_votes(folder, meta):
    results = {}
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            name = f'{arm}_{seed}.npz'
            check(digest(folder/name) == meta['files'][name], 'vote archive')
            with np.load(folder/name) as bank:
                w = bank['vote']
                check(w.shape == (39, 3, 1560) and (w >= 0).all()
                      and not w[~bank['available']].any() and
                      np.allclose(w.sum(-1), 1., rtol=0., atol=1.e-10), 'sum over present')
                rows.append(w)
        results[arm] = np.mean(rows, axis=(0, 2))
    return results


def main(out, prep, density):
    sha = pinned(out, density)
    check(sha == 'ed2c299d5998f8f4759c2204a9b85e2faecdf17c4729dcf7ed3f73df0d0f28d1'
          and digest(prep/'public.npz') == PUBLIC, 'edition')
    votes = read_votes(density, json.loads((density/'done.json').read_bytes()))
    with np.load(prep/'public.npz') as public:
        sensor = ray_motion.estimate(public)
        z = public['z'][:, 24:49].reshape(39, 25, 1560).astype(float)
        y, x = np.divmod(np.arange(1560), 52)
        uv = np.stack((12*x+6, 12*y+6, np.ones_like(x)), axis=-1)
        rays = uv @ np.linalg.inv(public['k'].astype(float)).transpose(0, 2, 1)
    check(np.allclose(z[:, -1, :, None]*rays, sensor.point, rtol=0., atol=1.e-12),
          'terminal coordinates')
    rows, status = [], []
    for h in range(len(z)):
        row, state = solve(z[h], rays[h], sensor.action[h], {k: v[h] for k, v in votes.items()})
        rows.append(row)
        status.append(state)
        print(h, state, flush=True)
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    saved = signature_targets.save(out, 'cases.npz', **arrays)
    seal(out, methods=METHODS, density=sha, public=PUBLIC, files={'cases.npz': saved},
         band=BAND, tol=TOL, script=digest(Path(__file__)), states=status,
         frames=[t+24 for t in STAMPS], scope='F3 stationary development only')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
