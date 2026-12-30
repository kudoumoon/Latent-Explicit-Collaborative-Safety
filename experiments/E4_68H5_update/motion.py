"""Directional score changes. Apparent depth flow is not object identity."""
import numpy as np

from experiments.E4_68F_relations import relook as r
from experiments.E4_68H_relations.interval import _half_distances


def describe(depth, rays, actions, deltas=None, backwards=False):
    """Two one-quarter-second velocities, each extrapolated from the same end point.

    Each ray votes once per half and only for signs supported by both windows.
    The mean uses all offered pixels, with zero support on incomplete rays.
    """
    z = np.asarray(depth, float)
    q = z if deltas is None else np.asarray(deltas, float)
    r.check(q.shape == z.shape == (3, len(rays)) and rays.shape[1:] == (2,)
            and np.isfinite(z).all() and np.isfinite(q).all()
            and (z >= 0).all() and (q >= 0).all(), 'depth profiles')
    valid = (q > 0).all(0) & (z > 0).all(0)
    points = z[-1, :, None] * rays
    path = actions[:, None, :]

    def kernel(relative):
        d = _half_distances(points, relative)
        return np.exp(-.5 * (d / r.RADIUS)**2)

    baseline = kernel(path)
    velocities = (-4. if backwards else 4.) * np.diff(q, axis=0)[..., None] * rays
    first, second = [kernel(path - v) - baseline for v in velocities]
    votes = np.stack([np.maximum(0., np.minimum(s*first, s*second))
                      for s in (1., -1.)], axis=2)
    votes[..., ~valid] = 0.
    features = np.stack([votes.max(-1), votes.mean(-1)], axis=-1)
    return features.reshape(len(actions), 8), np.where(
        votes.max(-1) > 0, votes.argmax(-1), -1)


def rays_for(ids, k, basis):
    y, x = np.divmod(ids[:, None], 52)
    yy, xx = np.divmod(np.delete(np.arange(144), 78), 12)
    return r.rays((12*x+xx).ravel(), (12*y+yy).ravel(), k, basis)


def compile_bank(center, raw, ids, intrinsics, action):
    """Only the two explicitly named wrong-history controls use other histories."""
    y, x = np.divmod(np.arange(1560), 52)
    paid = raw[..., np.arange(144) != 78].reshape(len(raw), 3, -1)
    records, peaks = [], []
    for h, (a, z, k, selected) in enumerate(zip(action, center, intrinsics, ids, strict=True)):
        basis = r.motion_basis(a)
        path = a @ basis
        rays = rays_for(selected, k, basis)
        whole = r.rays(12*x+6, 12*y+6, k, basis)
        repeated = np.repeat(z[:, selected], 143, axis=1)
        now = paid[h]
        buy, peak = describe(now, rays, path)
        peaks.append(peak)
        row = dict(center=describe(z, whole, path)[0], measured=buy,
                   reverse=describe(now, rays, path, backwards=True)[0],
                   center_velocity=describe(now, rays, path, deltas=repeated)[0],
                   broadcast=np.broadcast_to(buy.mean(0), buy.shape))
        for n in (1, 2, 3):
            row[f'shift{n}'] = describe(np.roll(now, n*143, axis=1), rays, path)[0]
        for n in (1, 2):
            other = h//3*3 + (h+n)%3
            r.check(np.array_equal(ids[h], ids[other])
                    and np.array_equal(now[-1], paid[other, -1]), 'different slates')
            row[f'wrong{n}'] = describe(paid[other], rays, path)[0]
        records.append(row)
    return {k: np.stack([rec[k] for rec in records]) for k in records[0]}, np.stack(peaks)


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def design(x, offset, labels, paired):
    """Complete triples only. Same-label pairs target a tie, not a negative."""
    r.check(x.shape[:2] == labels.shape == offset.shape and len(x) % 3 == 0,
            'need intact triples')
    result = []
    for m in (x, offset, labels.astype(float)):
        vec = m.reshape(-1, *m.shape[2:])
        if paired:
            group = m.reshape(-1, 3, *m.shape[1:])
            diff = (group - np.roll(group, -1, axis=1)).reshape(vec.shape)
            vec = np.concatenate([vec, .5+.5*diff if len(result) == 2 else diff])
        result.append(vec)
    return result


def solve(x, offset, labels, paired=True):
    """Strictly convex logistic loss, unit L2. Newton with Armijo backtracking."""
    a, b, y = design(x, offset, labels, paired)
    coef = np.zeros(a.shape[1], dtype=float)
    history = []
    for _ in range(60):
        score = b + a @ coef
        p = sigmoid(score)
        grad = a.T @ (p - y) + coef
        norm = float(np.linalg.norm(grad, ord=np.inf))
        value = np.sum(np.logaddexp(0., score) - y*score) + .5*(coef @ coef)
        history.append([float(value), norm])
        r.check(np.isfinite(norm + value), 'nonfinite optimizer')
        if norm < 1e-8:
            return coef, history
        curvature = (a.T * (p*(1.-p))) @ a + np.eye(a.shape[1])
        step = np.linalg.solve(curvature, grad)
        for scale in 2.**-np.arange(36):
            trial = coef - scale*step
            z = b + a @ trial
            loss = np.sum(np.logaddexp(0., z) - y*z) + .5*(trial @ trial)
            if loss <= value - 1e-4*scale*(grad @ step) + 1.e-12:
                coef = trial
                break
        else:
            raise ArithmeticError('descent failed')
    raise ArithmeticError('no convergence')
