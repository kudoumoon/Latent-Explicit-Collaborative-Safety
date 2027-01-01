"""M50. Learn whether a local group contains a physical witness.
No component IDs, instance labels, or candidate indices enter a feature.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .leverage import check

RADIUS = .2
BLOCKS = {'peak': 1, 'count': 2, 'point': 12, 'relation': 19, 'full': 25,
          'reversed': 19, 'wrong': 25}


def groups(bits, xyz, width=52):
    """Four-neighbour graph of supported rays at the current, observed time."""
    check(bits.ndim == 1 and bits.dtype == bool and xyz.shape == (len(bits), 3)
          and len(bits) % width == 0 and width > 1, 'grid size')
    unseen = set(np.flatnonzero(bits).tolist())
    for first in np.flatnonzero(bits).tolist():
        if first not in unseen:
            continue
        unseen.remove(first)
        stack, component, edges = [first], [], []
        while stack:
            i = stack.pop()
            component.append(i)
            for j in (i-width, i+width, i-1, i+1):
                if not 0 <= j < len(bits) or not bits[j]:
                    continue
                if abs(i-j) == 1 and i//width != j//width:
                    continue
                if np.linalg.norm(xyz[i]-xyz[j]) > RADIUS:
                    continue
                if i < j:
                    edges.append((i, j))
                if j in unseen:
                    unseen.remove(j)
                    stack.append(j)
        sites = np.array(sorted(component))
        yield sites, np.searchsorted(sites, np.asarray(edges, dtype=int).reshape(-1, 2))


def relation(xyz, motion, edges):
    if not len(edges):
        check(len(xyz) == 1, 'isolated')
        return np.zeros(7)
    i, j = edges.T
    current = xyz[i]-xyz[j]
    change = motion[:, i]-motion[:, j]
    stretch = np.linalg.norm(change+current, axis=-1)-np.linalg.norm(current, axis=-1)
    return np.r_[1., np.linalg.norm(change, axis=-1).mean(1), np.abs(stretch).mean(1)]


def features(loc, edges, xyz, prior, depth, delta, concentration, appearance, wrong):
    m = delta[:, loc].astype(float)
    p, d = prior[loc], depth[loc]
    point = np.r_[p.max(), np.log1p(len(p)), p.mean(), p.std(), d.max(), d.mean(),
                  np.linalg.norm(m, axis=-1).mean(1), concentration[:, loc].mean(1)]
    r = relation(xyz[loc], m, edges)
    rev = relation(xyz[loc], m[:, ::-1], edges)
    return np.concatenate((point, r, appearance[:, loc].mean(1).ravel(), rev,
                           wrong[:, loc].mean(1).ravel()))


def select(x, mode):
    check(x.ndim == 2 and x.shape[1] == 38 and mode in BLOCKS, 'feature block')
    if mode == 'reversed':
        return np.c_[x[:, :12], x[:, 25:32]]
    if mode == 'wrong':
        return np.c_[x[:, :19], x[:, 32:38]]
    return x[:, :BLOCKS[mode]]


def target(active, lo, hi):
    """Ambiguous activity stays unknown unless another site certifies penetration."""
    check(np.all(lo[active] <= hi[active]), 'physical intervals')
    if (hi[active] < -.001).any():
        return 1
    if (lo[active] < -.001).any():
        return -1
    return 0


def mass(history):
    _, idx, count = np.unique(history, return_inverse=True, return_counts=True)
    return 1./(len(count)*count[idx])


def fit(x, y, history):
    check(len(x) == len(history) == len(y) and set(np.unique(y)) == {0, 1}
          and np.isfinite(x).all(), 'training values')
    w = mass(history)
    mean = w @ x
    scale = np.sqrt(w @ (x-mean)**2)
    keep = np.ptp(x, axis=0) > 0
    check((scale[keep] > 0).all(), 'nonconstant columns')
    scaled = (x[:, keep]-mean[keep])/scale[keep]

    def objective(theta):
        z = scaled @ theta[1:]+theta[0]
        residual = w*(expit(z)-y)
        loss = w @ np.logaddexp(0., z*(1.-2*y))+.0005*(theta[1:] @ theta[1:])
        grad = np.r_[residual.sum(), scaled.T @ residual+.001*theta[1:]]
        return loss, grad

    ans = minimize(objective, np.zeros(1+scaled.shape[1]), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=200, ftol=1.e-13, gtol=1.e-9))
    check(ans.success and np.isfinite(ans.x).all() and np.linalg.norm(ans.jac) < 1.e-5,
          'fit did not converge '+str(ans.message))
    coef = np.zeros(x.shape[1])
    coef[keep] = ans.x[1:]/scale[keep]
    theta = np.r_[ans.x[0]-mean @ coef, coef]
    check(np.allclose(x @ coef+theta[0], scaled @ ans.x[1:]+ans.x[0], atol=1.e-9, rtol=1.e-9),
          'coefficient conversion')
    return theta, dict(iterations=int(ans.nit), grad=float(np.linalg.norm(ans.jac)),
                       objective=float(ans.fun), columns=int(keep.sum()))


def collapse(prob, h, a, n):
    """Maximum within one action only. Keep the first tied group for the witness."""
    check(prob.shape == h.shape == a.shape and np.isfinite(prob).all() and
          ((0 <= prob) & (prob <= 1)).all() and (h >= 0).all() and (h < n).all() and
          (a >= 0).all() and (a < 34).all(), 'scores')
    peak = np.zeros((n, 34))
    np.maximum.at(peak, (h, a), prob)
    winners = np.full(peak.shape, len(prob), dtype=int)
    ix = np.flatnonzero(peak[h, a] == prob)
    np.minimum.at(winners, (h[ix], a[ix]), ix)
    winners[winners == len(prob)] = -1
    return peak, winners
