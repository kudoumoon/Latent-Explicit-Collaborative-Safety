"""L2 logistic probes. Inputs have no group, split, action index or target fields."""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from wms.safemove import require


def actions(a):
    x, z = a[:, :, 0], a[:, :, 2]
    length = np.hypot(x, z)
    s = np.divide(x, length, out=np.zeros_like(x), where=length > 0)
    c = np.divide(z, length, out=np.zeros_like(z), where=length > 0)
    return (np.stack((x, z, length, length**2, s, c, s**2), axis=-1),
            np.stack((np.ones_like(x), s, c, length), axis=-1))


def scale(x, n, per_column=False, replacement=None):
    train = x[:n]
    axes = tuple(range(train.ndim-1))
    mean = np.mean(train, axis=axes)
    delta = train-mean
    if per_column:
        std = delta.std(axis=axes)
        # The intercept covers any constant coordinates. Keep zero variation at zero.
        std = np.where(std == 0, 1., std)
    else:
        std = np.sqrt(np.mean(np.sum(delta**2, axis=-1)))
    require(np.all(np.isfinite(std)) and np.min(std) > 0, 'empty training block')
    if replacement is None:
        return (x-mean)/std
    return (x-mean)/std, (replacement-mean)/std


def cross(x, gate, n, replacement=None):
    """Factored interaction. Orthogonal train-span basis preserves the L2 fit.

    For a wide block only training rows can contribute to the fitted linear
    coefficients. A thin QR of the transposed centered training data expresses
    their span without estimating/choosing a feature rank on development.
    """
    u, v = scale(x, n, replacement=x if replacement is None else replacement)
    if u.shape[1] > n:
        q, _ = np.linalg.qr(u[:n].T, mode='reduced')
        require(np.allclose(u[:n] @ q @ q.T, u[:n], rtol=1e-8, atol=1e-10), 'train span')
        u, v = u @ q, v @ q
    def mul(y):
        return (gate[..., None]*y[:, None, None, :]).reshape(*gate.shape[:2], -1)
    return mul(u), mul(v) if replacement is not None else None


def fit(parts, labels, switches=None):
    """Natural prevalence on eligible training only, no threshold tuning."""
    n = len(labels)
    idx = labels >= 0
    require(np.all(np.isin(labels, [-1, 0, 1])) and set(labels[idx]) == {0, 1}, 'train labels')
    x = np.concatenate(parts, axis=-1)
    require(np.isfinite(x).all() and x.dtype == np.float64, 'design')
    reg = LogisticRegression(C=1., max_iter=1500, tol=1.e-9, solver='lbfgs')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        reg.fit(x[:n][idx], labels[idx])
    def apply(xx):
        scores = xx[n:] @ reg.coef_[0]+reg.intercept_[0]
        check = xx[n:, ::-1] @ reg.coef_[0]+reg.intercept_[0]
        require(np.isfinite(scores).all() and np.allclose(scores, check[:, ::-1],
                                                       atol=1e-10, rtol=0), 'independence')
        return scores
    scored = {'': apply(x)}
    for name, (i, value) in (switches or {}).items():
        swap = list(parts)
        swap[i] = value
        scored[name] = apply(np.concatenate(swap, axis=-1))
    return scored, np.r_[reg.intercept_, reg.coef_.ravel()]


def predict(geo, labels, how, implicit):
    n = len(labels)
    a, gate = actions(geo['actions'])
    base = scale(a, n, per_column=True)
    local, wrong = scale(geo['local'], n, replacement=geo['wrong'])
    def one(key, *parts, switches=None):
        scores, theta = fit([base, *parts], labels, switches)
        return key, {key+tag: value for tag, value in scores.items()}, theta
    if how == 'A':
        fixed = geo['global']
        # Pool pixel counts in linear space before taking the logarithm.
        total = np.log1p(np.expm1(fixed.reshape(len(fixed), 8, 25)).sum(axis=-1))
        yield one('actions')
        yield one('last', scale(geo['last'], n))
        yield one('total_add', np.broadcast_to(scale(total, n)[:, None],
                                               (*a.shape[:2], total.shape[1])))
        yield one('total_x', cross(total, gate, n)[0])
        yield one('grid_x', cross(fixed, gate, n)[0])
        yield one('recent', scale(geo['recent'], n))
        yield one('local', local, switches={'_mirror': (1, wrong)})
        yield 'kinematic', {k: geo[k][n:] for k in ('velocity', 'accel')}, None
    elif how == 'B':
        address = cross(implicit['address'], gate, n)[0]
        yield one('address', local, address)
        for name in ('template_local', 'template_side'):
            yield one(name, local, address, cross(implicit[name], gate, n)[0])
        for key in ('H', 'Z'):
            for tag, alt in [('global', None), ('local', 'shift'), ('shift', None),
                             ('side', 'side_shift'), ('side_shift', None), ('side_global', None)]:
                raw = implicit[key+'_'+tag]
                substitute = None if alt is None else implicit[key+'_'+alt]
                extra, other = cross(raw, gate, n, substitute)
                switches = {} if alt is None else {'_replace': (3, other)}
                yield one(key+'_'+tag, local, address, extra, switches=switches)
    else:
        raise ValueError('unknown stage')
