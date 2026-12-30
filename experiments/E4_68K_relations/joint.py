"""Learn the dependence of two Bernoulli causes with independently frozen margins."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.E4_68F_relations.score import check


def intersection(fixed, active, eta):
    """P11 of the unique 2x2 table with log odds ratio eta, stable at independence."""
    ratio = np.exp(eta)
    d = np.expm1(eta)
    b = 1. + d*(fixed + active)
    # Discriminant = (1 + d(f-a))² + 4 d a (1-f) for positive d.
    rad = np.where(d >= 0, (1+d*(fixed-active))**2 + 4*d*active*(1-fixed),
                   b*b-4*d*ratio*fixed*active)
    check(np.all(rad >= 0), 'Bernoulli margins')
    root = np.sqrt(rad)
    ordinary = 2.*ratio*fixed*active / np.where(b >= 0, b+root, 1.)
    other = (b-root)/(2.*np.where(b < 0, d, 1.))
    return np.where(b >= 0, ordinary, other)


def law(f, a, eta):
    table = np.stack([intersection(1-f, 1-a, eta), intersection(f, 1-a, -eta),
                      intersection(1-f, a, -eta), intersection(f, a, eta)], -1)
    check(np.isfinite(table).all() and table.min() >= 0 and
          np.allclose(table.sum(-1), 1., atol=1.e-10, rtol=0.), 'joint conservation')
    return table


def association(x, fixed, active, yf, ya):
    """Fit only overlap. No feedback from joint training into either marginal."""
    row = yf.astype(np.int64)+2*ya.astype(np.int64)
    x = x.reshape(-1, x.shape[-1])
    trace = []

    def objective(w):
        eta = (x @ w).reshape(fixed.shape)
        table = law(fixed, active, eta)
        check(table.min() > 0, 'saturated cell')
        cell = np.take_along_axis(table, row[..., None], -1)[..., 0]
        loss = -np.log(cell).sum() + .5*(w @ w)
        # Implicit derivative of log(P11 P00 / (P10 P01)).
        d = np.where(yf == ya, -1., 1.) / ((1./table).sum(-1)*cell)
        grad = x.T @ d.ravel()+w
        trace.append(float(loss))
        return loss, grad

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1.e-12, 'maxiter': 150})
    check(fit.success and np.isfinite(fit.x).all(), fit.message)
    return fit.x, trace


def marginal(x, y, pair):
    """Whole-source proper loss plus within-history-bank change supervision."""
    flat = x.reshape(-1, x.shape[-1])
    label = y.astype(float).ravel()
    if pair:
        def contrast(t):
            grouped = t.reshape(-1, 3, *t.shape[1:])
            return (grouped-np.roll(grouped, -1, axis=1)).reshape(t.shape)
        flat = np.vstack([flat, contrast(x).reshape(flat.shape)])
        label = np.r_[label, .5+.5*contrast(y.astype(float)).ravel()]
    trace = []

    def objective(w):
        logit = flat @ w
        loss = np.sum(np.logaddexp(0., logit)-label*logit) + .5*(w @ w)
        trace.append(float(loss))
        return loss, flat.T @ (expit(logit)-label)+w

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1.e-12, 'maxiter': 200})
    check(fit.success and np.isfinite(fit.x).all(), fit.message)
    return fit.x, trace


def refresh(center, drop, purchase):
    """Only an observed contradiction of this segment and time can close the old point."""
    check(center.shape[:-1] == drop.shape[:-1] == purchase.shape and
          center.shape[-1] == 3 and drop.shape[-1] == 2, 'receipt address')
    alive = center.copy()
    alive[..., :2] &= ~(drop & purchase[..., None])
    return alive
