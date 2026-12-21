"""Prespecified double-precision diagnostic models. No calibration or search."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check


def normalized(raw, train):
    """Gram of (X - training mean) / training RMS. Test data do not set the scale."""
    centre = raw[:, train].mean(axis=1)
    gram = raw - centre[:, None] - centre[None, :] + centre[train].mean()
    scale = gram.diagonal()[train].mean()
    check(np.isfinite(scale) and scale > 1e-14, "constant training representation")
    return gram / scale


def kernel(gram, train):
    linear = gram[:, train]
    dist = gram.diagonal()[:, None] + gram.diagonal()[train] - 2 * linear
    check(np.isfinite(dist).all() and dist.min() >= -1e-8, "non-Euclidean inputs")
    return 1 + .5 * (linear + np.exp(-.5 * np.maximum(dist, 0)))


def fit(matrix, y):
    """K = L L^T, logits Lw, identity regularizer on w."""
    check(matrix.shape == (len(y), len(y)) and set(y) == {0, 1}, "need both classes")
    factor = np.linalg.cholesky(matrix + np.eye(len(y)) * 1e-9)

    def objective(w):
        logit = factor @ w
        value = (np.logaddexp(0, logit) - y * logit).sum() + .5 * (w @ w)
        return value, factor.T @ (expit(logit) - y) + w

    res = minimize(objective, np.zeros(len(y)), method="L-BFGS-B", jac=True,
                   options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-7})
    check(res.success and np.isfinite(res.fun) and np.isfinite(res.x).all(), str(res.message))
    alpha = solve_triangular(factor.T, res.x, lower=False)
    return alpha, dict(status=int(res.status), message=str(res.message), n=int(res.nit),
                       loss=float(res.fun), grad_max=float(abs(res.jac).max()))


def predict(matrix, alpha):
    """Evaluate identical kernel rows once, avoiding ties broken by BLAS order."""
    rows, inverse = np.unique(matrix, axis=0, return_inverse=True)
    return expit(rows @ alpha)[inverse.reshape(-1)]


def hazards(h):
    check(np.isfinite(h).all() and (h >= 0).all() and (h <= 1).all(), "invalid hazard")
    survival = np.cumprod(1. - h, axis=-1)
    before = np.concatenate([np.ones_like(h[..., :1]), survival[..., :-1]], axis=-1)
    event = np.concatenate([before*h, survival[..., -1:]], axis=-1)
    check(np.allclose(event.sum(-1), 1.), "invalid first event mass")
    return 1. - survival, event
