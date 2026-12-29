"""C11-B3. Fit an additive history correction to frozen last-frame logits."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require
from .risk_learn import GRAD_LIMIT, OPTIONS, _export_error

PENALTY = .01


def fit(x, y, base):
    """Return raw slopes and a JSON audit. Predict with base + x @ beta.

    Fit on eligible training rows only. Without centring or an intercept, any
    empty response contributes exactly zero, including at prediction time.
    """
    require(x.ndim == 2 and x.dtype == np.float64 and min(x.shape) > 0
            and np.isfinite(x).all(), 'C11 offset design')
    n, p = x.shape
    require(y.shape == (n,) and y.dtype.kind in 'iuf' and np.isin(y, [0, 1]).all()
            and 0 < np.count_nonzero(y) < n, 'C11 offset needs both binary classes')
    require(base.shape == (n,) and base.dtype == np.float64 and np.isfinite(base).all(),
            'C11 offset base logits')
    target = y.astype(np.float64, copy=False)

    # Scale before squaring so even very small nonzero columns remain active.
    peak = np.maximum(x.max(axis=0), -x.min(axis=0))
    active = peak > 0
    design = x[:, active] / peak[active]
    rms = peak[active] * np.sqrt(np.einsum('ij,ij->j', design, design)/n)
    require(np.isfinite(rms).all() and (rms > 0).all(), 'C11 offset RMS')
    design = x[:, active] / rms

    def objective(w):
        score = base + design @ w
        loss = np.logaddexp(0., (1.-2.*target)*score).mean() + .5*PENALTY*(w @ w)
        grad = design.T @ (expit(score)-target)/n + PENALTY*w
        return loss, grad

    w = np.zeros(len(rms))
    if active.any():
        opt = minimize(objective, w, method='L-BFGS-B', jac=True, options=OPTIONS)
        require(opt.success, f'C11 offset fit failed: {opt.message}')
        w = opt.x
        stats = dict(iterations=int(opt.nit), evaluations=int(opt.nfev),
                     termination=str(opt.message))
    else:
        stats = dict(iterations=0, evaluations=0, termination='no active columns')
    loss, grad = objective(w)
    norm = float(np.max(np.abs(grad), initial=0.))
    require(np.isfinite(loss) and norm <= GRAD_LIMIT['absolute'],
            f'C11 offset stationarity: {norm}')
    beta = np.zeros(p)
    beta[active] = w / rms
    require(np.isfinite(beta).all(), 'C11 offset raw slopes')
    stats.update(candidates=n, penalty=PENALTY, optimizer=dict(OPTIONS),
                 grad_limit=GRAD_LIMIT['absolute'], grad_inf=norm, objective=float(loss),
                 frozen=int((~active).sum()), frozen_indices=np.flatnonzero(~active).tolist(),
                 zero_design=not active.any(), max_export_error=_export_error(x @ beta, design @ w))
    return beta, stats
