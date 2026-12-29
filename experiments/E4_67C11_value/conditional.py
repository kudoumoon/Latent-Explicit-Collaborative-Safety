"""C11-D3. Fit one history correction using absolute and within-triad labels."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require
from .offset import PENALTY
from .risk_learn import GRAD_LIMIT, OPTIONS, _export_error


def _strata(y, groups):
    """Index eligible rows by (triad, action). Count even empty strata."""
    valid = y >= 0
    row = np.full(y.shape, -1, dtype=np.intp)
    row[valid] = np.arange(valid.sum())
    arms = row[groups].transpose(0, 2, 1)
    size = (arms >= 0).sum(axis=2)
    positives = (y[groups] == 1).sum(axis=1)
    counts = [[int(((size == m) & (positives == k)).sum()) for k in range(m+1)]
              for m in range(4)]
    target = y[valid]
    terms = []
    for m, k in ((2, 1), (3, 1), (3, 2)):
        cells = arms[(size == m) & (positives == k)]
        ix = cells[cells >= 0].reshape(-1, m)
        # For k=1 choose the positive arm. For k=2 the subset sum is the
        # triad total minus the omitted arm, so choose the sole negative.
        chosen = ix[target[ix] == (1 if k == 1 else 0)]
        terms.append((ix, chosen, 1. if k == 1 else -1.))
    return terms, counts


def _conditional(score, terms, denominator):
    """Mean conditional NLL and derivative w.r.t. eligible logits."""
    loss = 0.
    grad = np.zeros_like(score)
    for ix, chosen, sign in terms:
        delta = sign*(score[ix]-score[chosen, None])
        normalizer = np.logaddexp.reduce(delta, axis=1)
        loss += normalizer.sum()
        # The validated partition puts each eligible cell in at most one term.
        grad[ix] = sign*np.exp(delta-normalizer[:, None])
        grad[chosen] -= sign
    return loss/denominator, grad/denominator


def fit(x, y, base, groups):
    """Return raw slopes for base + x @ beta and a JSON audit.

    Supply training histories only, with 34 aligned actions per history and
    -1 marking excluded cells. The conditional denominator is always 34 times
    the number of triads, including those with no label variation.
    """
    require(x.ndim == 3 and x.shape[1] == 34 and min(x.shape) > 0
            and x.dtype == np.float64 and np.isfinite(x).all(), 'D3 design')
    require(y.shape == x.shape[:2] and y.dtype.kind in 'iuf'
            and np.isin(y, [-1, 0, 1]).all() and (y == 1).any() and (y == 0).any(),
            'D3 needs both binary classes and -1 for excluded cells')
    require(base.shape == y.shape and base.dtype == np.float64 and np.isfinite(base).all(),
            'D3 base logits')
    require(groups.shape == (len(y)//3, 3) and groups.dtype.kind in 'iu'
            and np.array_equal(np.sort(groups.ravel()), np.arange(len(y))), 'D3 triad partition')
    terms, counts = _strata(y, groups)
    denominator = len(groups)*34
    valid = y >= 0
    raw, offset = x[valid], base[valid]
    target = y[valid].astype(np.float64, copy=False)
    n, p = raw.shape

    # Match offset.fit: eligible-row RMS, no centring, freeze only exact zeros.
    peak = np.maximum(raw.max(axis=0), -raw.min(axis=0))
    active = peak > 0
    design = raw[:, active]/peak[active]
    rms = peak[active]*np.sqrt(np.einsum('ij,ij->j', design, design)/n)
    require(np.isfinite(rms).all() and (rms > 0).all(), 'D3 RMS')
    design = raw[:, active]/rms

    def objective(w):
        score = offset + design @ w
        bce = np.logaddexp(0., (1.-2.*target)*score).mean()
        conditional, residual = _conditional(score, terms, denominator)
        residual += (expit(score)-target)/n
        loss = bce + conditional + .5*PENALTY*(w @ w)
        return loss, design.T @ residual + PENALTY*w

    w = np.zeros(len(rms))
    if active.any():
        opt = minimize(objective, w, method='L-BFGS-B', jac=True, options=OPTIONS)
        require(opt.success, f'D3 fit failed: {opt.message}')
        w = opt.x
        stats = dict(iterations=int(opt.nit), evaluations=int(opt.nfev),
                     termination=str(opt.message))
    else:
        stats = dict(iterations=0, evaluations=0, termination='no active columns')
    loss, grad = objective(w)
    norm = float(np.max(np.abs(grad), initial=0.))
    require(np.isfinite(loss) and norm <= GRAD_LIMIT['absolute'], f'D3 stationarity: {norm}')
    beta = np.zeros(p)
    beta[active] = w/rms
    require(np.isfinite(beta).all(), 'D3 raw slopes')
    correction = design @ w
    score = offset + correction
    stats.update(candidates=n, triads=len(groups), conditional_denominator=denominator,
                 informative_groups=sum(len(ix) for ix, _, _ in terms),
                 groups_by_size_and_positives=counts,
                 bce=float(np.logaddexp(0., (1.-2.*target)*score).mean()),
                 conditional=float(_conditional(score, terms, denominator)[0]),
                 regularization=float(.5*PENALTY*(w @ w)), objective=float(loss),
                 penalty=PENALTY, optimizer=dict(OPTIONS), grad_limit=GRAD_LIMIT['absolute'],
                 grad_inf=norm, frozen=int((~active).sum()),
                 frozen_indices=np.flatnonzero(~active).tolist(), zero_design=not active.any(),
                 max_export_error=_export_error(raw @ beta, correction))
    return beta, stats
