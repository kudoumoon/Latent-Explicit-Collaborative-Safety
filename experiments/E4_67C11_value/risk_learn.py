"""C11-D1. Train-only numerical probes, no file access or development scores.

One input row per history and one vector per action. Only the first len(y)
histories are read. The caller supplies a scene partition and aligned triads.
All validation totals use eligible candidates or eligible rectangles as units.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require


LAMBDAS = (1., .1, .01, .001)
FOLDS = 5
OPTIONS = dict(maxiter=2000, maxls=50, ftol=1e-15, gtol=1e-8)
GRAD_LIMIT = dict(absolute=1e-6, relative=1e-9)


@dataclass(frozen=True)
class Model:
    """Use raw x @ beta + intercept. Only the absolute score is a logit."""
    beta: np.ndarray
    intercept: float


@dataclass(frozen=True)
class Contrasts:
    x: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    pairs: np.ndarray       # per-fold counts, including lone common actions
    rectangles: np.ndarray  # true counts before compression


def _contrasts(x, y, triads, lengths, fold):
    """For n common same-length actions use sqrt(n) times centred arm deltas.

    For arbitrary residuals d after differencing two arms, the sum of
    (d[a]-d[b])**2 over a<b equals n * sum((d-mean(d))**2). This preserves
    both the quadratic training problem and validation SSE for every beta.
    """
    limit = len(y)*y.shape[1]  # three unordered arm pairs per three histories
    dx = np.empty((limit, x.shape[-1]))
    dy = np.empty(limit)
    owner = np.empty(limit, dtype=np.int64)
    pairs = np.zeros(FOLDS, dtype=np.int64)
    rectangles = np.zeros_like(pairs)
    end = 0
    for rows in triads:
        for i, j in combinations(rows, 2):
            f = fold[i]
            actions = np.flatnonzero((y[i] >= 0) & (y[j] >= 0))
            pairs[f] += len(actions)
            if len(actions) < 2:
                continue
            length = lengths[i, actions]
            equal = np.isclose(length[:, None], length, atol=1e-9, rtol=1e-9)
            group = equal.argmax(axis=1)
            require(np.array_equal(equal, group[:, None] == group),
                    'C11 ambiguous length classes')
            for g in np.unique(group):
                a = actions[group == g]
                n = len(a)
                if n < 2:
                    continue
                span = slice(end, end+n)
                dx[span] = x[i, a]-x[j, a]
                dy[span] = y[i, a].astype(np.float64)-y[j, a]
                for z in (dx[span], dy[span]):
                    z -= z.mean(axis=0)
                    z *= np.sqrt(n)
                owner[span] = f
                rectangles[f] += n*(n-1)//2
                end += n
    return Contrasts(dx[:end], dy[:end], owner[:end], pairs, rectangles)


def _standardize(train, *, native_start=None):
    """Standardize an owned copy of the eligible fitting rows in place."""
    m = len(train)
    # Conservative sequential FP64 mean summation error bound. These probe
    # channels have a unit reference scale even when values are close to zero.
    neps = m*np.finfo(np.float64).eps
    gamma = neps/(1.-neps)
    low, high = train.min(axis=0), train.max(axis=0)
    floor = gamma*np.maximum(1., np.maximum(-low, high))
    centre = train.mean(axis=0)
    train -= centre
    std = np.sqrt(np.einsum('ij,ij->j', train, train)/m)
    require(np.isfinite(std).all(), 'C11 training scale')
    active = std > floor
    inv = np.divide(1., std, where=active, out=np.zeros_like(std))
    if native_start is not None:
        require(0 <= native_start <= len(inv), 'native column start')
        inv[native_start:] = active[native_start:]
    train *= inv
    audit = dict(gamma=float(gamma), frozen=int((~active).sum()),
                 constant=int((low == high).sum()),
                 near_constant=int(((low != high) & ~active).sum()),
                 frozen_indices=np.flatnonzero(~active).tolist(),
                 min_active_std=float(std[active].min()) if active.any() else None)
    return centre, inv, audit


def _logistic(x, y, penalty):
    """Mean binary log loss plus penalty/2 times squared standardised slope."""
    def objective(w):
        s = x @ w[:-1]+w[-1]
        loss = np.logaddexp(0., (1.-2.*y)*s).mean() + .5*penalty*(w[:-1] @ w[:-1])
        residual = expit(s)-y
        grad = np.empty_like(w)
        grad[:-1] = x.T @ residual/len(y) + penalty*w[:-1]
        grad[-1] = residual.mean()
        return loss, grad

    require(0 < y.sum() < len(y), 'C11 absolute training needs both classes')
    start = np.zeros(x.shape[1]+1)
    start[-1] = np.log(y.sum()/(len(y)-y.sum()))
    opt = minimize(objective, start, method='L-BFGS-B', jac=True, options=OPTIONS)
    require(opt.success, f'C11 logistic failed at lambda={penalty}: {opt.message}')
    loss, grad = objective(opt.x)
    peak = float(np.max(np.abs(grad)))
    require(np.isfinite(loss) and peak <= GRAD_LIMIT['absolute'],
            f'C11 logistic stationarity at lambda={penalty}: {peak}')
    return opt.x[:-1], opt.x[-1], dict(iterations=int(opt.nit), evaluations=int(opt.nfev),
                                       termination=str(opt.message), objective=float(loss),
                                       grad_inf=peak)


def _ridge(x, y, count, penalties):
    """Half mean squared rectangle error plus penalty/2 times squared slope."""
    require(count > 0, 'C11 no training rectangles')
    zero = not x.any()  # Three identical aligned arms give zero design exactly.
    if not zero:
        gram = x.T @ x/count
        rhs = x.T @ y/count
    for penalty in penalties:
        if zero:
            w = np.zeros(x.shape[1])
        else:
            system = gram.copy()
            system.flat[::len(gram)+1] += penalty
            w = solve(system, rhs, assume_a='pos')
        r = x @ w-y
        loss = .5*((r @ r)/count + penalty*(w @ w))
        peak = float(np.max(np.abs(x.T @ r/count + penalty*w)))
        require(np.isfinite(loss) and peak <= GRAD_LIMIT['relative'],
                f'C11 ridge stationarity at lambda={penalty}: {peak}')
        yield penalty, w, dict(objective=float(loss), grad_inf=peak, zero_design=zero)


def _export_error(raw, standard):
    require(np.allclose(raw, standard, rtol=1e-10, atol=1e-10), 'C11 raw coefficient export')
    return float(np.max(np.abs(raw-standard)))


def fit(x, y, triads, lengths, fold, *, native_start=None):
    """Return ({'absolute': Model, 'relative': Model}, JSON-compatible audit).

    Labels are 0/1 and -1 for ineligible cells. The five folds are assigned at
    scene level upstream. Refit each winning penalty on all training scenes.
    Each solver starts afresh at every penalty and fold.
    """
    require(x.ndim == 3 and x.dtype == np.float64 and x.shape[2] > 0
            and lengths.shape == x.shape[:2] and y.shape == x[:len(y)].shape[:2]
            and y.dtype.kind in 'iu' and np.isin(y, [-1, 0, 1]).all(), 'C11 design and labels')
    x, lengths = x[:len(y)], lengths[:len(y)]
    require(np.isfinite(x).all() and np.isfinite(lengths).all() and (lengths >= 0).all()
            and not ((lengths == 0) & (y >= 0)).any(), 'C11 features, lengths or stop labels')
    require(triads.shape == (len(y)//3, 3) and triads.dtype.kind in 'iu'
            and np.array_equal(np.sort(triads.ravel()), np.arange(len(y)))
            and (lengths[triads] == lengths[triads[:, :1]]).all(), 'C11 triad alignment')
    require(fold.shape == (len(y),) and fold.dtype.kind in 'iu'
            and np.array_equal(np.unique(fold), np.arange(FOLDS))
            and (fold[triads] == fold[triads[:, :1]]).all(), 'C11 scene folds')
    rect = _contrasts(x, y, triads, lengths, fold)
    rows, acts = np.nonzero(y >= 0)
    audit = dict(candidates=len(rows), pairs=int(rect.pairs.sum()),
                 rectangles=int(rect.rectangles.sum()), grid=list(LAMBDAS),
                 optimizer=dict(OPTIONS), grad_limit=dict(GRAD_LIMIT), folds=[])
    totals = {name: np.zeros(len(LAMBDAS)) for name in GRAD_LIMIT}

    def train(held, grid):
        use = fold[rows] != held
        keep = rect.fold != held
        count = int(rect.rectangles[np.arange(FOLDS) != held].sum())
        raw = x[rows[use], acts[use]]
        target = y[rows[use], acts[use]]
        require(len(raw) > 0, 'C11 no training candidates')
        design = raw.copy()
        centre, inv, scaling = _standardize(design, native_start=native_start)
        stats = dict(candidates=len(raw), rectangles=count, scale=scaling,
                     absolute=[], relative=[])
        models = {}
        vx = x[rows[~use], acts[~use]]
        vy = y[rows[~use], acts[~use]]
        if native_start is not None and native_start < x.shape[2]:
            scaling['native_start'] = native_start
            scaled = (vx[:, native_start:]-centre[native_start:])*inv[native_start:]
            scaling['validation_peak'] = float(abs(scaled).max()) if len(scaled) else None
            require(not len(scaled) or abs(scaled).max() <= 2.00000001, 'bounded D0 range')
        for k, penalty in enumerate(grid['absolute']):
            w, b, info = _logistic(design, target, penalty)
            beta = w*inv
            if native_start is not None and native_start < x.shape[2]:
                block = design[:, native_start:]
                std = np.sqrt(np.einsum('ij,ij->j', block, block)/len(block))
                slack = penalty*abs(w[native_start:])-std-info['grad_inf']
                require(float(slack.max()) <= 1e-12, 'D2 logistic coefficient inequality')
                info['max_slack'] = float(slack.max())
            intercept = float(b-centre @ beta)
            info['max_export_error'] = _export_error(raw @ beta+intercept, design @ w+b)
            if held is not None:
                loss = np.logaddexp(0., (1.-2.*vy)*(vx @ beta+intercept)).sum()
                info['validation_sum'] = float(loss)
                totals['absolute'][k] += loss
            else:
                models['absolute'] = Model(beta, intercept)
            stats['absolute'].append(dict(penalty=penalty, **info))
        del raw, design, vx
        raw_diff = rect.x[keep]
        diff = raw_diff*inv
        valid = rect.x[~keep]
        for k, (penalty, w, info) in enumerate(_ridge(diff, rect.y[keep], count, grid['relative'])):
            beta = w*inv
            info['max_export_error'] = _export_error(raw_diff @ beta, diff @ w)
            if held is not None:
                r = valid @ beta-rect.y[~keep]
                loss = r @ r
                info['validation_sum'] = float(loss)
                totals['relative'][k] += loss
            else:
                models['relative'] = Model(beta, 0.)
            stats['relative'].append(dict(penalty=penalty, **info))
        return models, stats

    for held in range(FOLDS):
        _, stats = train(held, dict.fromkeys(totals, LAMBDAS))
        stats.update(held=held, validation_candidates=int((fold[rows] == held).sum()),
                     validation_pairs=int(rect.pairs[held]),
                     validation_rectangles=int(rect.rectangles[held]))
        audit['folds'].append(stats)
    require(all(np.isfinite(s).all() for s in totals.values()), 'C11 validation losses')
    audit['pooled'] = dict(absolute=(totals['absolute']/len(rows)).tolist(),
                           relative=(totals['relative']/audit['rectangles']).tolist())
    # argmin returns the first minimizer in the descending grid.
    best = {name: LAMBDAS[int(np.argmin(values))] for name, values in totals.items()}
    audit['selected'] = best
    models, audit['final'] = train(None, {name: (penalty,) for name, penalty in best.items()})
    return models, audit
