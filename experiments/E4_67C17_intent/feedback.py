"""C17-A. Two readouts supervised by physical responses, without simulated outcomes."""
import numpy as np

from wms.safemove import require

MODES = ('action', 'E', 'H', 'Z', 'RGB', 'opposite_H')
LENGTH = (.4, .6, .8)


def logistic(x):
    return np.exp(-np.logaddexp(0., -x))


def matrix(x, state):
    avg, sd = state[:2]
    return np.concatenate([np.ones((*x.shape[:-1], 1)), (x-avg)/sd], axis=-1)


def fit(x, y):
    """Summed binomial loss with unit L2 on slopes. No balancing or validation fitting."""
    require(x.shape[:-1] == y.shape and y.dtype == bool and y.any() and not y.all()
            and np.isfinite(x).all(), 'training population')
    x = x.reshape(y.size, -1)
    y = y.ravel()
    avg, sd = x.mean(0), x.std(0)
    sd[np.ptp(x, axis=0) == 0] = 1.0
    design = matrix(x, (avg, sd))
    beta = np.zeros(design.shape[-1])
    reg = np.diag(np.r_[0., np.ones(len(avg))])
    for _ in range(100):
        v = design @ beta
        p = logistic(v)
        grad = design.T @ (p-y) + reg @ beta
        if np.linalg.norm(grad, ord=np.inf) < 1e-7:
            return avg, sd, beta
        hess = design.T @ ((p*(1-p))[:, None]*design) + reg
        step = np.linalg.solve(hess, grad)
        # Bound the maximum logit displacement during the Newton update.
        beta -= step / max(1., np.abs(design @ step).max()/5.)
    raise ValueError('nonconvergent physical readout')


def predict(state, x):
    require(np.isfinite(x).all() and (state[1] > 0).all(), 'invalid readout input')
    return np.maximum.accumulate(logistic(matrix(x, state) @ state[2]), axis=-1)


def features(old_gap, old_count, coarse, visual=None, action_only=False):
    """Each row describes one direction. Final two axes are tile and nested prefix.

    No PASS/REJECT flag enters the readouts. Short prefix predictions access only
    current/shorter sweeps. The fixed search window is shared by that direction.
    """
    require(old_gap.shape == old_count.shape == coarse.shape and old_gap.shape[-2] == 9
            and 1 <= old_gap.shape[-1] <= len(LENGTH) and (old_count >= 0).all()
            and (coarse >= 0).all(), 'support axes')
    length = np.broadcast_to(LENGTH[:old_gap.shape[-1]], old_gap.shape)
    risk = [length[..., 0, :]]
    tile = [length]
    if not action_only:
        for grid in (old_count, coarse):
            mass = grid.sum(-2)
            risk.extend([mass > 0, np.log1p(mass)])
            tile.extend([grid > 0, np.log1p(grid)])
        g = old_gap.min(-2)
        risk.extend([g, np.abs(g)])
        tile.extend([old_gap, np.abs(old_gap)])
    if visual is not None:
        require(visual.shape == old_gap.shape[:-1] and not action_only, 'history alignment')
        grid = np.broadcast_to(visual[..., None], length.shape)
        tile.extend([grid, grid*(old_count > 0)])
        for v in (grid[..., 4, :], grid.max(-2), grid.min(-2)):
            risk.extend([v, v*(old_count.sum(-2) > 0)])
    return np.stack(risk, -1), np.stack(tile, -1)


def read(states, x):
    """Independent risk and per-address witness scores. The latter are not exclusive."""
    risk, tile = (predict(s, z) for s, z in zip(states, x, strict=True))
    return risk, tile


def nominate(risk, tile, old_count, base):
    """On a PASS, keep two independent ways to ask for physical review."""
    require(tile.shape == old_count.shape and base.shape == risk.shape == tile.shape[:-2]+(
        tile.shape[-1],) and np.isfinite(risk).all() and np.isfinite(tile).all()
        and ((risk >= 0) & (risk <= 1)).all() and ((tile >= 0) & (tile <= 1)).all()
        and np.isin(base, ['PASS', 'UNKNOWN', 'REJECT']).all(), 'nomination')
    support = (old_count > 0).any(-2)
    alert = risk >= .5
    return dict(alert=alert, conflict=support & (base == 'PASS'),
                request=(base == 'PASS') & (alert | support), rank=tile.argmax(-2))


def certify(base, request, strict_hit, applicable):
    """Only measured penetration under verified applicability can add a veto."""
    require(base.shape == request.shape == strict_hit.shape == applicable.shape
            and all(z.dtype == bool for z in (request, strict_hit, applicable))
            and np.isin(base, ['PASS', 'UNKNOWN', 'REJECT']).all(), 'review response')
    return np.where(request & strict_hit & applicable, 'REJECT', base)
