"""Separate a physical recheck prediction from the measured decision update."""
import numpy as np

from .safemove import require

STATES = ('PASS', 'REJECT', 'UNKNOWN')


def opportunity(base, known, blocked):
    """Unit value per resolved unknown or corrected action, conditional on valid proofs."""
    require(base.shape == known.shape == blocked.shape and np.isin(base, STATES).all()
            and all(np.isfinite(v).all() and ((0 <= v) & (v <= 1)).all()
                    for v in (known, blocked)), 'conditional reply')
    return known*np.where(base == 'PASS', blocked, np.where(base == 'REJECT', 1.-blocked, 1.))


def adjudicate(previous, measured, keep):
    """Pure snapshot query. Unknown replies cannot reinstate expired evidence."""
    require(previous.shape == measured.shape == keep.shape and keep.dtype == bool
            and np.isin(previous, STATES).all() and np.isin(measured, STATES).all(),
            'decision states')
    pending = np.where(keep, previous, 'UNKNOWN')
    return pending, np.where(measured != 'UNKNOWN', measured, pending)


def inclusion_by_group(score, groups, budget):
    """Exact marginals for a shared query. Never rank across different training folds."""
    require(score.shape == groups.shape and score.ndim == 1 and len(score)
            and np.isfinite(score).all() and np.issubdtype(groups.dtype, np.integer)
            and isinstance(budget, int) and budget > 0, 'batch')
    weight = np.zeros_like(score, dtype=float)
    for group in np.unique(groups):
        inside = groups == group
        require(budget <= inside.sum(), 'over budget')
        cut = np.sort(score[inside])[-budget]
        win, tied = inside & (score > cut), inside & (score == cut)
        weight[win] = 1.
        weight[tied] = (budget-win.sum())/tied.sum()
        require(abs(weight[inside].sum()-budget) < 1.e-10, 'selection')
    return weight
