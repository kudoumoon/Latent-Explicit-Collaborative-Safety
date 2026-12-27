"""C11-B2. Probe what can be read from positions without fetching old pixels.

Learned writers saw supervision for these same training histories. Their
training addresses are in-sample even though B1 generated targets out of fold.
This linear diagnostic can expose useful address cues, but a negative result
cannot rule out leakage or more complex ways of exploiting the addresses.
"""
import numpy as np

from experiments.E4_67C9_motion.design import actions as action_features
from experiments.E4_67C10_evidence.sparse import TOTAL, TRAIN
from wms.safemove import require
from .physical_value import CELLS, PENALTY, estimate, fixed, validate
from .ray import COLS, ROWS


def _design(plan, current, actions):
    """Each history supplies one shared list. Each action gates only its own row."""
    base = fixed()
    require(plan.shape == (TOTAL, *base.shape) and np.all(plan[:, :, :-1] == base[:, :-1]),
            'B2 fixed address context')
    require(current.shape == (TOTAL, 34, 32) and current.dtype == np.float64
            and np.isfinite(current).all(), 'B2 current features')
    require(actions.shape == (TOTAL, 34, 3) and np.isfinite(actions).all()
            and not actions[..., 1].any() and np.array_equal(current[..., :2], actions[..., ::2]),
            'B2 horizontal action alignment')

    def coordinates(address):
        return np.stack(np.divmod(address % CELLS, COLS), axis=-1)

    chosen = np.stack([validate(row)[:, -1] for row in plan])
    delta = (coordinates(chosen) - coordinates(base[:, -1])) / [ROWS-1, COLS-1]
    # C9 gates are 1, x/L, z/L, L in metres. Both direction terms vanish at STOP.
    gate = action_features(actions.astype(np.float64, copy=False))[1]
    extra = delta[:, None, :, :, None] * gate[:, :, None, None, :]
    return np.concatenate([current, extra.reshape(TOTAL, 34, -1)], axis=-1)


def fit_address(plan, current, actions, y):
    """Fit one writer's address probe on eligible training cells and score all rows."""
    require(y.shape == (TRAIN, 34) and y.dtype.kind in 'iu' and np.isin(y, [-1, 0, 1]).all()
            and (y >= 0).any(), 'B2 training labels')
    x = _design(plan, current, actions)
    stop = (actions[:TRAIN] == 0).all(axis=-1)
    require(not (stop & (y >= 0)).any(), 'B2 labelled stop')
    model, audit = estimate(x[:TRAIN], y)
    logit = model.logit(x)
    require(np.isfinite(logit).all(), 'B2 address logits')
    audit.update(
        beta=model.beta.tolist(), intercept=model.intercept, penalty=PENALTY,
        features=dict(current=32, order=['slot', 'coordinate', 'gate'],
                      coordinate=['(row-fixed_row)/29', '(col-fixed_col)/51'],
                      gate=['1', 'x/L', 'z/L', 'L_m'], stop_direction=[0, 0]),
        diagnostic='Learned writers used supervision on the same training histories. '
                   'Addresses are not cross-fitted. This probe tests usability and cannot '
                   'exclude leakage.')
    return logit, audit
