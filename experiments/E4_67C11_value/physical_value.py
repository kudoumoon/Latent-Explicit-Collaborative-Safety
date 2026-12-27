"""B1. Cost-preserving history replacements in a frozen physical readout."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion.design import actions
from wms.safemove import require
from .motion_votes import CELLS, COUNT, STATIC, OUTSIDE, INCOMPLETE, OCCLUDED, DEEPER
from .vote_export import decode
from .risk_learn import _logistic, _standardize

SLOTS = 12
CHANNELS = 7
PENALTY = .01
BANDS = 3


def fixed():
    """12 horizontal strata, rotated slot order. No reference to any history."""
    t, j = np.indices((12, 12))
    c = (j+t) % 12
    row = 12+3*((c+t) % 3)
    col = (52*(2*c+1))//24
    return t*CELLS+row*52+col


def validate(plan):
    a = np.asarray(plan)
    require(a.shape == (12, 12) and a.dtype.kind in 'iu' and (a >= 0).all()
            and (a < COUNT).all() and np.all(a//CELLS == np.arange(SLOTS)[:, None])
            and (np.diff(np.sort(a.astype(np.int64), axis=1), axis=1) > 0).all(), 'memory layout')
    return a.astype(np.int64)


def allowed():
    use = np.ones(COUNT, dtype=bool)
    use[fixed()[:, :-1]] = False
    return use.reshape(SLOTS, CELLS)


def choose(scores):
    require(scores.shape == (12, CELLS) and np.isfinite(scores).all(), 'value scores')
    result = fixed()
    result[:, -1] = np.arange(12)*CELLS + np.where(allowed(), scores, -np.inf).argmax(1)
    return validate(result)


def current(geo):
    a = actions(geo['actions'])[0]
    last = geo['last']
    require(last.shape == (*a.shape[:2], 25), 'last histogram')
    return np.concatenate([a, last], axis=-1)


def response(data, idx):
    """[point, action, channel]. Read only addressed columns of the B0 lookup."""
    votes = decode(data, idx)
    hit = votes['hit']
    matched = votes['supported']
    state = data['state'][idx]
    old = hit[..., STATIC]
    s = state[:, STATIC]
    hidden = np.isin(s, [OUTSIDE, INCOMPLETE, OCCLUDED])
    m = np.arange(9) != STATIC
    moving = hit[..., m]
    z = np.stack([old, matched[..., STATIC], old & (s == DEEPER), old & hidden,
                  moving.mean(-1), matched[..., m].mean(-1),
                  (moving & (state[:, m] == DEEPER)).mean(-1)], axis=-1)
    require(np.isfinite(z).all() and z.shape == (34, len(state), CHANNELS), 'value shape')
    return z.transpose(1, 0, 2)


def collect(data, plan):
    x = response(data, validate(plan).ravel())
    return x.reshape(BANDS, -1, 34, CHANNELS).sum(1).transpose(1, 0, 2).reshape(34, -1)


@dataclass(frozen=True)
class Reader:
    beta: np.ndarray
    intercept: float

    def logit(self, x):
        require(x.shape[-1] == len(self.beta), 'risk coefficients')
        return x @ self.beta + self.intercept

    def predict(self, x):
        return expit(self.logit(x))


def estimate(x, y):
    live = y >= 0
    require(x.shape[:2] == y.shape and np.isfinite(x).all()
            and np.isin(y, [-1, 0, 1]).all(), 'fit panel')
    a, y = x[live].copy(), y[live]
    mu, inv, audit = _standardize(a)
    w, intercept, stats = _logistic(a, y, PENALTY)
    model = Reader(w*inv, float(intercept-mu @ (w*inv)))
    require(np.allclose(model.logit(x[live]), a @ w+intercept, rtol=0., atol=1e-10), 'coefficients')
    return model, dict(scaling=audit, fit=stats, n=len(y), positive=int(y.sum()))


def alternatives(data, model, logit, slot):
    """Exact single-site replacement under the additive pre-sigmoid model."""
    require(logit.shape == (34,) and 0 <= slot < SLOTS, 'query')
    plan = fixed()
    col = plan[slot, -1] % CELLS
    indexes = slot*CELLS+np.arange(CELLS)
    beta = model.beta[-BANDS*CHANNELS:].reshape(BANDS, CHANNELS)[slot//4]
    impact = response(data, indexes) @ beta
    p = expit(logit[None]+(impact-impact[col]))
    require(np.allclose(p[col], expit(logit), atol=1e-12, rtol=0), 'unmodified prediction drift')
    return p
