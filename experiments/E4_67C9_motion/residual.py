"""Motion-source correction on top of scene-cross-fitted C9-A local logits.

For history i, D[j,a] is the observed track's acceleration-minus-velocity
overlap in metres on candidate a. X[j] represents that same historical source.
A learned source scalar changes a candidate's logit only through D[j,a].
No source identity or paired branch enters the readout.
"""
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require
from .design import actions, fit, scale


class SourceResult(NamedTuple):
    scores: np.ndarray       # held-out logits, no thresholding
    w: np.ndarray            # coefficient intercept then raw feature weights
    coeff: list              # list of one scalar per source for each input history
    applicable: np.ndarray   # at least one contributing track supplied, per history


def scene_folds(scenes):
    """Fixed five-way assignment by sorted training scene, independent of labels."""
    ids = np.asarray(scenes)
    require(ids.ndim == 1 and ids.dtype.kind in 'iuUS', 'scene identifiers')
    names, rank = np.unique(ids, return_inverse=True)
    require(len(names) >= 5, 'need five different training scenes')
    return rank % 5


def _labels(labels):
    y = np.asarray(labels)
    require(y.ndim == 2 and np.isin(y, [-1, 0, 1]).all()
            and (y == 0).any() and (y == 1).any(), 'training labels')
    return y


def train_offset(geo, labels, scenes):
    """Return out-of-fold train then full-fit dev local logits in input order."""
    y = _labels(labels)
    n, m = y.shape
    fold = scene_folds(scenes)
    a = np.asarray(geo['actions'], dtype=np.float64)
    local = np.asarray(geo['local'], dtype=np.float64)
    require(n == len(fold) and a.shape == (len(a), m, 3) and len(a) > n
            and local.ndim == 3 and local.shape[:2] == a.shape[:2]
            and np.isfinite(a).all() and np.isfinite(local).all(), 'offset panel')
    raw = actions(a)[0]
    out = np.empty(a.shape[:2], dtype=np.float64)

    def apply(learn, query):
        order = np.r_[learn, query]
        blocks = [scale(raw[order], len(learn), per_column=True),
                  scale(local[order], len(learn))]
        scores, _ = fit(blocks, y[learn])
        out[query] = scores['']

    for k in range(5):
        apply(np.flatnonzero(fold != k), np.flatnonzero(fold == k))
    apply(np.arange(n), np.arange(n, len(a)))
    return out


def _arrays(offset, D, X, n_train):
    b = np.asarray(offset, dtype=np.float64)
    require(b.ndim == 2 and b.shape[1] > 0 and np.isfinite(b).all()
            and 0 <= n_train < len(b) and len(b) == len(D) == len(X), 'offset and source count')
    d = [np.asarray(v, dtype=np.float64) for v in D]
    x = [np.asarray(v, dtype=np.float64) for v in X]
    require(all(v.ndim == 2 and v.shape[1] == b.shape[1] and np.isfinite(v).all()
                for v in d), 'candidate differences')
    require(all(z.ndim == 2 and z.shape == (len(v), x[0].shape[1]) and np.isfinite(z).all()
                for v, z in zip(d, x)), 'source features')
    return b, d, x


def source_predict(offset, D, X, w, *, n_train=231):
    """Frozen readout. For a pure dev batch pass n_train=0. Never refit scaling."""
    b, d, x = _arrays(offset, D, X, n_train)
    beta = np.asarray(w, dtype=np.float64)
    require(beta.shape == (1+x[0].shape[1],) and np.isfinite(beta).all(), 'frozen weights')
    coeff = [beta[0] + z @ beta[1:] for z in x]
    scores = b[n_train:].copy()
    available = np.array([len(v) > 0 for v in d])
    for k, i in enumerate(range(n_train, len(b))):
        if available[i]:
            scores[k] += coeff[i] @ d[i]
    require(np.isfinite(scores).all() and all(np.isfinite(c).all() for c in coeff),
            'nonfinite correction')
    return SourceResult(scores, beta.copy(), coeff, available)


def _basis(x):
    # One training source equals one row. A zero-column X deliberately requests
    # the constant-only control. A nonempty but degenerate block is a failure.
    raw = np.concatenate(x, axis=0)
    require(len(raw) > 0, 'no training tracks')
    mean = raw.mean(axis=0)
    delta = raw-mean
    rms = np.sqrt(np.mean(np.sum(delta**2, axis=1))) if raw.shape[1] else 1.
    require(np.isfinite(rms) and rms > 0, 'constant source block')
    u = delta/rms
    q = None
    if u.shape[1] > len(u):
        q, r = np.linalg.qr(u.T, mode='reduced')
        require(np.allclose(r.T @ q.T, u, atol=1e-10, rtol=1e-8), 'source train span')
        u = r.T
    return np.column_stack((np.ones(len(u)), u)), mean, rms, q


def _objective(beta, design, base, y):
    score = base + design @ beta
    loss = np.logaddexp(0., (1.-2.*y)*score).sum() + .5*(beta @ beta)
    grad = design.T @ (expit(score)-y) + beta
    return loss, grad


def source_fit(offset, labels, D, X):
    """Fit sum of eligible logistic losses + ||beta||^2/2, in standardized space.

    Pass one [tracks, actions] difference array and [tracks, K] feature array
    for every history, including shaped empty arrays for absent tracks. K=0 is
    an explicit constant gate. The regularized leading 1 belongs to the gate,
    so it cannot change the offset in a history without tracked observations.
    """
    y = _labels(labels)
    n = len(y)
    b, d, x = _arrays(offset, D, X, n)
    require(y.shape == b[:n].shape, 'training candidate count')
    u, mean, rms, q = _basis(x[:n])
    mask = y >= 0
    design = np.empty((int(mask.sum()), u.shape[1]), dtype=np.float64)
    row = src = 0
    for i in range(n):
        end = row + int(mask[i].sum())
        nxt = src + len(d[i])
        design[row:end] = d[i][:, mask[i]].T @ u[src:nxt]
        row, src = end, nxt
    require(np.isfinite(design).all() and np.any(design), 'no eligible source contrast')
    result = minimize(_objective, np.zeros(u.shape[1]), args=(design, b[:n][mask], y[mask]),
                      method='L-BFGS-B', jac=True,
                      options={'gtol': 1e-9, 'ftol': np.finfo(float).eps,
                               'maxiter': 1500, 'maxls': 50})
    require(result.success and np.isfinite(result.fun) and np.isfinite(result.jac).all(),
            'source optimization failed: '+str(result.message))
    weight = result.x[1:] if q is None else q @ result.x[1:]
    weight = weight/rms
    w = np.r_[result.x[0]-mean @ weight, weight]
    readout = source_predict(b, d, x, w, n_train=n)
    require(np.allclose(np.concatenate(readout.coeff[:n]), u @ result.x,
                        atol=1e-9, rtol=1e-8), 'raw source replay')
    return readout
