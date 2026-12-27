"""Deterministic C11-D1 single-candidate readout and BLAS error diagnostics."""
import math

import numpy as np

from wms.safemove import require


def accumulate(x, beta, intercept):
    require(x.ndim == 3 and x.shape[-1:] == beta.shape and x.dtype == beta.dtype == np.float64
            and np.isfinite(x).all() and np.isfinite(beta).all() and np.isfinite(intercept),
            'linear readout arguments')
    scores = np.empty(x.shape[:-1], dtype=np.float64)
    for i, sample in enumerate(x):
        products = sample*beta
        scores[i] = [math.fsum([intercept, *row.tolist()]) for row in products]
    require(np.isfinite(scores).all(), 'non-finite sum')
    return scores


def audited(x, beta, intercept=0.):
    score = accumulate(x, beta, intercept)
    other = accumulate(x[:, ::-1], beta, intercept)[:, ::-1]
    require(score.tobytes() == other.tobytes() and np.allclose(score, other, rtol=0, atol=1e-10),
            'single action consistency')
    a = x @ beta + intercept
    b = (x[:, ::-1] @ beta + intercept)[:, ::-1]
    # Conservative envelope covering products, either sum, the reduction of
    # magnitudes and subnormal roundoff. This does not set the acceptance
    # tolerance on outputs, which have to be byte-identical under reversal.
    d = x.shape[-1]+1
    eps = np.finfo(float).eps
    gamma = (2*d*eps)/(1-2*d*eps)
    scale = np.abs(intercept)+np.sum(np.abs(x*beta), axis=-1)
    bound = 2*gamma*scale+4*d*np.finfo(float).tiny
    err = np.maximum(abs(a-score), abs(b-score))
    require(np.isfinite(bound).all() and np.all(err <= bound), 'difference beyond dot error envelope')
    peak = np.abs(x).max(axis=(0, 1))*np.abs(beta)
    j = int(peak.argmax())
    stats = dict(columns=x.shape[-1], max_abs=float(abs(score).max()),
                 envelope_max=float(bound.max()), max_drift=float(err.max()),
                 max_ratio=float(np.max(err/bound)), max_magnitude=float(scale.max()),
                 old_max_reversal=float(abs(a-b).max()),
                 old_violations=int((abs(a-b) > 1e-10).sum()),
                 old_sign_changes=int(((a >= 0.) != (score >= 0.)).sum()),
                 largest_column=j, largest_product=float(peak[j]), coefficient=float(beta[j]))
    return score, stats
