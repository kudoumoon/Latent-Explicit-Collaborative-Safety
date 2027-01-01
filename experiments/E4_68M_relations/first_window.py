"""Interval-censored, source-specific discrete first-penetration model."""
import numpy as np
from scipy.special import expit, logsumexp
from experiments.E4_68F_relations.score import check

BINS = 24
TIME = (np.arange(BINS)+.5)/BINS


def windows(first, interval, active, fixed):
    observed = first=='active'
    later = active & (first=='static')
    check(np.array_equal(active,observed | later) and
          np.array_equal(active | fixed,observed | (first=='static')) and
          (fixed[first=='static']).all(), 'first ownership')
    lo,hi = interval[...,0],interval[...,1]
    check(((lo[active]>=0.) & (lo[active]<=hi[active]) & (hi[active]<=1.)).all(),'censor')
    end = (np.arange(BINS)+1)/BINS
    start = np.arange(BINS)/BINS
    stop = np.where(later,1.,hi)
    ok = active[...,None] & (lo[...,None]<=end) & ((stop[...,None]>start)|(start==0.))
    check(np.array_equal(ok.any(-1),active),'event interval')
    return ok,observed,later


def permute(ok, tr, observed, fixed):
    alt = ok.copy()
    eligible = np.zeros_like(tr)
    for i in range(len(tr)):
        for typ in (True,False):
            pos = np.flatnonzero(tr[i]&observed[i]&(fixed[i]==typ))
            if len(pos)>1:
                alt[i,pos] = ok[i,np.roll(pos,1)]
                eligible[i,pos] = True
    changed = np.any(alt!=ok,axis=-1)
    check(not (changed & ~eligible).any(),'shuffle')
    return alt,eligible,changed


def distribution(s):
    """Log first-event mass per bin, and negative log survival."""
    cost = np.logaddexp(0.,s)
    prefix = np.cumsum(cost,axis=-1)
    return -np.logaddexp(0.,-s)-np.pad(prefix[...,:-1],[(0,0)]*(s.ndim-1)+[(1,0)]),prefix[...,-1]


def likelihood(s, ok):
    # Each positive row is a contiguous set of admissible first-event bins.
    logq,survival = distribution(s)
    event = ok.any(-1)
    masked = np.where(ok[event],logq[event],-np.inf)
    joint = logsumexp(masked,axis=-1)
    values = survival.copy()
    values[event] = -joint
    # E[score | entry window], with zero gradient after first appearance.
    post = np.exp(masked-joint[:,None])
    grad = expit(s)
    grad[event] = grad[event]*post[:,::-1].cumsum(1)[:,::-1]-post
    return values,grad


def body(beta, g, x, loc, times):
    # At most four visible ray centres contribute to each segment.
    k = g.shape[-1]
    coef = beta[k:].reshape(x.shape[1],times.shape[1])
    v = (x@coef)[loc].mean(-2)
    return g@beta[:k]+(v*times).sum(-1)


def objective(beta, g, x, loc, times, ok):
    scores = body(beta,g,x,loc,times)
    losses,grad = likelihood(scores,ok)
    err = grad/len(grad)
    jac = np.empty_like(beta)
    k = g.shape[-1]
    jac[:k] = np.einsum('ijk,ij->k',g,err)
    if len(beta)>k:
        update = np.zeros((len(x),times.shape[1]))
        for j in range(times.shape[1]):
            grad_j = (err*times[:,j]).ravel()
            for m in range(loc.shape[-1]):
                update[:,j] += np.bincount(loc[...,m].ravel(),grad_j,minlength=len(x))
        jac[k:] = (x.T@update).ravel()/loc.shape[-1]
    jac[1:] += .001*beta[1:]
    return losses.mean()+.0005*np.square(beta[1:]).sum(),jac
