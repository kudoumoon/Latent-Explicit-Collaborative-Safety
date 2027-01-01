"""Motion-conditioned low-order fields. Only the observation plane determines the basis."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .action_sectors import check, sectors


def exposure(action, held):
    angle, sector = sectors(action)
    use = np.linalg.norm(action-action[:,:1], axis=2)>1.e-6
    test = np.ones_like(use)
    if held in (0, 1):
        centers = np.arange(held, 8, 2)*45
        arc = abs((angle[..., None]-centers+180.)%360.-180.)
        use &= (arc.min(-1)>23.5) | (sector==-1)
        test = (sector>=0) & (sector%2==held)
    else:
        check(held==2, 'partition')
    check(not use[:,0].any() and use[:,1].all(), 'request and stop')
    return use, test


def plane_basis(action, use):
    # Determine the same plane even if every excluded action is removed.
    _, s, vh = np.linalg.svd(action*use[...,None], full_matrices=False)
    n = vh[:,2]
    check((s[:,1]>1.e-6).all() and (s[:,2]<1.e-6).all() and
          abs((action*n[:,None]).sum(-1)).max()<1.e-6, 'common plane')
    n = n*np.sign(n[:,1:2])
    f = np.array([0.,0.,1.])-n[:,2:]*n
    check((abs(n[:,1])>.01).all(), 'view tilt')
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    x = (action*np.cross(n,f)[:,None]).sum(-1)
    z = (action*f[:,None]).sum(-1)
    r = np.hypot(x,z)
    return np.stack([np.ones_like(x),r,r*r,x,z,x*x-z*z,2*x*z],-1)


def moments(x, valid, grid):
    # Valid-pixel mean and centered horizontal, vertical and quadrupole moments.
    y, u = np.indices(grid, dtype=float).reshape(2,-1)[:,valid]
    u = (u+.5)*2/grid[1]-1
    y = (y+.5)*2/grid[0]-1
    q = np.stack([u,y,u*u-y*y,2*u*y])
    check(len(u)>1 and x.shape[0]==len(valid), 'spatial coverage')
    mat = np.vstack([np.ones_like(u),q-q.mean(1,keepdims=True)])/len(u)
    v = x[valid]
    return mat@v, mat@np.roll(v,len(v)//2,axis=0)


def span(x, tr):
    """Train-only orthonormal coordinates; retain all non-null modes."""
    a = x-x[tr].mean(0)
    a /= np.sqrt(np.square(a[tr]).sum()/tr.sum())
    gram = a@a[tr].T
    eig, v = np.linalg.eigh(gram[tr])
    keep = eig>np.finfo(float).eps*len(eig)*eig[-1]
    check(keep.any() and np.isfinite(gram).all(), 'history rank')
    transform = v[:,keep]/np.sqrt(eig[keep])
    y = gram@transform
    check(np.max(abs(y@y[tr].T-gram))<1.e-8, 'training span')
    return y,transform


def objective(theta, g, x, psi, pairs, target):
    h, a = pairs
    k = g.shape[1]
    mat = theta[k:].reshape(x.shape[1],psi.shape[-1])
    scores = g@theta[:k]+np.einsum('ij,ij->i',(x@mat)[h],psi[h,a])
    err = (expit(scores)-target)/len(target)
    grad = np.zeros((len(x),psi.shape[-1]))
    np.add.at(grad,h,err[:,None]*psi[h,a])
    jac = np.r_[g.T@err,(x.T@grad).ravel()]
    jac[1:] += .001*theta[1:]
    loss = np.mean(np.logaddexp(0.,scores)-scores*target)
    return loss+.0005*np.square(theta[1:]).sum(),jac


def learn(g, x, psi, train, target):
    # No targets or covariates from excluded action rows in the objective.
    t = np.where(train)
    dim = g.shape[-1]+x.shape[1]*psi.shape[-1]
    result = minimize(objective,np.zeros(dim),args=(g[t],x,psi,t,target[t].astype(float)),
                      method='L-BFGS-B',jac=True,
                      options=dict(maxiter=600,maxcor=20,gtol=1.e-8,ftol=1.e-13))
    err = float(abs(result.jac).max())
    check(result.success and err<1.e-6, str((result.message,result.nit,err)))
    beta = result.x
    coef = x@beta[g.shape[-1]:].reshape(x.shape[1],psi.shape[-1])
    base = g@beta[:g.shape[-1]]
    terms = coef[:,None]*psi
    return base+terms.sum(-1),terms[...,3:].sum(-1),beta,[int(result.nit),err,float(result.fun)]
