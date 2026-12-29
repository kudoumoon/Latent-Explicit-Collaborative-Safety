"""Rectangular, training-anchored kernels for the prespecified E4.55 contrasts."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check


def phase(bank, decoder):
    p, s, g, b, t, c = bank.shape
    check((g, b, t) == (3, 3, 4) and decoder.shape == (c, 12), "bank axes")
    prod = (bank.reshape(-1, c) @ decoder).reshape(-1, 4, 4, 3)
    pos = np.arange(4)
    avg = prod.mean((1, 2))
    a = prod[:, pos, pos].mean(1)
    r = prod[:, pos, pos[::-1]].mean(1)
    shifted = [prod[:, pos, (pos+i) % 4].mean(1) for i in pos]
    check(np.allclose(np.mean(shifted, 0), avg, atol=1e-12, rtol=1e-11), "phase identity")
    return {k: v.reshape(p*s, 27) for k, v in
            (("a", a), ("g", avg), ("r", r), ("c", a-avg), ("reverse", r-avg),
             ("shift", shifted[1]-avg))}


def variance(a, g, c):
    check(np.allclose(a, g+c, rtol=1e-11, atol=1e-12), "residual identity")
    x, y, z = [v-v.mean(0) for v in (a, g, c)]
    ss = np.sum(x*x)
    check(ss > 1e-14, "degenerate A")
    values = [np.sum(y*y), np.sum(z*z), 2*np.sum(y*z)]
    check(np.isclose(sum(values), ss, rtol=1e-11, atol=1e-13), "variance accounting")
    return dict(a_rms=float(np.sqrt(ss/len(a))), g=float(values[0]/ss),
                c=float(values[1]/ss), cross=float(values[2]/ss))


def linear(x, n):
    """Matrices here always start with the n training risk rows."""
    check(x.ndim == 2 and x.dtype == np.float64 and np.isfinite(x).all()
          and 0 < n < len(x), "feature or split")
    mean = x[:n].mean(0)
    z = x-mean
    norm = np.einsum("ij,ij->i", z, z)
    scale = norm[:n].mean()
    check(np.isfinite(scale) and scale > 1e-14, "constant training values")
    return (z @ z[:n].T)/scale, norm/scale, mean, np.sqrt(scale)


def combine(*terms):
    x = sum(w*v[0] for w, v in terms)
    d = sum(w*v[1] for w, v in terms)
    return x, d


def radial(x, d):
    dist = d[:, None]+d[None, :x.shape[1]]-2*x
    check(np.isfinite(dist).all() and dist.min() >= -1e-8, "invalid distances")
    return .5*(x+np.exp(-.5*np.maximum(dist, 0)))


def increment(x, n):
    """Return centred K and its true centred diagonal, including for held rows."""
    h, d, mean, rms = linear(x, n)
    raw = .25*radial(h, d)
    row = raw.mean(1)
    col = raw[:n].mean(0)
    grand = col.mean()
    k = raw-row[:, None]-col+grand
    diag = .125*(d+1)-2*row+grand
    check(np.allclose(np.diag(k[:n]), diag[:n], rtol=0, atol=1e-10)
          and np.abs(k[:n].mean(0)).max() < 1e-10, "residual centring")
    return k, diag, dict(mean=mean, rms=rms, col=col, grand=grand)


def join_logits(b, delta):
    check(b.shape == delta.shape and np.isfinite(delta).all(), "offset size/value")
    return b+delta


def logits(k, alpha):
    # Identical action-only rows must stay tied even across BLAS chunks.
    x, owner = np.unique(k, axis=0, return_inverse=True)
    return (x @ alpha)[owner.reshape(-1)]


def fit_increment(k, y, b):
    check(k.shape == (len(y), len(y)) and set(y) == {0, 1}
          and b.shape == y.shape and np.isfinite(b).all(), "training census")
    factor = np.linalg.cholesky(k+np.eye(len(y))*1e-9)

    def objective(w):
        t = b+factor @ w
        cost = (np.logaddexp(0, t)-y*t).sum()+.5*(w @ w)
        return cost, factor.T @ (expit(t)-y)+w

    res = minimize(objective, np.zeros(len(y)), method="L-BFGS-B", jac=True,
                   options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-7})
    check(res.success and np.isfinite(res.fun) and np.isfinite(res.x).all(), str(res.message))
    alpha = solve_triangular(factor.T, res.x, lower=False)
    check(np.allclose(k @ alpha+1e-9*alpha, factor @ res.x, rtol=1e-8, atol=1e-10),
          "offset coefficient recovery")
    return alpha, dict(status=int(res.status), message=str(res.message), n=int(res.nit),
                       loss=float(res.fun), grad_max=float(abs(res.jac).max()))


def relative(x, ref):
    norm = np.linalg.norm(ref)
    check(norm > 0 and x.shape == ref.shape, "undefined kernel comparison")
    return float(np.linalg.norm(x-ref)/norm)


def equivalence(k, d, ref, diag, held):
    n = k.shape[1]
    diffs = dict(train=relative(k[:n], ref[:n]), cross=relative(k[held], ref[held]),
                 diagonal=relative(d[held], diag[held]))
    return dict(**diffs, equivalent=bool(max(diffs.values()) < 1e-9))


def algebra(k0, a0, k1, a1):
    dk = (k1-k0) @ ((a1+a0)/2)
    da = .5*(k1+k0) @ (a1-a0)
    check(np.allclose(dk+da, k1 @ a1-k0 @ a0, rtol=1e-10, atol=1e-10), "symmetric identity")
    return dict(kernel=dk, coefficient=da)
