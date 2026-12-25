"""C7-F matched direct supervision of each valid source/action response."""
import numpy as np


RIDGE = 0.01
LIMIT = 200
RTOL = 1e-8


def direct(x, q, y, w):
    """Fit y_ia from the inner product of x_i W and q_ia by matrix-free PCG.

    Each source's weight is split equally over its legal actions. The penalty
    includes the constant feature, matching the response representation fit.
    """
    x, q, y, w = (np.asarray(v, dtype=np.float64) for v in (x, q, y, w))
    if (x.ndim != 2 or q.ndim != 3 or q.shape[0] != len(x) or q.shape[2] != 80
            or y.shape != q.shape[:2] or w.shape != (len(x),) or x.shape[1] == 0
            or not np.all(x[:, -1] == 1.)):
        raise ValueError('source design or query shape')
    if (not all(np.isfinite(v).all() for v in (x, q, y, w))
            or np.any(w <= 0) or not np.isclose(w.sum(), 1., rtol=1e-10, atol=1e-12)
            or np.any((y != 0) & (y != 1)) or np.any(q < 0)):
        raise ValueError('nonfinite data, weights, labels or query')
    live = q.any(axis=2)
    count = live.sum(axis=1)
    if np.any(count == 0):
        raise ValueError('unqueried training source')
    scale = (w/count)[:, None]

    def project(v):
        return np.einsum('iad,id->ia', q, x @ v)

    def adjoint(v):
        # q is zero for illegal actions, so the adjoint ignores their labels.
        return x.T @ np.einsum('iad,ia->id', q, scale*v)

    def normal(v):
        return adjoint(project(v)) + RIDGE*v

    # The diagonal of the regularized normal matrix in p by 80 layout.
    diag = (x*x).T @ (np.einsum('iad,iad->id', q, q)*scale) + RIDGE
    rhs = adjoint(y)
    norm = np.linalg.norm(rhs)
    coef = np.zeros_like(rhs)
    r = rhs.copy()
    d = r/diag
    energy = np.vdot(r, d)
    steps = 0
    while steps < LIMIT and np.linalg.norm(r) > RTOL*norm:
        ad = normal(d)
        curvature = np.vdot(d, ad)
        if not np.isfinite(curvature) or curvature <= 0:
            raise FloatingPointError('invalid regularized curvature')
        step = energy/curvature
        coef += step*d
        r -= step*ad
        steps += 1
        z = r/diag
        next_energy = np.vdot(r, z)
        d = z + (next_energy/energy)*d
        energy = next_energy

    # Record the actual residual even when iteration stops at the cap.
    pred = project(coef)
    residual = np.linalg.norm(rhs - (adjoint(pred) + RIDGE*coef))
    loss = np.sum(scale*live*(pred-y)**2)
    objective = loss + RIDGE*np.vdot(coef, coef)
    if not np.isfinite([norm, residual, objective]).all():
        raise FloatingPointError('nonfinite direct fit')
    info = dict(iterations=steps, limit=LIMIT, ridge=RIDGE, rtol=RTOL,
                converged=bool(residual <= RTOL*norm), residual=float(residual),
                relative_residual=float(residual/norm) if norm else 0.,
                loss=float(loss), objective=float(objective),
                sources=len(x), valid_actions=int(count.sum()))
    return coef, info
