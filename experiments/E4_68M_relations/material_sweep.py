"""M7. Exact relative time for a piecewise-linear material path and the F3 capsule.

The clock is common by default. The asynchronous control can choose any command
position at each time, or restrict both clocks to the same segment with within=True. A change of this variable does not alter either path.
"""
import numpy as np

from experiments.E4_68F_relations.relook import motion_basis, RADIUS
from experiments.E4_68F_relations.score import check

TIMES = np.array([0., .25, .5, 1.])
MODES = ('static', 'quarter', 'mirror', 'rigid', 'backward')


def postulates(point, old, affine):
    """Oracle motion hypotheses from known material histories only. Not sensor input."""
    check(point.ndim == 2 and point.shape[-1] == 3 and old.shape == (len(point), 3, 3)
          and affine.shape == (3, 3, 4) and all(np.isfinite(v).all() for v in (point, old, affine)),
          'oracle points')
    current = point[:, None, :]
    history = old[:, ::-1]  # t=-.25, -.50, -1
    check(np.allclose(history, np.einsum('tij,pj->pti', affine[::-1, :, :3], point)
                      + affine[None, ::-1, :, 3], rtol=0, atol=1.e-6), 'material transport')
    inverse = np.linalg.inv(affine[::-1, :, :3])
    rigid = np.einsum('tij,ptj->pti', inverse, current-affine[None, ::-1, :, 3])
    modes = dict(static=np.broadcast_to(current, history.shape),
                 quarter=current+4*(current-history[:, :1])*TIMES[None, 1:, None],
                 mirror=2*current-history, rigid=rigid, backward=history)
    return {key: np.concatenate((current, value), axis=1) for key, value in modes.items()}


def _piece(p, q, action, t, stop, sync, want_contact, within):
    """Squared distance to a segment in the plan plane times a vertical interval.

    Coordinates [point, action], SI. Point and user centre start in the same
    reference frame with the camera at 1 m. Distance to a convex set along a line
    is convex. Bisect the derivative then, for hits, the first level crossing.
    """
    v = q-p
    x = p[:, None, 0]
    y = p[:, None, 1]
    z = p[:, None, 2]
    dx, dy, dz = (v[:, None, i] for i in range(3))
    a, b = action[:, 0], action[:, 1]
    if sync:
        x, y = x-t*a, y-t*b
        dx, dy = dx-(stop-t)*a, dy-(stop-t)*b
    norm = a*a+b*b
    divisor = np.where(norm == 0., 1., norm)

    def residual(u):
        rx, ry, rz = x+dx*u, y+dy*u, z+dz*u
        if not sync:
            s = np.clip((a*rx+b*ry)/divisor, t if within else 0., stop if within else 1.)
            rx, ry = rx-a*s, ry-b*s
        return rx, ry, rz-np.clip(rz, -.3, .3)

    def squared(u):
        i, j, k = residual(u)
        return i*i+j*j+k*k

    shape = (len(p), len(a))
    lo, hi = np.zeros(shape), np.ones(shape)
    for _ in range(34):
        mid = (lo+hi)*.5
        i, j, k = residual(mid)
        right = (i*dx+j*dy+k*dz) < 0.
        lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
    val = np.minimum(squared(lo), squared(hi))
    if not want_contact:
        return val, None
    left = np.zeros_like(lo)
    for _ in range(24):
        mid = .5*(left+hi)
        before = squared(mid) > RADIUS**2
        left, hi = np.where(before, mid, left), np.where(before, hi, mid)
    first = np.where(val <= RADIUS**2, np.where(squared(0.) <= RADIUS**2, t,
                     t+(stop-t)*hi), np.inf)
    return val, first


def sweep(track, action, sync=True, contact=False, *, within=False):
    """Per point and command. -1 is no contact, distinct from a zero-time hit."""
    check(track.ndim == 3 and track.shape[1:] == (4, 3)
          and action.ndim == 2 and action.shape[1] == 3
          and np.isfinite(track).all() and np.isfinite(action).all(), 'paths')
    basis = motion_basis(action)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    points = track @ frame
    results = [_piece(points[:, j], points[:, j+1], action @ basis, t, stop, sync, contact, within)
               for j, (t, stop) in enumerate(zip(TIMES[:-1], TIMES[1:], strict=True))]
    dist = np.sqrt(np.minimum.reduce([s[0] for s in results])) - RADIUS
    if not contact:
        return dist
    first = np.minimum.reduce([s[1] for s in results])
    return dist, np.where(np.isfinite(first), first, -1.)
