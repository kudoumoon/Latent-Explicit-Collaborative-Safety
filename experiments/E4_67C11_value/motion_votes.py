"""C11-B0. Propagate C10 one-pixel witnesses at nine prescribed velocities.

Coordinates are right, down, forward in the query camera frame. A vote is a
possible simultaneous encounter under a constant-velocity hypothesis. Neither
the projected depth state nor the sweep establishes object identity or safety.
"""
import numpy as np

from wms.safemove import require
from . import points
from .points import AMBIGUOUS, DEEPER, INCOMPLETE, OCCLUDED, OUTSIDE, SUPPORT
from .ray import COLS, HEIGHT, ROWS, TICKS, TILE, VELOCITIES, WIDTH


STATIC = VELOCITIES.index((0., 0., 0.))
CELLS = ROWS * COLS
COUNT = (len(TICKS) - 1) * CELLS


def _addresses(indices):
    if indices is None:
        indices = np.arange(COUNT)
    else:
        indices = np.asarray(indices)
        require(indices.ndim == 1 and (indices.dtype.kind in 'iu' or not indices.size)
                and (indices >= 0).all() and (indices < COUNT).all(), 'C10 one addresses')
        indices = indices.astype(np.intp)
    slot, cell = np.divmod(indices, CELLS)
    row, col = np.divmod(cell, COLS)
    # C10 corridor.measure uses (6,6), not the blind ray through (5.5,5.5).
    return indices, np.asarray(TICKS)[slot], row*TILE + TILE//2, col*TILE + TILE//2


def attributes(K_rgb, camera_cv, t_s, depth_m, indices=None):
    """Gather only the requested old pixels, then compare predictions to frame 48.

    Rows preserve the input address order. A missing source (zero depth) has
    valid=False, zero coordinates and INCOMPLETE states. Only SUPPORT has a
    nonzero measured point. Recheck that point separately in the same sweep.
    """
    k, pose, time = (np.asarray(x, dtype=np.float64) for x in (K_rgb, camera_cv, t_s))
    require(k.shape == (3, 3) and pose.shape == (49, 4, 4) and time.shape == (49,)
            and all(np.isfinite(x).all() for x in (k, pose, time))
            and k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
            and np.array_equal(k[2], [0, 0, 1])
            and np.allclose(time, np.arange(49)/24, atol=1e-6, rtol=0),
            'C11 counterfactual calibration or clock')
    rot = pose[:, :3, :3]
    require(np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            and np.allclose(pose[-1], np.eye(4), atol=1e-5, rtol=0)
            and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5, rtol=0)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-5, rtol=0), 'C11 camera pose')
    require(depth_m.shape == (49, HEIGHT, WIDTH), 'C11 counterfactual depth shape')
    ids, tick, row, col = _addresses(indices)
    old = np.asarray(depth_m[tick, row, col], dtype=np.float64)
    last = np.asarray(depth_m[TICKS[-1]], dtype=np.float64)
    require(all(np.isfinite(d).all() and (d >= 0).all() for d in (old, last)),
            'C11 sampled and current axial depth')
    valid = old > 0.
    _, rays, _, _ = points._sensor(dict(K_rgb=k, depth_m=last[None]))
    local = rays[row*WIDTH+col] * old[:, None]
    observed = np.einsum('nij,nj->ni', rot[tick], local) + pose[tick, :3, 3]
    s = time[tick] - time[-1]
    x0 = observed[:, None, :] - s[:, None, None] * np.asarray(VELOCITIES)
    require(np.isfinite(x0).all(), 'C11 propagated position')
    x0[~valid] = 0.
    # Use the same axial cut, rounding, measured 3D distance and complete
    # 3x3 depth minimum as A1. No historical depth enters this comparison.
    state, address = points._revisit(x0.reshape(-1, 3), pose[-1], k, last, rays, None,
                                     points._neighbour_min(last))
    state = state.reshape(x0.shape[:2])
    state[~valid] = INCOMPLETE
    support = state == SUPPORT
    pix = address.reshape(state.shape)[support]
    local = rays[pix] * last.ravel()[pix, None]
    measured = np.zeros_like(x0)
    measured[support] = local @ rot[-1].T + pose[-1, :3, 3]
    return dict(indices=ids, valid=valid, x0=x0, measured=measured, state=state)


def sweep(attrs, actions_m):
    """Return [34, address, velocity] geometric votes without depth-state gating.

    Minimise distance to the upright capsule axis over the full second, caps
    included. Zero relative speed cannot close the required initial clearance.
    STOP is excluded even when a moving point would reach a stationary agent.
    """
    a = np.asarray(actions_m, dtype=np.float64)
    require(a.shape == (34, 3) and np.isfinite(a).all() and not a[:, 1].any(),
            'C11 horizontal candidate bank')
    x0 = np.asarray(attrs['x0'], dtype=np.float64)
    valid = np.asarray(attrs['valid'])
    require(valid.ndim == 1 and valid.dtype == bool
            and x0.shape == (len(valid), len(VELOCITIES), 3) and np.isfinite(x0).all(),
            'C11 motion attributes')
    x, y, z = np.moveaxis(x0, -1, 0)
    cap2 = np.maximum(np.abs(y)-.30, 0.)**2
    eligible = valid[:, None] & (x*x + z*z + cap2 > .205**2) & (cap2 < .195**2)
    hits = np.zeros((len(a), *eligible.shape), dtype=bool)
    row, vel = np.nonzero(eligible)
    x, z, cap2 = x[row, vel], z[row, vel], cap2[row, vel]
    velocity = np.asarray(VELOCITIES)
    for i, action in enumerate(a):
        if not action.any():
            continue
        # Relative position is x0 - tau*(a-v), with y constant.
        dx, _, dz = (action - velocity)[vel].T
        norm2 = dx*dx + dz*dz
        tau = np.divide(x*dx + z*dz, norm2, where=norm2 > 0., out=np.zeros_like(x))
        tau = np.clip(tau, 0., 1.)
        hits[i, row, vel] = (x-dx*tau)**2 + (z-dz*tau)**2 + cap2 < .195**2
    return hits
