"""M13. Shared planar motion on a clipped 3 x 3 patch at frame 48.

Each row assumes a persistent local surface. Occlusions, mixed objects and
large rotations can violate this assumption even for a full-rank fit.
"""
from typing import NamedTuple

import numpy as np

from experiments.E4_68F_relations.score import GRID, SIZE, check
from . import ray_motion

METHODS = ('translation', 'rigid')
MIN_COUNT = {'translation': 2, 'rigid': 3}
# After RMS row scaling, bound the gain from normal residuals to the
# fitted parameters (metres, including rotation at the patch radius).
MIN_SINGULAR = .01


class Estimates(NamedTuple):
    motion: dict  # [history, stamp, site, xyz], past minus current in metres
    mask: dict    # [history, site], False means no estimate
    rank: dict    # retained directions, including for insufficient counts
    count: dict   # common observed rows, including the centre when available


def raw_normals(v):
    """Full 3D unit normals on M8's usable current stencils, zero elsewhere.

    The sign is arbitrary. M8 requires a measured centre, two stencil axes
    and a projected magnitude above 1e-6 times the original magnitude.
    """
    point = v.point.reshape(-1, *GRID, 3)
    valid = v.valid.reshape(-1, *GRID)
    h, _ = ray_motion.adjacent(point, valid, 2)
    w, _ = ray_motion.adjacent(point, valid, 1)
    raw = np.cross(h, w).reshape(v.point.shape)
    length = np.linalg.norm(raw, axis=-1, keepdims=True)
    normal = np.divide(raw, length, where=v.normal_valid[..., None], out=np.zeros_like(raw))
    return normal, v.normal_valid


def centre(v):
    """Single-row minimum norm. Its only singular value is ||plane @ n||."""
    normal, _ = raw_normals(v)
    projected = normal @ v.plane
    length = np.linalg.norm(projected, axis=-1)
    ok = v.mask['normal'] & (length > MIN_SINGULAR)
    rhs = np.einsum('bsi,btsi->bts', normal, v.motion['ray'])
    coeff = np.divide(rhs, length[:, None]**2, where=ok[:, None], out=np.zeros_like(rhs))
    return coeff[..., None] * projected[:, None], ok


def _solve(matrix, rhs):
    """Truncated minimum norm. Unobservable motion is unconstrained by data."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    keep = s > MIN_SINGULAR
    inv = np.divide(1., s, where=keep, out=np.zeros_like(s))
    params = vt.swapaxes(-1, -2) @ (inv[..., None] * (u.swapaxes(-1, -2) @ rhs))
    return params, keep.sum(-1)


def estimate(public, v):
    """Use ray_motion.estimate(public) and one common design for all TIMES.

    For each neighbour j, fit n_j dot (translation + yaw x (p_j - p_i))
    to n_j dot (old ray point - current ray point). Only the centre
    translation is exported. A deficient rank labels a minimum-norm choice,
    so a zero tangential component need not mean the surface was stationary.
    A missing centre, too few rows or zero rank makes the path unavailable.
    """
    basis = np.stack([ray_motion.motion_basis(a) for a in public['action']])
    check(np.array_equal(v.action, public['action']), 'action mismatch')
    normal, _ = raw_normals(v)
    change = np.einsum('bsi,btsi->bst', normal, v.motion['ray'])
    check(change.shape[-1] == len(ray_motion.TIMES), 'motion stamps')

    grid = np.pad(np.arange(SIZE).reshape(GRID), 1, constant_values=-1)
    ids = np.lib.stride_tricks.sliding_window_view(grid, (3, 3)).reshape(SIZE, 9)
    index = np.maximum(ids, 0)
    observed = v.mask['normal']
    valid = (ids >= 0) & observed[:, index]
    rows = valid.sum(-1)
    scale = valid / np.sqrt(np.maximum(rows, 1))[..., None]
    rhs = change[:, index] * scale[..., None]
    a = (normal @ basis)[:, index] * scale[..., None]

    # In basis coordinates, positive yaw about b0 x b1 maps (x, y) to
    # (-y, x) to first order. Fit radius * angle in the same units as t.
    xy = v.point @ basis
    offset = xy[:, index] - xy[:, :, None]
    radius = np.where(valid, np.linalg.norm(offset, axis=-1), 0.).max(-1, keepdims=True)
    moment = a[..., 1] * offset[..., 0] - a[..., 0] * offset[..., 1]
    yaw = np.divide(moment, radius, where=radius > 0., out=np.zeros_like(moment))
    rigid = np.concatenate((a, yaw[..., None]), axis=-1)

    result = Estimates({}, {}, {}, {})
    for name, matrix in zip(METHODS, (a, rigid)):
        params, rank = _solve(matrix, rhs)
        ok = observed & (rows >= MIN_COUNT[name]) & (rank > 0)
        disp = np.einsum('bij,bsjt->btsi', basis, params[..., :2, :])
        result.motion[name] = np.where(ok[:, None, :, None], disp, 0.)
        result.mask[name] = ok
        result.rank[name] = rank
        result.count[name] = rows
    return result
