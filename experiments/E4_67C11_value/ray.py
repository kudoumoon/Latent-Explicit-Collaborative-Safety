"""C11. Query one observed history at fixed, motion-dependent image addresses.

The counterfactual plans are one-second straight lines. A point travelling at
velocity v that meets the plan centre at tau was at tau*a + (s-tau)*v at
observed time s. These are prescribed probes, not recovered tracks. Camera,
clock and action alone select the addresses. No labels, branch identifiers,
history-dependent crops, depth gating of visual features or candidate pooling.

The four arrival times and nine horizontal velocities are a sparse diagnostic
grid. In particular these centre-plane samples do not verify a swept capsule.
H is the archived bidirectional B33 context, even at its last slot.
"""
from dataclasses import dataclass
import math

import numpy as np

from wms.safemove import require


TICKS = tuple(range(0, 49, 4))
ARRIVALS = (.25, .50, .75, 1.)
# Query camera axes, metres per second. Half the C9 association speed scale.
SPEEDS = (-.8, 0., .8)
VELOCITIES = tuple((x, 0., z) for x in SPEEDS for z in SPEEDS)
HEIGHT, WIDTH, TILE = 360, 624, 12
ROWS, COLS = HEIGHT//TILE, WIDTH//TILE


@dataclass(frozen=True)
class Rays:
    """All arrays [action, arrival, velocity, slot]. -1 marks absent pixels."""
    row: np.ndarray
    col: np.ndarray
    z: np.ndarray
    visible: np.ndarray  # In camera frustum only. Occlusion is not tested here.


def addresses(K_rgb, camera_cv, t_s, actions_m):
    """C9 prep1 numeric arrays. Also accepts a single displacement of shape (3,)."""
    k, pose, time, a = (np.asarray(x, dtype=np.float64)
                        for x in (K_rgb, camera_cv, t_s, actions_m))
    if a.shape == (3,):
        a = a[None]
    require(k.shape == (3, 3) and pose.shape == (49, 4, 4) and time.shape == (49,)
            and a.ndim == 2 and len(a) > 0 and a.shape[1] == 3
            and all(np.isfinite(x).all() for x in (k, pose, time, a))
            and not a[:, 1].any() and k[0, 0] > 0 and k[1, 1] > 0
            and k[0, 1] == k[1, 0] == 0 and np.array_equal(k[2], [0, 0, 1])
            and np.allclose(time, np.arange(49)/24, atol=1e-6, rtol=0),
            'C11 counterfactual calibration, clock or action')
    rot = pose[:, :3, :3]
    require(np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            and np.allclose(pose[-1], np.eye(4), atol=1e-5, rtol=0)
            and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5, rtol=0)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-5, rtol=0), 'C11 camera pose')
    tau = np.asarray(ARRIVALS)[:, None, None, None]
    s = (time[::4]-time[-1])[:, None]
    v = np.asarray(VELOCITIES)[:, None, :]
    probe = tau*a[:, None, None, None, :] + (s-tau)*v
    inverse = np.linalg.inv(pose[::4])
    local = np.einsum('tij,...tj->...ti', inverse[:, :3, :3], probe) + inverse[:, :3, 3]
    require(np.isfinite(local).all(), 'nonfinite C11 projection')
    z = local[..., 2]
    # C9's axial near cut and pixel-centre convention, no edge clamping.
    front = z > .05
    def pixel(axis):
        q = np.divide(local[..., axis], z, where=front, out=np.zeros_like(z))
        return np.rint(k[axis, axis]*q+k[axis, 2])
    u, w = pixel(0), pixel(1)
    seen = front & (u >= 0) & (u < WIDTH) & (w >= 0) & (w < HEIGHT)
    row, col = (np.where(seen, x, -1).astype(np.int32) for x in (w, u))
    return Rays(row, col, z, seen)


def _pool(x):
    """Three fixed four-slot means, with denominators including absent entries."""
    n = len(x)
    return x.reshape(n, len(ARRIVALS), len(VELOCITIES), 3, 4, 4).mean(-2).reshape(n, -1)


def _split(out, key, x):
    out[key] = _pool(x[..., :-1, :])
    out['last_'+key] = x[..., -1, :].reshape(len(x), -1)


def _depth(rays, depth):
    """Invalid or partial 3x3 footprints are unknown, never interpolated."""
    d = np.asarray(depth)
    require(d.shape == (49, HEIGHT, WIDTH) and np.isfinite(d).all() and d.min() >= 0,
            'C11 native axial depth')
    y, x = rays.row, rays.col
    use = np.nonzero(rays.visible & (y >= 1) & (y < HEIGHT-1) & (x >= 1) & (x < WIDTH-1))
    t, u, w = use[-1]*4, x[use], y[use]
    patch = np.stack([d[t, w+i, u+j] for i in (-1, 0, 1) for j in (-1, 0, 1)], -1)
    near = patch.min(-1)
    known = near > 0
    # Only measured patches enter these computations. Nearer surfaces may
    # occlude the probe. A farther return is not a claim of safe passage.
    z = rays.z[use][known]
    gap = (patch[known, 4]-z)/.20
    result = np.zeros((*x.shape, 4), dtype=np.float64)
    result[tuple(i[known] for i in use)] = np.column_stack((
        np.ones_like(z), np.tanh(gap), np.exp(-.5*gap**2), near[known] > z+.16))
    return result


def _frame(data, key, i):
    frame = data[TICKS[i] if key == 'rgb' else i]
    if hasattr(frame, 'detach'):  # C9 CPU tensors can use bfloat16.
        require(frame.device.type == 'cpu', 'C11 requires CPU inputs')
        frame = frame.detach().double().numpy()
    x = np.asarray(frame, dtype=np.float64)
    if key == 'rgb':
        x = x.reshape(ROWS, TILE, COLS, TILE, 3).transpose(0, 2, 1, 3, 4)
        x = x.reshape(ROWS, COLS, -1)
    require(np.isfinite(x).all(), 'nonfinite C11 '+key)
    return x


def _unit(x):
    norm = np.sqrt(np.einsum('...i,...i->...', x, x))
    good = norm > 0
    np.divide(x, norm[..., None], where=good[..., None], out=x)
    return x, good


def _visual(rays, data, key):
    """Adjacent and final-slot cosine, each paired with its comparison mask.

    A spatially constant frame has no local direction after centring. Its
    comparisons have zero support. The global control uses uncentred slot
    averages and the same visibility schedule. Process a slot at a time.
    """
    shape = {'rgb': (49, HEIGHT, WIDTH, 3), 'H': (13, ROWS, COLS, 2048),
             'Z': (13, ROWS, COLS, 32)}[key]
    require(tuple(data.shape) == shape, 'C11 native '+key+' shape')
    modes = (key, 'shift_H', 'global_H') if key == 'H' else (key,)
    shape = (*rays.row.shape[:-1], 12, 4)
    result = {mode: np.zeros(shape, dtype=np.float64) for mode in modes}
    for i in reversed(range(13)):
        x = _frame(data, key, i)
        avg = x.mean((0, 1))
        local, active = _unit(x-avg)
        del x
        if key == 'H':
            whole, has_whole = _unit(avg)
        visible = rays.visible[..., i]
        row = rays.row[..., i][visible]//TILE
        col = rays.col[..., i][visible]//TILE
        now = {}
        for mode in modes:
            mask = np.zeros_like(visible)
            if mode == 'global_H':
                mask[visible] = has_whole
                vec = whole
            else:
                at = (col+COLS//2) % COLS if mode == 'shift_H' else col
                mask[visible] = active[row, at]
                vec = np.zeros((*visible.shape, local.shape[-1]), dtype=np.float64)
                vec[visible] = local[row, at]
            now[mode] = (vec, mask)
            if i < 12:
                for channel, ref in ((0, following), (2, final)):
                    other, available = ref[mode]
                    both = mask & available
                    cosine = np.einsum('...i,...i->...', vec, other)
                    result[mode][..., i, channel] = both
                    result[mode][..., i, channel+1] = np.where(both, cosine, 0.)
        if i == 12:
            final = now
        following = now
    return {mode: _pool(x) for mode, x in result.items()}


def angular_depth(z):
    """Use the same FP64 libm path for all strides, alignments and batch sizes."""
    return np.fromiter((math.atan(t) for t in z.flat), dtype=np.float64,
                       count=z.size).reshape(z.shape)


def features(rays, *, depth_m=None, rgb=None, H=None, Z=None):
    """Return independent FP64 blocks. Omitted modalities have no output keys.

    Each action yields 432 columns per block, ordered by arrival, velocity,
    historic third and channel. last_position and last_depth have 144 columns
    each, from slot 12 only. Position channels are support, u, v and bounded
    axial distance. Depth channels are support, signed gap, proximity and
    farther-return indicator. Visual channels are support and cosine to the
    next slot, then support and cosine to the last slot. The two H controls
    are always returned with H. Each call uses only the given history.
    """
    out = {}
    position = np.stack((rays.visible, (rays.col+.5)/WIDTH, (rays.row+.5)/HEIGHT,
                         angular_depth(rays.z)), -1)
    _split(out, 'position', np.where(rays.visible[..., None], position, 0.))
    if depth_m is not None:
        _split(out, 'depth', _depth(rays, depth_m))
    for key, data in (('rgb', rgb), ('H', H), ('Z', Z)):
        if data is not None:
            out.update(_visual(rays, data, key))
    require(all(np.isfinite(x).all() for x in out.values()), 'nonfinite C11 block')
    return out
