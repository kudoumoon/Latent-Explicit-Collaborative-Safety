"""C11. Necessary observation opportunities for V3's sampled free centres.

These are offline bounds. There is no retention domain, conflict resolution,
surface test or inference of continuous free space. No decision is emitted.
"""
import numpy as np

from wms.safemove import require
from wms.spatial import Body, Config, _target_cells
from . import v3_adapter as v3


STEP, TTL = Config.step, Config.ttl
STATES = ('never_seen', 'invalid_only', 'no_clearance', 'clear')


def _project(q, k, depth):
    """One OpenGL frame. Match spatial._frame, including ties and open cuts."""
    z = -q[:, 2]
    u = np.rint(k[0, 0]*q[:, 0]/np.maximum(z, .05)+k[0, 2]).astype(int)
    v = np.rint(-k[1, 1]*q[:, 1]/np.maximum(z, .05)+k[1, 2]).astype(int)
    h, w = depth.shape
    seen = (z > .05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    # _write builds the validity mask before _frame converts depth to FP64.
    # In particular float32(.05) widens to a value just above .05.
    raw = depth[v[seen], u[seen]]
    d = np.zeros(len(z))
    d[seen] = raw
    valid = np.zeros(len(z), bool)
    valid[seen] = (raw > .05) & (raw < 100.)
    valid &= (d > .05) & (d < 100.)
    clear = valid & (d-z >= .01)
    return seen.astype(np.uint8) + valid + clear, u, v


def _targets(path):
    """Apply the same proposal limits and height convention as v3_adapter._query."""
    if len(path) > 128:
        return 'too_many_nodes', None
    if np.max(abs(path[:, 2]-1.)) > v3.HEIGHT_TOL:
        return 'nonhorizontal_path', None
    path = path.copy()
    path[:, 2] = 1.
    if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 6.:
        return 'path_over_6m', None
    return None, _target_cells(path, Body(), STEP)


def _scan(x, gl, cells, small_k, sub, offset):
    """Each (frame, centre) is transformed once across the whole action bank."""
    xyz = cells*STEP
    k = x['K_rgb'].astype(float)
    depth = x['depth_m']
    u0, du, v0, dv = v3.GRIDS[depth.shape[1:]]
    z = np.empty((len(gl), len(cells)))
    levels = np.empty((2, *z.shape), np.uint8)
    uv = np.empty((*levels.shape, 2), int)
    for t, pose in enumerate(gl):
        q = (xyz-pose[:3, 3]) @ pose[:3, :3]
        z[t] = -q[:, 2]
        levels[0, t], u, v = _project(q, small_k, sub[t])
        uv[0, t, :, 0], uv[0, t, :, 1] = u0+du*u, v0+dv*v
        levels[1, t], uv[1, t, :, 0], uv[1, t, :, 1] = _project(q, k, depth[t])

    # Maxima are per cell, even for the union. A valid ray and its clearance
    # must always be witnessed jointly by a single sensor sample.
    windows = {'recent': levels[0, offset:], 'sampled': levels[0],
               'native': levels[1], 'union': levels.max(axis=0)}
    best = {key: values.max(axis=0) for key, values in windows.items()}

    def example(key, i):
        # Most recent observation attaining this cell's highest level.
        # For a never-seen cell show the final failed projection. A tie
        # between sampled and native at that tick goes to sampled.
        history = windows[key][:, i]
        t = len(gl)-1-int(history[::-1].argmax())
        source = int(key == 'native' or (key == 'union' and levels[1, t, i] > levels[0, t, i]))
        result = dict(cell=cells[i].tolist(), tick=t, time_s=float(x['t_s'][t]),
                      sampler=('sampled', 'native')[source], z_m=float(z[t, i]),
                      native_uv=None, depth_m=None, seen_ticks=int((history >= 1).sum()),
                      valid_ticks=int((history >= 2).sum()), clear_ticks=int((history == 3).sum()))
        if history.max():
            u, v = uv[source, t, i]
            result.update(native_uv=[int(u), int(v)], depth_m=float(depth[t, v, u]))
        return result

    def counts(ids):
        out = dict(cells=len(ids))
        for key, values in best.items():
            levels_here = values[ids]
            first = {}
            for level, name in enumerate(STATES):
                matches = ids[levels_here == level]
                if len(matches):
                    first[name] = example(key, matches[0])
            out[key] = dict(seen=int((levels_here >= 1).sum()),
                            valid=int((levels_here >= 2).sum()),
                            clear=int((levels_here == 3).sum()), first=first)
        return out

    return counts


def limits(x, up_cv, protocol):
    """Read an A0 archive. Each supported row needs the shared start plus extra.

    recent covers ages 0..24 on the V3 grid, sampled covers all V3 frames,
    native covers all original frames, union takes sampled OR native per cell.
    seen, valid and clear are cumulative cell counts. first contains the
    lexicographically first centre in each nonempty mutually exclusive class.
    An empty depth image is a measurable lack of valid rays here, even when
    it prevents V3 replay. Only intersect applicable rows when comparing.
    """
    v3._check(x, protocol, archived=True)
    require(STEP == .15 and TTL == 24, 'frozen V3 coverage')
    n = len(x['t_s'])
    offset = max(0, n-1-TTL)
    result = dict(unsupported=None, frames=n, window_start=offset, unique_cells=None,
                  start=None, terminal_blind=None, rows=[])
    try:
        if 'depth_uv' in x:
            raise v3.Unsupported('nonuniform_depth_uv')
        poses, paths = v3.horizontal(x, up_cv)
        if np.max(abs(poses[:, 2, 3]-1.)) > v3.HEIGHT_TOL:
            raise v3.Unsupported('variable_height')
        small_k, sub = v3.reduced(x['K_rgb'], x['depth_m'])
        gl = poses @ v3.CV_GL
        gl[:, 2, 3] = 1.
        r = gl[:, :3, :3]
        if not np.allclose(r.swapaxes(1, 2) @ r, np.eye(3), atol=1e-5):
            raise v3.Unsupported('camera_rotation')
    except v3.Unsupported as exc:
        result.update(unsupported=str(exc), rows=[
            dict(unsupported=str(exc), required=None, extra=None) for _ in x['request_cv']])
        return result

    eye = gl[-1, :3, 3]
    start = _target_cells(np.stack((eye, eye)), Body(), STEP)
    # Round 9 cm behind the eye to the nearest grid centre. Horizontal
    # distance <= .09 + sqrt(2)*.075 < .20 and vertical <= .165 < .30.
    # Axial depth <= -.09 + sqrt(3)*.075 < .05. This centre is required
    # even for STOP and cannot be supplied by the final camera alone.
    blind = np.rint((eye+.09*gl[-1, :3, 2])/STEP).astype(int)
    z = float((eye-blind*STEP) @ gl[-1, :3, 2])
    require((start == blind).all(axis=1).any() and z < .05, 'terminal near plane')
    result['terminal_blind'] = dict(cell=blind.tolist(), tick=n-1, z_m=z)

    groups = [start]
    for path in paths:
        reason, target = _targets(path)
        row = dict(unsupported=reason, required=None, extra=None)
        if target is not None:
            row['required'] = len(target)
            groups.append(target)
        result['rows'].append(row)
    cells, inv = np.unique(np.concatenate(groups), axis=0, return_inverse=True)
    indices = iter(np.split(inv.reshape(-1), np.cumsum([len(g) for g in groups[:-1]])))
    origin = next(indices)
    counts = _scan(x, gl, cells, small_k, sub, offset)
    result.update(unique_cells=len(cells), start=counts(origin))
    for row in result['rows']:
        if row['unsupported'] is None:
            extra = np.setdiff1d(next(indices), origin, assume_unique=True)
            require(len(extra)+len(origin) == row['required'], 'start outside sweep')
            row['extra'] = counts(extra)
    return result
