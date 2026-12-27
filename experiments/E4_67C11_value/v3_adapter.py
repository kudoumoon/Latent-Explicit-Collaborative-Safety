"""Replay native SMB observations through frozen V3. No labels, routes or file access.

The trusted caller supplies the unit UP vector in query CV coordinates from
camera calibration. An identity terminal camera alone does not establish gravity.
The measured camera centre is the centre of the upright capsule, as in C8-G5.
"""
import numpy as np

from wms.cover import LIMIT
from wms.directed import DirectedMemory
from wms.safemove import require, validate
from wms.spatial import Body, EPS, Observation

# (u0, du, v0, dv). C8-G5 for 832, largest centred integer stride for 624.
# Neither grid interpolates depth. UE's irregular depth_uv cannot use this codec.
GRIDS = {(480, 832): (21, 10, 4, 8), (360, 624): (35, 7, 3, 6),
         (720, 1280): (8, 16, 6, 12)}
HEIGHT_TOL = 1e-6
CV_GL = np.diag([1., -1., -1., 1.])


class Unsupported(ValueError):
    """A known V3 limitation. Corrupt input and internal failures still stop replay."""


def basis_cv(camera_cv, up_cv):
    """Rows map query CV to first-camera horizontal right, forward and up."""
    if up_cv is None:
        raise Unsupported('missing_gravity')
    up = np.asarray(up_cv, dtype=float)
    require(up.shape == (3,) and abs(np.linalg.norm(up)-1.) <= 1e-6, 'unit up vector')
    up = up / np.linalg.norm(up)
    right = np.cross(camera_cv[0, :3, 2], up)
    if np.linalg.norm(right) <= 1e-8:
        raise Unsupported('missing_heading')
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(up, right), up))


def horizontal(x, up_cv):
    """CV camera-to-world matrices and full candidate centre paths, in metres.

    Anchor the lattice to the first measured position and heading before any
    discretisation. Do not flatten heights here. The caller can audit deviations.
    """
    camera = x['camera_cv'].astype(float)
    axes = basis_cv(camera, up_cv)
    poses = camera.copy()
    poses[:, :3, :3] = axes @ camera[:, :3, :3]
    poses[:, :3, 3] = (camera[:, :3, 3] - camera[0, :3, 3]) @ axes.T
    poses[:, 2, 3] += 1.
    paths = poses[-1, :3, 3] + x['request_cv'][..., :3, 3].astype(float) @ axes.T
    return poses, paths


def _archive(y, bank):
    """Recheck the channels retained by intake.load, which verifies both hashes.

    RGB was validated at intake and has no stored array in this archive.
    """
    action = 'actions_m' if bank else 'command_m'
    fields = {'K_rgb', 'camera_cv', 't_s', 'depth_m', 'valid', action}
    optional = {'depth_uv', 'path_m', 'fractions', 'prefix_m', 'yaw_deg'}
    require(fields <= y.keys() <= fields | optional, 'archive field boundary')
    require(all(isinstance(v, np.ndarray) and v.dtype.kind in 'buif'
                and np.isfinite(v).all() for v in y.values()), 'archive numerical fields')
    t, p, k = y['t_s'], y['camera_cv'], y['K_rgb']
    require(t.ndim == 1 and t.size and abs(float(t[0])) < 1e-4
            and (np.diff(t.astype(float)) > 0).all(), 'archive clock')
    require(p.shape == (len(t), 4, 4) and np.allclose(p[-1], np.eye(4), atol=1e-4)
            and np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-5), 'archive anchor')
    r = p[:, :3, :3].astype(float)
    require(np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
            and np.allclose(np.linalg.det(r), 1., atol=1e-3), 'archive rotation')
    d, m = y['depth_m'], y['valid']
    require(d.ndim == 3 and len(d) == len(t) and m.dtype == np.bool_
            and (d >= 0).all() and np.array_equal(m, d > 0), 'archive depth')
    h, w = d.shape[1:]
    if 'depth_uv' in y:
        u = 16 + ((np.arange(80) + .5) * 15.6).astype(int)
        v = np.arange(60)*12 + 6
        require((h, w) == (60, 80) and np.array_equal(
                y['depth_uv'], np.stack(np.meshgrid(u, v), -1)), 'archive depth_uv')
        h, w = 720, 1280
    require(k.shape == (3, 3) and min(k[0, 0], k[1, 1]) > 0 and np.linalg.det(k) > 0
            and 0 <= k[0, 2] < w and 0 <= k[1, 2] < h
            and np.allclose(k[2], [0, 0, 1]), 'archive intrinsics')
    require(y[action].shape == ((34, 3) if bank else (3,))
            and (not bank or np.allclose(y[action][1], 0)), 'archive command')


def _check(x, protocol, archived):
    """Require the numerical interface, including the observed/proposed time split."""
    require(protocol in ('main', 'f1_control', 'counterfactual', 'diverse'), 'protocol')
    plan = {'query_index', 'request_index', 'request_cv'}
    if protocol == 'counterfactual':
        plan.add('request_s')
    require(plan <= x.keys() and all(isinstance(x[k], np.ndarray)
            and x[k].dtype.kind in 'iuf' and np.isfinite(x[k]).all() for k in plan), 'plan')
    bank = 'actions_m' in x
    y = {k: a for k, a in x.items() if k not in plan}
    if archived:
        _archive(y, bank)
    else:
        validate(y, depth=True, bank=bank)
    n = len(x['t_s'])
    a = x['actions_m'] if bank else x['command_m'][None]
    p = x['request_cv']
    require(p.ndim == 4 and p.shape[0] == len(a) and p.shape[1] > 1
            and p.shape[2:] == (4, 4) and np.allclose(p[:, 0], np.eye(4))
            and np.allclose(p[:, :, 3], [0, 0, 0, 1])
            and np.allclose(p[:, -1, :3, 3], a+x.get('prefix_m', 0), atol=1e-5), 'plan poses')
    r = p[..., :3, :3].astype(float)
    require(np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-5)
            and (np.linalg.det(r) > 0).all(), 'plan rotation')
    require(x['query_index'].shape == () and x['query_index'] == n-1
            and np.array_equal(x['request_index'], np.arange(p.shape[1])), 'query clock')
    if protocol in ('counterfactual', 'diverse'):
        steps = 121 if protocol == 'counterfactual' else 13
        require(n == 49 and np.allclose(x['t_s'], np.arange(49)/24, atol=1e-6, rtol=0)
                and p.shape[1] == steps and x['depth_m'].shape[1:] == (360, 624),
                'native dynamic grid')
        require(np.array_equal(p[:, :, :3, 3], a[:, None]*np.linspace(0., 1., steps)[None, :, None])
                and np.all(r == np.eye(3)), 'dynamic straight proposals')
        if protocol == 'counterfactual':
            require(np.array_equal(x['request_s'], np.linspace(0., 1., steps)), 'plan clock')
    require(Body.radius == .2 and Body.half == .3 and EPS == .001 and LIMIT == 19520,
            'frozen V3 configuration')


def reduced(k, depth):
    """Return pinhole calibration and unmodified native samples for the V3 codec."""
    shape = depth.shape[1:]
    if shape not in GRIDS:
        raise Unsupported('unsupported_resolution')
    if k[0, 1] != 0 or k[1, 0] != 0:
        raise Unsupported('camera_skew')
    u0, du, v0, dv = GRIDS[shape]
    u, v = u0 + du*np.arange(80), v0 + dv*np.arange(60)
    sub = k.astype(float)
    sub[:2, 2] -= [u0, v0]
    sub[:2] /= np.array([[du], [dv]])
    for j, coords in enumerate((u, v)):
        native = (coords-k[j, 2])/k[j, j]
        codec = (np.arange(len(coords))-sub[j, 2])/sub[j, j]
        require(np.allclose(native, codec, atol=1e-12, rtol=0), 'native ray centres')
    return sub, depth[:, v[:, None], u]


def _write(poses, clock, k, depth, offset, log):
    """The only writing step. No proposals or future poses inform the direction."""
    valid = (depth > .05) & (depth < 100.)
    log['empty'] = (offset + np.flatnonzero(~valid.any((1, 2)))).tolist()
    if log['empty']:
        raise Unsupported('empty_sensor')
    # V3's band codec requires exactly one metre, after the height audit.
    gl = poses @ CV_GL
    gl[:, 2, 3] = 1.
    r = gl[offset:, :3, :3]
    if not np.allclose(r.swapaxes(1, 2) @ r, np.eye(3), atol=1e-5):
        raise Unsupported('camera_rotation')
    headings = 0
    memory = DirectedMemory('pose')
    payloads = []
    for tick, pose in enumerate(gl[offset:]):
        j = offset + tick
        if tick:
            memory.commit(str(j), gl[j-1:j+1, :3, 3])
        if j:
            delta = pose[:2, 3] - gl[j-1, :2, 3]
        if not j or np.linalg.norm(delta) == 0.:
            headings += 1
            delta = -pose[:2, 2]
            if np.linalg.norm(delta) <= 1e-8:
                raise Unsupported('missing_heading')
        direction = np.r_[delta/np.linalg.norm(delta), 0.]
        obs = Observation(tick, float(clock[j]), depth[tick], valid[tick], k,
                          pose, 1., 0., 'SMB-native-z-centres', True)
        event = memory.update(obs, direction)
        payloads.append(int(event['payload']))
    state = memory.snapshot()
    require(not state.reason and state.tick == len(payloads)-1 and state.config.ttl == 24
            and max(payloads) <= LIMIT, 'frozen V3 state')
    log.update(peak=max(payloads), last=payloads[-1], headings=headings, state=state.digest(),
               surface=len(state.surface), free=len(state.free), updates=len(payloads),
               ttl_ticks=state.config.ttl,
               window_s=float(clock[-1]-clock[max(offset, len(clock)-25)]))
    return state


def _unknown(reason):
    return dict(unsupported=reason, decision='UNKNOWN', sufficient=False, physical=None,
                reason=reason, gap=None, source=None, missing=None, required=None)


def _query(state, points, offset, grid):
    # All supplied nodes enter the sweep, including a shared prefix and any bend.
    # Yaw does not change an upright capsule. No proposal is committed.
    if len(points) > 128:
        return _unknown('too_many_nodes')
    if np.max(abs(points[:, 2]-1.)) > HEIGHT_TOL:
        return _unknown('nonhorizontal_path')
    path = points.copy()
    path[:, 2] = 1.
    if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 6.:
        return _unknown('path_over_6m')
    row = state.query('proposal', path)
    del row['candidate']
    row.update(unsupported=None, tick=row['tick']+offset)
    if row['decision'] == 'PASS':
        require(row['sufficient'] and row['missing'] == 0
                and row['reason'] == 'sampled_free', 'V3 free coverage')
    elif row['decision'] == 'REJECT':
        require(row['sufficient'] and row['physical'] == 'PENETRATION', 'V3 rejection')
    else:
        require(row['decision'] == 'UNKNOWN' and not row['sufficient'], 'V3 decision')
    source = row['source']
    if source is not None:
        y, x = divmod(source['pixel'], 80)
        u0, du, v0, dv = grid
        source.update(tick=source['tick']+offset, native_uv=[u0+du*x, v0+dv*y])
    return row


def replay(x, *, up_cv, protocol='main', current_only=False, archived=False):
    """Return compact diagnostics and one read-only result per served proposal.

    The current-frame control preserves the full replay's initial lattice, final
    timestamp and last measured displacement. Its V3 tick starts at zero. Returned
    query and source ticks always address original observations. Set archived
    only for an RGB-free intake.load result with its input digests verified.
    """
    require(type(current_only) is bool, 'current_only')
    require(type(archived) is bool, 'archived')
    _check(x, protocol, archived)
    clock = x['t_s']
    n = len(clock)
    offset = n-1 if current_only else 0
    log = dict(frames=n, current_only=current_only, unsupported=None, state=None,
               updates=0, peak=None, last=None, missing=None, required=None, queries=0)
    try:
        if 'depth_uv' in x:
            raise Unsupported('nonuniform_depth_uv')
        if clock[offset] < 0:
            raise Unsupported('negative_clock')
        poses, paths = horizontal(x, up_cv)
        dz = float(abs(poses[:, 2, 3]-1.).max())
        log.update(max_dz=dz, up_cv=np.asarray(up_cv, dtype=float).tolist())
        if dz > HEIGHT_TOL:
            raise Unsupported('variable_height')
        k, depth = reduced(x['K_rgb'], x['depth_m'][offset:])
        log['grid'] = GRIDS[x['depth_m'].shape[1:]]
        state = _write(poses, clock, k, depth, offset, log)
    except Unsupported as error:
        log['unsupported'] = str(error)
        return log, [_unknown(str(error)) for _ in x['request_cv']]

    rows = [_query(state, p, offset, log['grid']) for p in paths]
    if len(rows) > 1:
        reverse = [_query(state, p, offset, log['grid']) for p in paths[::-1]]
        require(rows == reverse[::-1], 'candidate order changed V3 result')
    require(state.digest() == log['state'], 'V3 candidate mutated history')
    measured = [row for row in rows if row['unsupported'] is None]
    log['queries'] = len(measured)
    if measured:
        for field in ('missing', 'required'):
            log[field] = sum(row[field] for row in measured)
    return log, rows
