"""Numeric-only contract for SafeMoveBench V11 main development observations."""
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(x, *, depth, bank):
    action = 'actions_m' if bank else 'command_m'
    required = {'rgb', 'camera_cv', 'K_rgb', 't_s', action}
    optional = {'path_m', 'fractions', 'prefix_m', 'yaw_deg'}
    if depth:
        required.update({'depth_m', 'valid'})
        optional.add('depth_uv')
    require(required <= set(x) <= required | optional, 'field boundary')
    for k, a in x.items():
        require(isinstance(a, np.ndarray) and a.dtype.kind in 'buif', 'type ' + k)
        if a.dtype.kind == 'f':
            require(np.isfinite(a).all(), 'nonfinite ' + k)
    im = x['rgb']
    n, h, w, c = im.shape
    require(n and h and w and c == 3 and im.dtype == np.uint8, 'rgb')
    t, p, k = x['t_s'], x['camera_cv'], x['K_rgb']
    require(t.shape == (n,) and abs(float(t[0])) < 1e-4 and
            (np.diff(t.astype(float)) > 0).all(), 'clock')
    require(k.shape == (3, 3) and min(k[0, 0], k[1, 1]) > 0 and
            np.allclose(k[2], [0, 0, 1]) and 0 <= k[0, 2] < w and 0 <= k[1, 2] < h
            and np.linalg.det(k) > 0, 'intrinsics')
    require(p.shape == (n, 4, 4) and np.allclose(p[-1], np.eye(4), atol=1e-4)
            and np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-5), 'anchor')
    r = p[:, :3, :3].astype(float)
    require(np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
            and np.allclose(np.linalg.det(r), 1, atol=1e-3), 'rotation')
    require(x[action].shape == ((34, 3) if bank else (3,)), 'command')
    if bank:
        require(np.allclose(x[action][1], 0), 'stop')
    if depth:
        d, m = x['depth_m'], x['valid']
        require(d.shape == m.shape and m.dtype == np.bool_ and d.ndim == 3
                and len(d) == n and (d >= 0).all() and np.array_equal(m, d > 0), 'depth')
        if 'depth_uv' in x:
            u = 16 + ((np.arange(80) + .5) * 15.6).astype(int)
            v = np.arange(60) * 12 + 6
            require((h, w) == (720, 1280) and d.shape[1:] == (60, 80)
                    and np.array_equal(x['depth_uv'], np.stack(np.meshgrid(u, v), -1)), 'uv')
        else:
            require(d.shape[1:] == (h, w), 'dense map')
    return x


def requested(x):
    return x['actions_m'][0] if 'actions_m' in x else x['command_m']


def compare_views(full, rgb, last):
    """Check actual reader calls, including unchanged CV reference and command."""
    for view, depth in [(rgb, False), (last, True)]:
        validate(view, depth=depth, bank='actions_m' in full)
        keys = set(full) if depth else set(full) - {'depth_m', 'valid', 'depth_uv'}
        require(set(view) == keys, 'view protocol')
        for k in keys:
            a = full[k]
            if depth and k in {'rgb', 'camera_cv', 'depth_m', 'valid'}:
                a = a[-1:]
            if depth and k == 't_s':
                a = np.zeros(1)
            require(np.array_equal(a, view[k]), 'view mismatch ' + k)
