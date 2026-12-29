"""C10-D: blind action rays and evaluator-only historical change support."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.geometry import _anchors, _motion
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.prepare import canon, save, sha
from wms.safemove import require

PREP = '22d22eb2f7431ffb2b7668d5cbb225a7991e3e2bbad5da12b17c5589cda4f4ca'
TICKS = np.arange(0, 48, 4)
ROWS, COLS, TILE = 30, 52, 12
HEIGHT, WIDTH = ROWS*TILE, COLS*TILE
FIELDS = ('inside', 'unknown', 'count', 'one', 'four')


def rays(camera_cv, K_rgb, actions_m, t_s):
    """Origin + *axial* depth times direction, in the final camera frame."""
    pose, k, a, t = (np.asarray(x, dtype=np.float64)
                     for x in (camera_cv, K_rgb, actions_m, t_s))
    require(pose.shape == (49, 4, 4) and k.shape == (3, 3)
            and t.shape == (49,) and a.shape == (34, 3)
            and all(np.isfinite(q).all() for q in (pose, k, a, t))
            and np.allclose(t, np.arange(49)/24, atol=1e-6, rtol=0)
            and np.allclose(pose[-1], np.eye(4), atol=1e-5)
            and k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
            and not a[:, 1].any() and np.array_equal(canon(a), np.arange(34))
            and (np.linalg.norm(a, axis=1) == 0).sum() == 1, 'CF registration')
    v, u = (np.indices((ROWS, COLS))+.5)*TILE-.5
    src = np.stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)), -1)
    direction = np.einsum('tij,rcj->trci', pose[TICKS, :3, :3], src)
    origin = np.broadcast_to(pose[TICKS, None, None, :3, 3], direction.shape)
    return dict(ticks=TICKS, origin=origin, direction=direction, actions_m=a)


def review(x, y, z, anchor, k):
    """Apply the frozen C9 3x3 depth-min test, retaining out-of-map/missing."""
    j, b, d = anchor
    require(j == 48, 'only the query frame may contradict history')
    zr = b[2, 0]*x + b[2, 1]*y + b[2, 2]*z + b[2, 3]
    fx = np.zeros_like(zr)
    np.divide(1., zr, out=fx, where=zr > .05)
    u = np.rint(k[0, 2]+k[0, 0]*(b[0, 0]*x+b[0, 1]*y+b[0, 2]*z+b[0, 3])*fx)
    v = np.rint(k[1, 2]+k[1, 1]*(b[1, 0]*x+b[1, 1]*y+b[1, 2]*z+b[1, 3])*fx)
    live = (zr > .05) & (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    near = np.zeros_like(zr)
    near[live] = d[v[live].astype(int), u[live].astype(int)]
    changed = live & (near > zr+.16)
    require(np.array_equal(changed, _motion(0, [anchor], x, y, z, k)), 'C9 review drift')
    return changed, near <= 0


def masks(x, y, z, a):
    """Clamped sweep in right, down, forward coordinates. Exclude start overlap."""
    height2 = np.maximum(0., np.abs(y)-.30)**2
    outside = x*x+z*z+height2 > .205**2
    for dx, _, dz in a:
        length2 = dx*dx+dz*dz
        if length2 == 0:
            yield np.zeros_like(outside)
            continue
        alpha = np.clip((x*dx+z*dz)/length2, 0., 1.)
        yield outside & ((x-dx*alpha)**2+(z-dz*alpha)**2+height2 < .195**2)


def grid_count(index):
    counts = np.bincount(index, minlength=ROWS*COLS)
    require(counts.max() <= TILE**2, 'duplicate pixel')
    return counts.reshape(ROWS, COLS).astype(np.uint8)


def measure(d, p, k, a, anchor):
    """Each old pixel produces at most one count per action per channel."""
    v, u = np.nonzero(d > 0)
    valid = grid_count((v//TILE)*COLS+u//TILE)
    b = d[v, u].astype(float)
    dx, dy = b*((u-k[0, 2])/k[0, 0]), b*((v-k[1, 2])/k[1, 1])
    x, y, z = (row[0]*dx + row[1]*dy + row[2]*b + row[3] for row in p[:3])
    # Rejection by a conservative envelope. No action can reach outside it.
    bound = np.abs(a).max(0)+.20
    keep = (np.abs(x) <= bound[0]) & (np.abs(z) <= bound[2]) & (np.abs(y) <= .50)
    u, v, x, y, z = (q[keep] for q in (u, v, x, y, z))
    changed, unknown = review(x, y, z, anchor, k)
    idx = (v//TILE)*COLS+u//TILE
    center = ((v % TILE) == 6) & ((u % TILE) == 6)
    grid = np.isin(v % TILE, (3, 9)) & np.isin(u % TILE, (3, 9))
    out = {k: np.empty((len(a), ROWS, COLS), np.uint8) for k in FIELDS}
    for j, inside in enumerate(masks(x, y, z, a)):
        picked = inside & changed
        for name, selection in zip(FIELDS, (inside, inside & unknown, picked,
                                            picked & center, picked & grid), strict=True):
            out[name][j] = grid_count(idx[selection])
    out['valid'] = valid
    return out


def targets(depth_m, camera_cv, K_rgb, actions_m):
    poses, k, a = (np.asarray(x, dtype=np.float64) for x in (camera_cv, K_rgb, actions_m))
    require(depth_m.shape == (49, HEIGHT, WIDTH) and np.isfinite(depth_m).all()
            and depth_m.min() >= 0, 'depth geometry')
    anchor, = _anchors(depth_m, poses, (48,))
    rows = [measure(depth_m[t], poses[t], k, a, anchor) for t in TICKS]
    t = {name: np.stack([r[name] for r in rows], axis=int(name != 'valid'))
         for name in rows[0]}
    require((t['inside'] <= t['valid']).all()
            and ((t['unknown'].astype(int)+t['count']) <= t['inside']).all()
            and (t['one'] <= 1).all() and (t['four'] <= 4).all()
            and (t['one']+t['four'] <= t['count']).all(), 'support partition')
    return t


def emit(path, data):
    with path.open('xb') as f:
        np.savez_compressed(f, **data)
    return sha(path)


def main(out, prep, start, stop):
    require(0 <= start < stop <= 321 and sha(prep/'done.json') == PREP, 'C9 input')
    info = verify_input(prep)
    roster = json.loads((prep/'geo/index.json').read_bytes())
    require(set(roster) == {f'{i:03d}' for i in range(321)}, 'all histories')
    for name in ('blind', 'targets'):
        (out/name).mkdir()
    done = dict(start=start, stop=stop, source=info['geo'], prep=PREP, blind={}, targets={})
    for j in range(start, stop):
        key = f'{j:03d}'
        path = prep/'geo'/(key+'.npz')
        require(sha(path) == roster[key], 'geometry source')
        with np.load(path, allow_pickle=False) as f:
            require(set(f.files) == {'depth_m', 'camera_cv', 'K_rgb', 'actions_m', 't_s'},
                    'archive boundary')
            pose, k, a = (f[n] for n in ('camera_cv', 'K_rgb', 'actions_m'))
            x = rays(pose, k, a, f['t_s'])
            done['blind'][key] = emit(out/'blind'/path.name, x)
            y = targets(f['depth_m'], pose, k, a)
            done['targets'][key] = emit(out/'targets'/path.name, y)
        print('sealed', key, flush=True)
    save(out/'done.json', done)


if __name__ == '__main__':
    destination, source, start, stop = sys.argv[1:]
    main(Path(destination), Path(source), int(start), int(stop))
