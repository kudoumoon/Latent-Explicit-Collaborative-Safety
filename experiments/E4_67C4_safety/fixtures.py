"""Analytic matched-pose changes. Only rendered inputs are sent to HY."""
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from experiments.E4_61_exchange import scene
from experiments.E4_66C_hy.calibration import calibrate
from experiments.E4_67C2_local.run import sha, check
from wms.spatial import Body, EPS, distances

F = 640*480/720
K = np.array([[F, 0., 415.5], [0., F, 239.5], [0., 0., 1.]])
LENGTHS = (.4, .6, .8)
STATES = ('static', 'remove0', 'remove1', 'color0', 'color1')


def world(angle, first, flip, seen):
    widths = (.008, .04)
    w = scene.make((first, first), widths[::-1] if flip else widths, angle=angle)
    w.poses[:, 1, 3] = np.r_[np.linspace(-1.35, -.3, 5), -.25, -.2, -.25, -.3, -.225, -.15, -.075, 0.]
    for i, pose in enumerate(w.poses):
        phase = np.clip((i-8)/4 if seen else (i-4)/3, 0., 1.)
        c, s = np.cos(np.pi*phase), np.sin(np.pi*phase)
        pose[:3, :3] = [[c, 0., s], [-s, 0., c], [0., -1., 0.]]
        if i:
            check(scene.gap(w, w.poses[i-1, :2, 3], pose[:2, 3]).min() > EPS, 'history')
    check(np.array_equal(w.poses[4], w.poses[8]) == seen, 'registration')
    return w


def path(axis, length):
    return np.array([[0., 0., 1.], [*(axis*length), 1.]])


def targets(depth, pose, axes):
    y, x = np.indices(depth.shape)
    rays = np.stack(((x-415.5)/F, (y-239.5)/F, np.ones_like(x)), -1)
    p = (rays*depth[..., None]).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    result = []
    for axis in axes:
        inside = distances(p, path(axis, .8), Body.half) < Body.radius-EPS
        counts = inside.reshape(15, 32, 26, 32).sum((1, 3)).ravel()
        check(counts.max() > 0, 'no measured support')
        result.append(int(counts.argmax()))
    check(len(set(result)) == 2, 'ambiguous address')
    return result


def frame(w, i, state):
    rgb, high, owner = scene._render(w, i, 832, 480)
    if state.startswith('color'):
        rgb[owner == int(state[-1])] = [35, 174, 228]
    low = scene._render(w, i, 80, 60)[1]
    check(np.isfinite(low).all() and np.isfinite(high).all(), 'depth')
    return rgb, low, high if i in (4, 8) else None


def main(out):
    folder = out/'numeric'
    folder.mkdir()
    records, entries = [], []
    for group, spec in enumerate(product((26, 30, 34), (.52, .6, .72), (False, True))):
        for seen in (True, False):
            w = world(*spec, seen)
            static = [frame(w, i, 'static') for i in range(13)]
            loc = targets(static[4][2], w.poses[4], w.axes)
            hashes = set()
            for state in STATES:
                post = w
                if state.startswith('remove'):
                    j = 1-int(state[-1])
                    post = replace(w, centers=w.centers[[j]], radii=w.radii[[j]])
                frames = static if state == 'static' else static[:7]+[
                    frame(post, i, state) for i in range(7, 13)]
                rgb, dep = [np.stack([v[j] for v in frames]) for j in (0, 1)]
                high = np.stack([frames[i][2] for i in (4, 8)])
                digest = hashlib.sha256()
                for a in (rgb, dep, high, w.poses, K):
                    digest.update(a.tobytes())
                hashes.add(digest.hexdigest())
                if seen or state == 'static':
                    idx = len(entries)
                    filename = folder/f'{idx:03d}.npz'
                    np.savez_compressed(filename, rgb=rgb, K_rgb=K, camera_cv=w.poses, t_s=np.arange(13)/24)
                    obs = out/f'{idx:03d}.npz'
                    np.savez_compressed(obs, dep=dep, high=high, loc=loc, axes=w.axes)
                    entries.append(dict(file=sha(filename), shape=[13, 480, 832],
                                        model=calibrate(K, 832, 480)[0].tolist()))
                labels = [[scene.truth(post, s, l) for l in LENGTHS] for s in range(2)]
                records.append(dict(group=group, spec=spec, seen=seen, state=state, i=idx,
                                    digest=digest.hexdigest(), obs=sha(obs), truth=labels))
            check(len(hashes) == (5 if seen else 1), 'visibility')
        print('layout', group, len(entries), flush=True)
    check(len(entries) == 108 and len(records) == 180, 'factorial')
    (out/'index.json').write_text(json.dumps(entries))
    (out/'truth.json').write_text(json.dumps(records))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
