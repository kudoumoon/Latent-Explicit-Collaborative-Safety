"""A finite post with the same horizontal collision geometry and matched address."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C5_value.panel import setup, changed, scene, EVENTS, LENGTHS, K, check, sha
from experiments.E4_67C4_safety.change import patch
from experiments.E4_67C4_safety.fixtures import F, distances, Body, EPS, path
from experiments.E4_67C5_value.geometry import INPUT

HEIGHT = 1.06


def render(w, tick, state):
    """Camera below every post top. Rays above the closest top also clear farther posts."""
    check(w.poses[tick, 2, 3] == 1 and np.array_equal(w.poses[tick, 2, :3], [0, -1, 0]),
          'level camera')
    empty = replace(w, centers=w.centers[:0], radii=w.radii[:0])
    rgb, depth, owner = scene._render(w, tick, 832, 480)
    if state.startswith('color'):
        rgb[owner == int(state[-1])] = [35, 174, 228]
    room, background, _ = scene._render(empty, tick, 832, 480)
    above = (owner >= 0) & (1+((239.5-np.arange(480))/F)[:, None]*depth > HEIGHT)
    short, dep = rgb.copy(), depth.copy()
    short[above] = room[above]
    dep[above] = background[above]
    check(np.isfinite(dep).all() and (dep >= depth).all(), 'depth')
    return rgb, short, depth, dep


def addresses(w, depth):
    y, x = np.indices((32, 832))
    rays = np.stack(((x-415.5)/F, (y+224-239.5)/F, np.ones_like(x)), -1)
    t = w.poses[4]
    p = (rays*depth[224:256, :, None]).reshape(-1, 3) @ t[:3, :3].T+t[:3, 3]
    loc = []
    for axis in w.axes:
        hit = distances(p, path(axis, .8), Body.half) < Body.radius-EPS
        counts = hit.reshape(32, 26, 32).sum((0, 2))
        check(counts.max() > 0, 'center witness')
        loc.append(7*26+int(counts.argmax()))
    check(loc[0] != loc[1], 'same address')
    return loc


def main(out, old):
    check(sha(old/'index.json') == INPUT and (old/'exit').read_text().strip() == '0', 'full')
    past = json.loads((old/'index.json').read_bytes())
    (out/'numeric').mkdir()
    samples, audit = [], []
    for g in range(24):
        w = setup(g)
        base = [render(w, t, 'static') for t in range(13)]
        loc = addresses(w, base[4][2])
        check(loc == addresses(w, base[4][3]) and np.array_equal(w.poses[4], w.poses[8]), 'pose')
        check((base[4][2] != base[4][3]).any(), 'height manipulation')
        for state in EVENTS:
            post = changed(w, state)
            frames = base if state == 'static' else base[:7]+[
                render(post, t, state) for t in range(7, 13)]
            for t in range(1, 13):
                check(scene.gap(w if t < 7 else post, w.poses[t-1, :2, 3],
                                w.poses[t, :2, 3]).min() > EPS, 'observed path')
            if state.startswith('color'):
                for t in range(7, 13):
                    for k in (2, 3):
                        check(np.array_equal(base[t][k], frames[t][k]), 'depth on recolor')
            i = len(samples)
            source = old/'numeric'/f'{i:03d}.npz'
            check(sha(source) == past[i]['file'], 'C5 sample')
            full, short = (np.stack([f[j] for f in frames]) for j in (0, 1))
            with np.load(source, allow_pickle=False) as a:
                check(np.array_equal(a['camera_cv'], w.poses) and np.array_equal(K, a['K_rgb'])
                      and np.array_equal(a['rgb'], full) and np.array_equal(a['t_s'], np.arange(13)/24),
                      'historical match')
            p = out/'numeric'/source.name
            with p.open('xb') as f:
                np.savez_compressed(f, rgb=short, camera_cv=w.poses, K_rgb=K, t_s=np.arange(13)/24)
            prefix = hashlib.sha256(short[:5].tobytes()).hexdigest()
            check(i % 7 == 0 or samples[i-i % 7]['prefix'] == prefix, 'early prefix')
            samples.append(dict(past[i], file=sha(p), prefix=prefix))
            y = [[scene.truth(post, side, length) for length in LENGTHS] for side in (0, 1)]
            audit.append(dict(g=g, event=state, loc=loc, truth=y,
                              rgb=[patch(a[[4, 8]], loc).tolist() for a in (full, short)]))
        print('verified layout', g, flush=True)
    check(len(samples) == len(past) == 168, 'scope')
    with (out/'audit.json').open('x') as f:
        json.dump(audit, f, allow_nan=False)
    with (out/'index.json').open('x') as f:
        json.dump(samples, f, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
