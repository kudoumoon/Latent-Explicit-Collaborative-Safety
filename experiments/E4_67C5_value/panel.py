"""C5 independent layouts. HY only receives the numeric archive."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.fixtures import (
    world, frame, targets, check, LENGTHS, scene, K, calibrate, sha, STATES)

FAMILIES = ((26.5, .56, .72), (27.5, .60, .71), (29., .68, .54),
            (31., .72, .60), (32.5, .55, .66), (33.5, .64, .70))
WIDTHS = ((.008, .008), (.012, .012), (.008, .024), (.024, .008))
EVENTS = STATES+('move0', 'move1')


def setup(group):
    angle, a, b = FAMILIES[group//4]
    w = scene.make((a, b), WIDTHS[group % 4], angle=angle)
    return replace(w, poses=world(angle, a, False, True).poses)


def changed(w, event):
    if event.startswith('remove'):
        j = 1-int(event[-1])
        return replace(w, centers=w.centers[[j]], radii=w.radii[[j]])
    if event.startswith('move'):
        j = int(event[-1])
        centers = w.centers.copy()
        centers[j] -= .14*w.axes[j]
        return replace(w, centers=centers)
    return w


def main(out):
    folder = out/'numeric'
    folder.mkdir()
    panel, samples = [], []
    prefixes = set()
    for g in range(24):
        w = setup(g)
        base = [frame(w, i, 'static') for i in range(13)]
        loc = targets(base[4][2], w.poses[4], w.axes)
        prefix = hashlib.sha256(np.stack([v[0] for v in base[:5]]).tobytes()).hexdigest()
        check(prefix not in prefixes, 'duplicate prefix')
        prefixes.add(prefix)
        for event in EVENTS:
            post = changed(w, event)
            for i in range(1, 13):
                check(scene.gap(w if i < 7 else post, w.poses[i-1, :2, 3],
                                w.poses[i, :2, 3]).min() > 0, 'unsafe approach')
            frames = base if event == 'static' else base[:7]+[
                frame(post, i, event) for i in range(7, 13)]
            rgb, dep = [np.stack([v[k] for v in frames]) for k in (0, 1)]
            i = len(samples)
            p = folder/f'{i:03d}.npz'
            np.savez_compressed(p, rgb=rgb, camera_cv=w.poses, K_rgb=K, t_s=np.arange(13)/24)
            samples.append(dict(file=sha(p), shape=[13, 480, 832], prefix=prefix,
                                model=calibrate(K, 832, 480)[0].tolist()))
            obs, audit = out/f'{i:03d}.npz', out/f'new{i:03d}.npz'
            np.savez_compressed(obs, dep=dep, loc=loc, old=base[4][2], axes=w.axes)
            np.savez_compressed(audit, fresh=frames[8][2])
            y = [[scene.truth(post, s, l) for l in LENGTHS] for s in (0, 1)]
            panel.append(dict(i=i, group=g, event=event, obs=sha(obs), audit=sha(audit), y=y))
        print('group', g, len(samples), flush=True)
    check(len(samples) == 168 and len(prefixes) == 24, 'scope')
    (out/'index.json').write_text(json.dumps(samples))
    (out/'panel.json').write_text(json.dumps(panel))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
