"""I7. An advisory constraint from public depth only. No access to identity."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68G_relations.feedback import digest, seal
from .review import PUBLIC, PRED, TARGET, warnings
from .trace import TAPS, roster
from .bind import save


def restrict(old, now, support):
    return now | (old & support)


def local(z, hit, plane):
    f.check(z.shape == (3, hit.shape[-1]) and plane.shape == hit.shape, 'rays')
    stable = (z > 0).all(0) & (np.ptp(z, axis=0) <= .001)
    pair = (z[[0, 2]] > 0).all(0) & (abs(z[0]-z[2]) <= .001)
    return dict(sphere=(hit & stable).any(1), plane=(plane & stable).any(1),
                now3=hit.any(1), now2=plane.any(1),
                pair=(hit & pair).any(1), misplaced=(hit & np.roll(stable, len(stable)//2)).any(1))


def coverage(depth, camera, k, actions):
    f.check(depth.shape == (49, 1560) and (depth >= 0).all()
            and np.allclose(camera[f.FRAMES], np.eye(4), rtol=0., atol=1.e-9),
            'registered recent frames')
    basis = f.motion_basis(actions)
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    rays = f.rays(12*x+6, 12*y+6, k, np.eye(3))
    dist = []
    for t, z in enumerate(depth):
        xyz = z[:, None]*rays @ camera[t, :3, :3].T + camera[t, :3, 3]
        d = np.stack([f.swept_distance(xyz, actions),
                      f.swept_distance(xyz @ basis, actions @ basis)])
        d[:, :, z == 0] = np.inf
        dist.append(d.min(2))
    hit = np.stack(dist) < f.RADIUS-.001
    tip = (depth[-1] > 0) & (d < f.RADIUS-.001)
    result = local(depth[f.FRAMES], *tip)
    for j, tag in enumerate(('3', '2')):
        result['all'+tag] = hit[:, j].any(0)
        result['taps'+tag] = hit[list(TAPS), j].any(0)
        result['older'+tag] = hit[np.setdiff1d(np.arange(49), f.FRAMES), j].any(0)
    return result, np.stack(dist)


def predict(public, updated):
    f.check(digest(public) == PUBLIC and digest(updated/'pred.npz') == PRED, 'frozen')
    with np.load(public) as data:
        z = data['z'].reshape(39, 49, -1).astype(float)
        pose, k, act = data['pose'], data['k'], data['action']
        f.check(np.array_equal(z > 0, data['valid'].reshape(z.shape)), 'coverage')
    with np.load(updated/'pred.npz') as p:
        g4, free, geo, motion = (p[key] >= .5 for key in ('g4', 'free', 'static', 'static_free'))
    records, distances = zip(*(coverage(z[h], pose[h], k[h], act[h]) for h in range(39)), strict=True)
    hint = {key: np.stack([r[key] for r in records]) for key in records[0]}
    f.check(np.array_equal(hint['now2'], geo), 'frozen geometry')
    pred = dict(g4=g4, free=free, static_free=motion,
                static_protect=restrict(geo, motion, hint['sphere']))
    for key, flag in hint.items():
        pred['protect_'+key] = restrict(g4, free, flag)
        pred['independent_'+key] = free | flag
    return pred, np.stack(distances)


def main(out, public, update, target, judge):
    pred, dist = predict(public, update)
    saved = save(out, 'pred.npz', **pred, distances=dist)
    f.check(digest(target) == TARGET, 'labels')
    focus, col = roster(judge)
    with np.load(target) as data:
        y, contact = data['y'], data['contact']
    f.check(np.array_equal(y, col('y')) and np.array_equal(contact, col('contact')), 'label join')
    stable = y.reshape(13, 3, 34).all(1).repeat(3, axis=0)
    withdrawn = pred['g4'] & ~pred['free']
    result = {}
    for name, alarm in pred.items():
        def audit(s):
            return dict(**warnings(alarm[s], y[s], contact[s]),
                        stable_miss=int((~alarm[s] & stable[s]).sum()),
                        dynamic_miss=int((~alarm[s] & y[s] & ~stable[s]).sum()),
                        shared_recovered=int((alarm[s] & focus[s]).sum()),
                        restored=int((alarm[s] & withdrawn[s] & y[s]).sum()),
                        restored_false=int((alarm[s] & withdrawn[s] & ~y[s]).sum()))
        result[name] = dict(total=audit(slice(None)),
                            parents=[audit(slice(i, i+3)) for i in range(0, 39, 3)])
    f.csv_write(out/'actions.csv', [dict(h=h, a=a, y=int(y[h, a]), contact=int(contact[h, a]),
                                         focus=int(focus[h, a]),
                                         **{k: int(v[h, a]) for k, v in pred.items()})
                                    for h, a in np.ndindex(y.shape)])
    seal(out, public=PUBLIC, frozen=PRED, target=TARGET, predictions=saved,
         ledger=digest(out/'actions.csv'), results=result, main='protect_sphere',
         scope='public-centre F3 advisory, no new depth, no movement permission')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
