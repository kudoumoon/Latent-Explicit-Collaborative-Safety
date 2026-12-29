"""Training-only physical target. Never part of a single-command predictor."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C17_intent import intent
from experiments.E4_68B_value import learn as b
from wms.safemove import require


def verify(gap, count, archived):
    require(np.isfinite(gap).all() and np.array_equal(archived, count)
            and np.array_equal(gap < -intent.d.EPS, count > 0), 'C26 support mismatch')


def main(out, base, cache, seg, labels):
    info = b.replay.m.check(cache, b.a.s.CACHE)
    ids, = b.a.s.fit.cf.b.select(cache/'panel.npz', info['panel'], ('ids',))
    archive = intent.d.Archive(base, 'panel')
    y = b.a.physical(seg, ids)
    gap = np.empty(y['counts'].shape)
    for i in range(168):
        key = f'{i:03d}.npz'
        pose = archive.numeric('numeric/'+key, ('rgb', 'camera_cv', 'K_rgb', 't_s'))['camera_cv']
        obs = archive.numeric(key, ('dep', 'old', 'axes', 'loc'))
        require(np.array_equal(pose[4], pose[8]) and np.array_equal(ids[i, :, 4], obs['loc']),
                'ray mismatch')
        depth = archive.numeric('new'+key, ('fresh',))['fresh']
        g, n = intent.old_features(depth, ids[i], pose[8], obs['axes'])
        gap[i] = g.transpose(0, 2, 1)
        verify(gap[i], n.transpose(0, 2, 1), y['counts'][i])
    pin = intent.d.seal(out/'teacher.npz', dict(gap=gap, ids=ids))
    print(dump(out/'done.json', dict(script=digest(__file__), cache=b.a.s.CACHE, seg=b.a.SEG,
          panel=intent.d.RUNS['panel'][1], teacher=pin, cells=gap.size,
          radius=float(intent.d.Body.radius), eps=float(intent.d.EPS))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
