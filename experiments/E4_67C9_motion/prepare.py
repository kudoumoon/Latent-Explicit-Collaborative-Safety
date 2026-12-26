"""Trusted, label-free dispatch. Separate numeric inputs for HY and depth controls."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(file, data):
    with file.open('x') as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def canon(a):
    # Same direction/scale order across every history, independent of group identity.
    q = np.lexsort((a[:, 0], a[:, 2]))
    require(a.shape == (34, 3) and len(np.unique(a, axis=0)) == 34, 'actions')
    return q


def main(root, out):
    hy, physical = out/'vision', out/'geo'
    hy.mkdir()
    physical.mkdir()
    lookup, images, depths = {}, {}, {}
    rng = np.random.default_rng(90453)
    for split in ('train', 'dev'):
        d = Development(root, split=split)
        rows = list(d.roster('counterfactual'))
        rng.shuffle(rows)
        for r in rows:
            i = f'{len(lookup):03d}'
            x = d.read('counterfactual', r['trial'], depth=True)
            a = x['actions_m']
            order = canon(a)
            require(np.array_equal(a[order], a[::-1][canon(a[::-1])]), 'order invariance')
            k = {key: x[key] for key in ('K_rgb', 'camera_cv', 't_s')}
            v = hy/(i+'.npz')
            g = physical/(i+'.npz')
            with v.open('xb') as f:
                np.savez(f, **k, rgb=x['rgb'])
            with g.open('xb') as f:
                np.savez(f, **k, depth_m=x['depth_m'], actions_m=a[order])
            lookup[i] = dict(trial=r['trial'], split=split, order=order.tolist())
            images[i], depths[i] = sha(v), sha(g)
            if len(lookup) % 20 == 1:
                print('prepared', len(lookup), flush=True)
    require(len(lookup) == 321 and lookup['230']['split'] == 'train'
            and lookup['231']['split'] == 'dev', 'coverage')
    save(hy/'index.json', images)
    save(physical/'index.json', depths)
    save(out/'private.json', lookup)
    save(out/'done.json', dict(vision=sha(hy/'index.json'), geo=sha(physical/'index.json'),
                               mapping=sha(out/'private.json'), histories=len(lookup)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
