"""B6. Bind one RGB trajectory and the common terminal depth to a proposal."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from . import background
from .panels import check
from .ray_extract import _npz, CAL, PINS, KEYS
from .paired_check import _calibration
from .intake import digest, dump

METHODS = ('warp', 'patch', 'mean', 'mask', 'raw', 'median')


def one(job):
    prep, key, vpin, gpin = job
    a = _npz(prep/'geo'/(key+'.npz'), gpin, (*CAL, 'depth_m', 'actions_m'))
    b = _npz(prep/'vision'/(key+'.npz'), vpin, (*CAL, 'rgb'))
    require(all(np.array_equal(a[k], b[k]) for k in CAL), 'B6 calibration')
    k, pose, _ = _calibration(*(b[t] for t in CAL))
    # Independent copy so the scoring kernel cannot index another time.
    z = a['depth_m'][-1].copy()
    del a
    scores = background.rank(b['rgb'], z, k, pose)
    require(set(scores) == set(METHODS) and all(
        s.shape == (18720,) and s.dtype == np.float64 and np.isfinite(s).all()
        and (((s >= 0.) & (s <= 1.)) | (s == -1.)).all() for s in scores.values()), 'B6 methods')
    return key, scores


def main(out, prep):
    info = check(prep, PINS['prep1'])

    def ledger(name):
        path = prep/name/'index.json'
        require(digest(path) == info[name], 'C9 '+name)
        return json.loads(path.read_bytes())
    gp, vp = ledger('geo'), ledger('vision')
    data = {k: np.empty((321, 18720)) for k in METHODS}
    jobs = [(prep, k, vp[k], gp[k]) for k in KEYS]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        for i, (key, d) in enumerate(pool.map(one, jobs)):
            require(key == KEYS[i], 'B6 dispatch')
            for k, x in d.items():
                data[k][i] = x
            if (i+1) % 30 == 0:
                print('sealed inputs ranked', i+1, flush=True)
    with (out/'rank.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    dump(out/'done.json', dict(scores=digest(out/'rank.npz'), source=PINS['prep1'], workers=4))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
