"""M65. OUT DATA BANK. Freeze label-free action exposures for all M50 rows."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit

from . import event_integral as ig
from .leverage import check, digest, load, seal

hc = ig.hc


def exposure(point, action, offset, prior, valid):
    loc = np.flatnonzero(valid)
    check(len(loc) and np.isfinite(prior).all() and (prior >= 0.).all() and
          (prior <= 1.).all(), 'prior or coverage')
    path = hc.history(point[loc], offset[:, loc].astype(float))
    gap = ig.ev.mg.clearance(path, action)
    value = prior[loc, None, None]*expit((-.001-gap)/.02)
    check(value.shape == (len(loc), 4, len(action)) and np.isfinite(value).all(), 'weights')
    out = np.zeros((len(valid), 4, len(action)))
    out[loc] = value
    return out


def main(out, data, bank):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    obs = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    files = {}
    with load(out, bank, hc.sc.gf.BANK) as src:
        index = src['index']
        check(np.array_equal(index, hc.sc.gf.gb.roster(src['fold'])) and
              np.array_equal(ids, src['ids']), 'bank alignment')
        prior = src['source'].astype(float).mean(1)
        valid = src['valid']
        for arm in ('hy', 'geometry'):
            name = arm+'.npy'
            offset = src[arm+'_offset']
            check(not (out/name).exists(), name)
            volume = np.lib.format.open_memmap(out/name, mode='w+', dtype=np.float64,
                                                shape=(len(index), 1560, 4, 34))
            for j, (i, k) in enumerate(index):
                volume[j] = exposure(obs.point[i], obs.action[i], offset[j], prior[j], valid[i])
                if j % 40 == 0:
                    print(arm, j+1, flush=True)
            volume.flush()
            del volume
            files[name] = digest(out/name)
    seal(out, files=files, script=digest(Path(__file__)), bank=hc.sc.gf.BANK,
         inputs=digest(data/'done.json'), rows=len(index), scope='Development. No labels.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
