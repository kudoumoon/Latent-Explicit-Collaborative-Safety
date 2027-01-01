"""Verify M64 weighted pairings from original development inputs with a second construction."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from experiments.E4_68M_relations import event_integral as ig

hc = ig.hc


def read(folder, file, pin):
    ig.check(ig.digest(folder/'done.json') == pin, 'receipt')
    meta = json.loads((folder/'done.json').read_bytes())
    ig.check(ig.digest(folder/file) == meta['files'][file], 'hash')
    return np.load(folder/file, allow_pickle=False)


def verify(data, bank, run, pin):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    with read(bank, 'cases.npz', hc.sc.gf.BANK) as c, read(run, 'predictions.npz', pin) as z:
        keep = np.flatnonzero(np.isin(ids, z['ids']))
        ig.check(np.array_equal(ids[keep], z['ids']) and np.array_equal(c['ids'], ids), 'alignment')
        index = c['index']
        take = np.flatnonzero(index[:, 1] == c['fold'][index[:, 0]])[keep]
        ok, source = c['valid'][keep], c['source'][take].astype(float).mean(1)
        offsets, sim = c['hy_offset'][take].astype(float), c['hy_appearance'][take]
        saved = z['raw_moment']
        x = {k: v[ids[keep]] for k, v in public.items()}
        obs = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
        err = np.zeros(4)
        count = 0
        for h, mask in enumerate(ok):
            d = offsets[h][:, mask]
            s = sim[h][:, mask].transpose(1, 0, 2).reshape(mask.sum(), 6)
            path = hc.history(obs.point[h, mask], d)
            gap = ig.ev.mg.clearance(path, obs.action[h])
            val = expit((-.001-gap)/.02)*source[h, mask, None, None]
            direction = d[2]@obs.action[h].T
            for a, k in np.ndindex(34, 4):
                w = val[:, k, a]
                p = w/w.sum()
                u = direction[:, a]
                # Intersect two partitions by explicitly sorting all distinct breakpoints.
                cdf = np.cumsum(p)
                cdf /= cdf[-1]
                edges = np.unique(np.r_[0., 1., .5, cdf, (cdf+.5) % 1.])
                mids = .5*(edges[1:]+edges[:-1])
                left = np.searchsorted(cdf, mids, side='left')
                right = np.searchsorted(cdf, (mids+.5) % 1., side='left')
                weight = np.diff(edges)
                def diff(idx):
                    return abs(np.bincount(idx, weights=weight, minlength=len(p))-p).max()
                g = w.sum()/(1.+w.sum())
                same = g*((p*u)@s-(p@u)*(p@s))
                rot = g*((weight*u[left])@s[right]-(p@u)*(p@s))
                err = np.maximum(err, [diff(left), diff(right),
                                      abs(same-saved[h, a, k, -12:-6]).max(),
                                      abs(rot-saved[h, a, k, -6:]).max()])
                count += 1
        print(count, err.tolist())
        ig.check(count == 12104 and np.max(err) < 1.e-10, 'replay')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:4]), sys.argv[4])
