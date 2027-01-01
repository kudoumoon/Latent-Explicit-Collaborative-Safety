"""Independently reconstruct M75 joint scores on the two M74 original requests.

Use the private inputs in this order: M75 joint, M73 cache, M7 taps,
M3 data, M10 sites. Run from the research repository with PYTHONPATH=. and src.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68M_relations import event_witness as w


def main(job, cache, taps, data, site):
    check = w.check
    digest = w.digest
    check(digest(job/'done.json') == '7afea13bc3a1609dddb11a6944699292ab37d33a35c24cd106f67611b218fc51' and
          digest(taps/'done.json') == w.bs.CACHE and digest(cache/'done.json') == w.scale.CACHE
          and digest(site/'done.json') == w.ig.pp.SITE, 'inputs')
    for d, name in [(job,'distribution.npz'),(cache,'geometry.npy'),(site,'sites.npz')]:
        check(digest(d/name) == json.loads((d/'done.json').read_bytes())['files'][name], name)
    ids, public = w.ir.public_inputs(data)
    all_g = np.load(cache/'geometry.npy',allow_pickle=False)
    manifest = json.loads((taps/'done.json').read_bytes())
    results = []
    with np.load(site/'sites.npz',allow_pickle=False) as truth, np.load(job/'distribution.npz',allow_pickle=False) as z:
        for h, k in [(34,33),(34,35),(22,21),(22,23)]:
            f = z['fold'][h]
            check(f == z['fold'][k] and ids[h] == h and ids[k] == k, 'pair')
            co, norm = z[f'joint_coef_{f}'], z[f'joint_norm_{f}']
            def grid(i):
                name = f'{i:03d}.pt'
                raw = w.field.core_taps.read(taps/name,manifest['files'][name],manifest['shape'][1:])
                x = raw[-1].float().reshape(1560,3,2048)
                hidden = torch.nn.functional.layer_norm(x,(2048,)).double().numpy().reshape(1560,-1)
                return np.column_stack([np.ones(1560),hidden/norm[-1]])
            x, y = grid(h), grid(k)
            g = np.r_[1.,(all_g[h,0]-norm[:51])/norm[51]]@co[:52]
            obs = w.ap.ray_motion.estimate({**{key: val[h:h+1] for key,val in public.items()},
                                            'valid':public['z'][h:h+1]>0.})
            q = w.field.query(obs.point[0],obs.valid[0],obs.action[0])[0]
            # Recover the *unnormalized* kernel from M72's 1 + sum convention.
            kernels = np.column_stack([np.ones(1560),(q/(1.-q.sum(-1,keepdims=True))).T])
            def score(raw):
                logits = np.sum((raw@co[53:].reshape(-1,4))*kernels,axis=1)
                return g+np.log(np.exp(co[52])+np.exp(logits).mean())
            pos = (truth['upper_m'][h,0] < -.001) & (truth['lower_m'][k,0] > .001)
            neg = (truth['lower_m'][h,0] > .001) & (truth['lower_m'][k,0] > .001)
            before = score(x)
            check(abs(before-z['joint'][h,0]) < 1.e-9, 'raw replay')
            results.append([h,k,float(before),float(score(np.where(pos[:,None],y,x))),
                            float(score(np.where(neg[:,None],y,x)))])
    print(json.dumps(results))


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path,sys.argv[1:]))
