"""Read-only M76 audit. Use routing, M73 cache, taps, expansion data, sites and M75 split."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68M_relations import event_witness as w
from experiments.E4_68M_relations.witness_distribution import PINS


def main(job, cache, taps, data, site, split):
    check = w.check
    digest = w.digest
    meta = json.loads((job/'done.json').read_bytes())
    check(meta['split']==digest(split/'done.json')==PINS['split'] and
          meta['taps']==digest(taps/'done.json')==w.bs.CACHE and
          meta['cache']==digest(cache/'done.json')==w.scale.CACHE and
          meta['site']==digest(site/'done.json')==w.ig.pp.SITE and
          meta['inputs']==digest(data/'done.json'), 'assets')
    for d, name in [(job,'routing.npz'),(cache,'geometry.npy'),(site,'sites.npz'),(split,'distribution.npz')]:
        check(digest(d/name)==json.loads((d/'done.json').read_bytes())['files'][name],name)
    ids, public = w.ir.public_inputs(data)
    all_g = np.load(cache/'geometry.npy',allow_pickle=False)
    manifest = json.loads((taps/'done.json').read_bytes())

    def grid(i):
        name = f'{i:03d}.pt'
        raw = w.field.core_taps.read(taps/name,manifest['files'][name],manifest['shape'][1:])
        x = raw[-1].float().reshape(1560,3,2048)
        return torch.nn.functional.layer_norm(x,(2048,)).double().numpy().reshape(1560,-1)

    results = []
    with (np.load(site/'sites.npz',allow_pickle=False) as truth,
          np.load(job/'routing.npz',allow_pickle=False) as z,
          np.load(split/'distribution.npz',allow_pickle=False) as gate):
        for i,(h,k,a,_,_) in enumerate(meta['pairs'][:90]):
            if h not in (10,22,34) or (a and (h,a)!=(10,22)):
                continue
            f = z['fold'][h]
            check(f==z['fold'][k] and ids[h]==h and ids[k]==k,'pair')
            co, norm = z[f'ratio_coef_{f}'], z[f'ratio_norm_{f}']
            key, scale = gate[f'split_coef_{f}'][53:].reshape(-1,4), gate[f'split_norm_{f}'][-1]
            gkey = z[f'selector_{f}'][53:]
            x,y = grid(h), grid(k)
            g = np.r_[1.,(all_g[h,a]-norm[:51])/norm[51]]@co[:52]
            obs = w.ap.ray_motion.estimate({**{key: val[h:h+1] for key,val in public.items()},
                                            'valid':public['z'][h:h+1]>0.})
            q = w.field.query(obs.point[0],obs.valid[0],obs.action[0])[a]
            kernels = np.column_stack([np.ones(1560),(q/(1.-q.sum(-1,keepdims=True))).T])

            def score(key_grid, value_grid):
                bias = ((np.column_stack([np.ones(1560),key_grid/scale])@key-gkey)*kernels).sum(-1)
                weights = q*np.exp(bias)
                weights *= q.sum(-1,keepdims=True)/weights.sum(-1,keepdims=True)
                local = weights@(value_grid-value_grid.mean(0))
                return g+local.ravel()@co[52:]/norm[-1]

            common = truth['masks_active'][h] & truth['masks_active'][k] & (truth['lower_m'][k,a]>.001)
            before = score(x,x)
            check(abs(before-z['score_ratio'][h,a])<1.e-8,'raw pre')
            for j, mask in enumerate((truth['upper_m'][h,a]<-.001,truth['lower_m'][h,a]>.001)):
                changed = np.where((common & mask)[:,None],y,x)
                values = [score(changed,x),score(x,changed),score(changed,changed)]
                check(np.allclose(values,z['exchange_ratio'][i,j,:,0],atol=1.e-8,rtol=0.),'raw edits')
                results.append([i,h,k,a,j,float(before),*map(float,values)])
    check({(r[1],r[3]) for r in results}=={(10,0),(10,22),(22,0),(34,0)},'replay coverage')
    print(json.dumps(results))


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path,sys.argv[1:]))
