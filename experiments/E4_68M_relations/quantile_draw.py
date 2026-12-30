"""M14a. Reconstruct M13c and sweep a fixed grid of paired marginal quantiles.

OUT DATA GROUP PREP CACHE PARENT. No evaluation mask is used to generate a path.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import plane_fit as pf, wide, ray_motion, material_edges as edges, witness_score
from .train import f, setup, seal

PARENT = 'd84eed13eac2560f75f59127ad4a9fea7a9f5e3e5726443a328f8c7cfd95bbbe'
K = 9


def levels(x, w, k=K):
    """Equal-mass midpoint interpolation by inverse discrete CDF, including ties."""
    f.check(k > 0 and k % 2 == 1 and x.shape == w.shape and x.ndim == 2, 'quantile axes')
    y, _, c = pf.ordered(x,w)
    q = (torch.arange(k,device=x.device,dtype=x.dtype)+.5)/k
    return y.gather(1,(c[:,:,None]<q).sum(1))


@torch.no_grad()
def retrieve(panel, net):
    h,t,s = pf.queries(panel.valid)
    paths = panel.base.new_zeros((*panel.base[:,:2,:,0].shape,K))
    for j in range(0,len(h),4096):
        idx = tuple(v[j:j+4096] for v in (h,t,s))
        d,w = net(panel,idx)
        paths[idx] = levels(d,w)
    f.check(torch.isfinite(paths).all() and (paths.diff() >= 0).all(),'ordered quantiles')
    return paths


def evaluate(bank, normal, base, q, valid):
    """All combinations, last axes 24 and 36. Historical 42 stays intact."""
    k = q.shape[-1]
    f.check(q.shape == (len(base),2,base.shape[2],k) and k % 2 == 1,'two clocks')
    bits = torch.empty((*bank.gap.shape[:3],k,k),device=q.device,dtype=torch.bool)
    for l in range(0,len(q),4):
        s = slice(l,l+4)
        b = bank.batch(s)
        for a in range(k):
            # Vectorize over the 36-frame quantile. Keep each history's own clock.
            n = len(q[s])
            move = base[s,None].expand(n,k,-1,-1,-1).clone()
            move[:,:,0] = q[s,0,:,a,None][:,None]*normal[s,None]
            move[:,:,1] = q[s,1].transpose(1,2)[...,None]*normal[s,None]
            gap = pf.sf.tb.clearance(b.xyz.repeat_interleave(k,0),move.flatten(0,1),
                                     b.plane.repeat_interleave(k,0),b.action.repeat_interleave(k,0))
            bits[s,:,:,a,:] = (gap<-.001).view(n,k,*gap.shape[1:]).permute(0,2,3,1)
    return bits & valid[:,None,:,None,None]


def encode(bits):
    b = bits.reshape(-1,bits.shape[-1]**2)
    i = np.flatnonzero(b.any(1))
    return i.astype(np.int32), np.packbits(b[i],axis=1)


def restore(parent,meta,arm,seed,k,tr,te,dev):
    tag = f'{arm}_{seed}_{k}'
    ck = pf.sf.witness_edit.checkpoint(parent,meta,tag,tr,te)
    f.check((ck['arm'],ck['seed'],ck['fold'])==(arm,seed,k),'partition')
    net = pf.Match(arm)
    net.load_state_dict(ck['state'],strict=True)
    return net.eval().requires_grad_(False).to(dev)


def check_npz(parent,meta,arm,seed):
    name = f'{arm}_{seed}.npz'
    f.check(f.sha(parent/name)==meta['files'][name],'sealed prediction')
    return np.load(parent/name)


def main(out,data,group,prep,cache,parent):
    dev = setup()
    pinned = pf.sf.curve.pinned
    f.check(pinned(out,cache)==pf.sf.CACHE and pinned(out,parent)==PARENT
            and f.sha(prep/'public.npz')==witness_score.PUBLIC,'M13c inputs')
    meta = json.loads((parent/'done.json').read_bytes())
    public,_,masks,_ = wide.read(data,group)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'],public['action'][:39]),'motion roster')
        bank = pf.sf.tb.build(src,dev)
        v = ray_motion.estimate(src)
        e = edges.build(src,pf.sf.core_taps.load(cache,dev,producer='m68taps1'))
    torch.cuda.empty_cache()
    normal = torch.as_tensor(v.normal,device=dev,dtype=torch.float32)
    valid = torch.as_tensor(v.mask['normal'],device=dev)
    base = torch.as_tensor(v.motion['normal'],device=dev,dtype=torch.float32)
    panel = pf.Panel(e,normal,base,valid,bank)
    files,stats = {},{}
    for seed in f.SEEDS:
        for arm in pf.TRAIN:
            name = f'{arm}_{seed}.npz'
            with check_npz(parent,meta,arm,seed) as z:
                saved = {k:z[k] for k in ('valid','delta','source','support')}
            f.check(np.array_equal(saved['valid'],v.mask['normal']),'validity')
            seen = np.zeros(39,int)
            q = base.new_empty((39,2,1560,K))
            values = {}
            for k,mask in enumerate(masks):
                tr,te = (np.flatnonzero(mask[a]) for a in ('core','test_core'))
                net = restore(parent,meta,arm,seed,k,tr,te,dev)
                p = retrieve(panel,net)
                q[te] = p[te]
                seen[te] += 1
                # Subsequent learning must use the matching training fold, never other OOF models.
                values[f'train{k}'] = p[tr].cpu().numpy()
                values[f'rows{k}'] = tr
            f.check((seen==1).all() and np.array_equal(q[...,K//2].cpu().numpy(),saved['delta']),
                    'OOF median mismatch')
            bits = evaluate(bank,normal,base,q,valid)
            identity = torch.as_tensor(saved['source'],device=dev).sigmoid()
            support = bits[...,K//2,K//2]*identity[:,None]
            f.check(np.array_equal(support.cpu().numpy(),saved['support']), 'median support')
            idx, packed = encode(bits.cpu().numpy())
            values.update(index=idx,packed=packed,q=q.cpu().numpy())
            with (out/name).open('xb') as fp:
                np.savez_compressed(fp,**values)
            files[name] = f.sha(out/name)
            stats[name] = dict(nonempty=len(idx),median=int((support>0).sum()),
                               counts=[int((seen==1).sum()),int(valid.sum())])
            print(name,stats[name],flush=True)
            del bits,values
    seal(out,architecture='QuantileGrid',parent=PARENT,public=witness_score.PUBLIC,
         files=files,group=wide.GROUP,data=wide.DATA,seeds=f.SEEDS,arms=pf.TRAIN,k=K,stats=stats,
         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
