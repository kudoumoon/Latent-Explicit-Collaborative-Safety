"""M84. Query paths and frozen region exchanges on M83. Development evidence only."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from . import clock_replay as cr
from .sweep_clock import w, az, digest, pinned, seal, check, fw

METHODS = ('binary','shuffle','timed')


def replay(out,data,taps,original,core,site):
    ids,p = w.ir.public_inputs(data)
    check(pinned(out,taps)==w.bs.CACHE,'taps')
    meta = json.loads((taps/'done.json').read_bytes())
    with w.ig.pp.artifact(out,original,cr.PARENT,'window.npz') as raw:
        z = {k:raw[k][:39] for k in ('ids','fold','active_block','fixed_block','action',
                                       'use','end','component','pixel','baseline','reference')}
        scores = {k:raw['logits_'+k][:39] for k in METHODS}
        norm = np.stack([raw[f'native_{j}'] for j in range(4)])
        geometry = np.stack([raw[f'geo_{j}'] for j in range(4)])
        params = {k:np.stack([raw[f'{k}_{j}'] for j in range(4)]) for k in METHODS}
    with w.ig.pp.artifact(out,core,w.PARENT,'physical.npz') as base:
        check(all(np.array_equal(z[k],base[k][:39]) for k in
              ('ids','fold','active_block','fixed_block','component','baseline','reference')),'core')
        z.update(swaps=base['swaps'],alt=base['alt'])
    check(np.array_equal(ids[:39],z['ids']) and np.array_equal(ids[:39],np.arange(39)) and
          np.array_equal(p['action'][:39],z['action']) and
          np.array_equal(az.mf.exposure(z['action'],2)[0],z['use']),'motion')
    end = np.array([az.digest_frame(p,h) for h in range(39)])
    check(np.array_equal(z['end'],end),'endpoint')
    t = np.column_stack([np.ones(fw.BINS),2.*fw.TIME-1.])
    contents = {k:[] for k in METHODS}
    worst = 0.
    for i,f in enumerate(z['fold']):
        name = f'{i:03d}.pt'
        buf = w.field.core_taps.read(taps/name,meta['files'][name],meta['shape'][1:])
        early = torch.nn.functional.layer_norm(
            buf[2].float().reshape(1560,3,2048),(2048,)).reshape(1560,-1).double().numpy()
        native = w.s.hidden(buf)-early
        x = (native-norm[f,:-1])/norm[f,-1]
        loc,geo = cr.sc.centres(p['z'][i],p['k'][i],z['action'][i],z['use'][i])
        check(np.array_equal(loc,z['pixel'][i]),'actual addresses')
        # Use frozen training-fold statistics. No normalization on the scoring panel.
        a = z['action'][i]
        u = np.broadcast_to(fw.TIME,loc.shape[:2])
        g = np.stack([np.ones_like(u),u,u*u,np.maximum(u-.25,0.),np.maximum(u-.5,0.),
                      np.linalg.norm(a,axis=-1)[:,None]*u,a[:,0,None]*u,a[:,2,None]*u],-1)
        g = np.concatenate([g,(geo-geometry[f,:-1])/geometry[f,-1]],-1)
        for k in METHODS:
            beta = params[k][f]
            s = fw.body(beta,g,x,loc,t)
            worst = max(worst,float(abs(s-scores[k][i]).max()))
            check(worst<1.e-10 and np.array_equal(fw.distribution(s)[1]>=np.log(2.),
                  fw.distribution(scores[k][i])[1]>=np.log(2.)),'logit replay')
            contents[k].append(x@beta[g.shape[-1]:].reshape(-1,2)@t.T)
    # No privileged material mask until after the scoring replay.
    with w.ig.pp.artifact(out,site,w.ig.pp.SITE,'sites.npz') as ref:
        check(np.array_equal(ref['swap'],z['swaps']) and
              np.array_equal(ref['code'],z['fixed_block'].astype(int)+2*z['active_block']),'site')
        truth = w.hc.sc.gf.sc.cs.classify(ref['masks_active'][:,None],ref['lower_m'],ref['upper_m'])
    return z,truth,scores,{k:np.stack(v) for k,v in contents.items()},worst


def probability(s):
    return -np.expm1(-fw.distribution(s)[1])


def perturb(scores,delta):
    """scores [2,24]. delta is a per-segment unnormalized logit contribution."""
    result = scores+np.stack([-delta,delta],axis=-2)
    p = probability(result)
    effect = .5*((probability(scores)[0]-probability(scores)[1])-(p[...,0]-p[...,1]))
    return p,effect


def pieces(diff, shared, locations, masks):
    lookup = np.flatnonzero(shared)
    check(len(lookup)>0 and np.all(~masks | shared) and not (masks[0]&masks[1]).any(),'mask')
    # Common difference inside the whole visible active area. No truth pooling in inference.
    base = diff[lookup].mean(0)
    centred = diff-base
    rolled = centred.copy()
    rolled[lookup] = np.roll(centred[lookup],len(lookup)//2,axis=0)
    shift = np.arange(diff.shape[1])[:,None]
    gate = masks[:,locations]
    total = diff[locations,shift].mean(-1)
    parts = np.stack([(gate * m[locations,shift]).mean(-1) for m in
                      (diff,np.broadcast_to(base,diff.shape),centred,rolled)])
    check(np.allclose(parts[0]-parts[1],parts[2],rtol=0.,atol=1.e-12),'common component')
    rest = np.where(gate.any(0),0.,diff[locations,shift]).mean(-1)
    check(np.allclose(parts[0].sum(0)+rest,total,rtol=0.,atol=1.e-12),'partition')
    return parts,total,rest,gate


def strength(effect):
    # shape [pair,action,intervention,region]
    p = effect[:,0,:,0]
    nuisance = np.maximum(abs(effect[:,0,:,1]),abs(effect[:,1]).max(-1))
    return p-nuisance


def main(out,data,taps,original,core,site):
    torch.set_num_threads(3)
    z,truth,scores,content,err = replay(out,data,taps,original,core,site)
    h,a,j,_ = z['swaps'].T
    check(len(h)==90 and (z['end'][h]==z['end'][j]).all() and (z['fold'][h]==z['fold'][j]).all()
          and np.array_equal(z['pixel'][h],z['pixel'][j]) and
          np.array_equal(z['action'][h],z['action'][j]),'history alignment')
    good = np.flatnonzero(z['alt']>=0)
    check(len(good)==58,'alternative')
    shared = truth[h,a]!=3
    check(np.array_equal(shared,truth[j,a]!=3),'activity')
    two = w.s.region_masks(truth[h,a],truth[j,a],z['swaps'])[:,:2]
    four_shared,four = w.field.labels(truth,np.ones((39,1560),bool),z['swaps'],z['alt'],good)
    check(np.array_equal(shared[good],four_shared),'equal objects')
    results = {}
    private = {}
    for arm in METHODS:
        s = scores[arm]
        diff = content[arm][h]-content[arm][j]
        def query(i,r,mask):
            loc = z['pixel'][h[i],r]
            parts,total,rest,gate = pieces(diff[i],shared[i],loc,mask)
            before = s[[h[i],j[i]],r]
            changed,effect = perturb(before,parts)
            return dict(p=probability(before),after=changed,effect=effect,
                        all=perturb(before,total)[0],rest=perturb(before,rest)[0],
                        count=gate.sum(-1),unique=[len(np.unique(loc[g])) for g in gate])
        def panel(rows,kind):
            ledger = []
            for n,i in enumerate(rows):
                mask = two[i] if kind=='pair' else four[n]
                sub = [query(i,a[i],mask)]
                if kind=='cross':
                    sub.append(query(i,z['alt'][i],mask))
                ledger.append(sub)
            table = {k:np.array([[entry[k] for entry in row] for row in ledger]) for k in ledger[0][0]}
            for field,value in table.items():
                private[f'{arm}_{kind}_{field}'] = value
            return {k:v.tolist() for k,v in table.items()}
        results[arm] = dict(pair=panel(np.arange(90),'pair'),cross=panel(good,'cross'))
    sha = w.save(out,'region.npz',**private,swaps=z['swaps'],alt=z['alt'],fold=z['fold'])
    seal(out,files={'region.npz':sha},parent=cr.PARENT,core=w.PARENT,taps=w.bs.CACHE,
         inputs=digest(data/'done.json'),site=w.ig.pp.SITE,script=digest(Path(__file__)),
         err=err,report=results,swaps=z['swaps'].tolist(),alt=z['alt'].tolist(),
         component=z['component'][h].tolist(),scope='F3 frozen hidden exchanges only.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
