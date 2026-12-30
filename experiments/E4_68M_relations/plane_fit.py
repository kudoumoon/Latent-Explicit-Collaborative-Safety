"""M13c. OUT DATA GROUP PREP CAP TARGET OWNERS REFERENCE CACHE PARENT CLOCK.

Estimate a distribution of signed past displacements from public local observations.
The most likely historical address and the median motion need not coincide.
"""
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import material_edges, signature_fit as sf, ray_score, ray_motion, wide
from .train import f, setup, inputs, truth, seal, TARGET, OWNERS
from .witness import readout

TRAIN = ('geometry','rgb','hy','shifted')
ARMS = TRAIN + ('centre',)


class Panel(NamedTuple):
    edge: material_edges.Edges
    normal: torch.Tensor
    base: torch.Tensor
    valid: torch.Tensor
    bank: sf.tb.Bank


def mass(logit, mask):
    f.check(mask.any(-1).all(), 'unobserved query')
    return logit.masked_fill(~mask, -torch.inf).softmax(-1)


def ordered(x, w):
    # Matrix prefix sums avoid nondeterministic CUDA float cumsum.
    y, ids = x.sort(-1)
    p = w.gather(-1, ids)
    k = len(y[0])
    cumulative = p @ torch.ones(k, k, device=x.device, dtype=x.dtype).triu()
    return y, p, cumulative


def crps(x, w, observed):
    """E|X-y| - E|X-X'|/2 using adjacent spacings and the discrete CDF."""
    y, p, c = ordered(x, w)
    q = c[:, :-1]
    return ((y-observed[:, None]).abs()*p).sum(-1) - (y.diff() * q * (1.-q)).sum(-1)


def median(x, w):
    y, _, c = ordered(x, w)
    return y.gather(1, (c < .5).sum(-1, keepdim=True))[:, 0]


class Match(nn.Module):
    def __init__(self, arm):
        super().__init__()
        f.check(arm in TRAIN, 'input arm')
        self.arm = arm
        self.score = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 16),
                                   nn.SiLU(), nn.Linear(16, 1))

    def forward(self, panel, index):
        e = panel.edge
        h, t, s = index
        addr = e.addr[s]
        old = e.xyz[h[:,None],t[:,None],addr.clamp_min(0)]
        diff = old - e.xyzn[h,s,None]
        d = (diff*panel.normal[h,s,None]).sum(-1)
        geom = e.geometry[index]
        visual = (torch.zeros_like(geom[..., :3]) if self.arm=='geometry'
                  else getattr(e,self.arm)[index])
        signed = torch.asinh(d/sf.tb.RADIUS)
        features = torch.cat((geom,visual,signed[...,None],signed.abs()[...,None]),-1)
        logits = self.score(features).squeeze(-1)
        return d, mass(logits,e.valid[index])


def queries(valid):
    return valid[:,None].expand(-1,2,-1).nonzero(as_tuple=True)


def train(arm, panel, tr, mask, target, plan):
    dev = panel.base.device
    net = Match(arm).to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for rows,_ in plan:
        pos = np.searchsorted(tr,rows)
        f.check(np.array_equal(tr[pos],rows), 'train fold')
        used = mask[pos]
        counts = used.sum(-1)
        f.check((counts>0).all() and (used <= panel.valid[rows]).all(), 'active return')
        i,t,s = queries(used)
        h = torch.as_tensor(rows,device=dev)[i]
        d, w = net(panel,(h,t,s))
        observed = target[torch.as_tensor(pos,device=dev)[i],t,s]
        per = crps(d,w,observed)
        loss = (per/counts[i]).sum()/(2*len(rows))
        sf.fit.update(net,opt,loss)
        trace.append([float(loss.detach()),len(i)])
    f.check(len(trace)==wide.STEPS and np.isfinite(trace).all(),'training')
    return net.eval(),trace


@torch.no_grad()
def forecast(panel, source, model):
    ok, n = panel.valid, panel.normal
    delta = torch.zeros_like(panel.base[:,:2,:,0])
    choice = torch.full_like(delta, -1, dtype=torch.long)
    h,t,s = queries(ok)
    if model is None:
        delta[h,t,s] = (panel.base[h,t,s]*n[h,s]).sum(-1)
        choice[h,t,s] = s
    else:
        for j in range(0,len(h),4096):
            idx = tuple(a[j:j+4096] for a in (h,t,s))
            d,w = model(panel,idx)
            delta[idx] = median(d,w)
            choice[idx] = panel.edge.addr[idx[-1],w.argmax(-1)]
    f.check((choice>=0).all(1).equal(ok) and torch.isfinite(delta).all(), 'readout')
    motion = panel.base.clone()
    if model is not None:
        motion[:,:2] = delta[...,None]*n[:,None]
    b = panel.bank
    gap = torch.cat([sf.tb.clearance(b.xyz[i:i+4],motion[i:i+4],b.plane[i:i+4],b.action[i:i+4])
                     for i in range(0,len(ok),4)])
    support = (gap<-.001)*ok[:,None]*source.sigmoid()[:,None]
    return dict(delta=delta.cpu(),choice=choice.short().cpu(),support=support.cpu(),
                source=source.cpu(),valid=ok.cpu())


def store(records, rows, pred, fixed, law, common):
    peak = pred['support'].amax(-1)[...,None]
    values = dict(**pred,**readout(peak,fixed,law),fixed=fixed,
                  fixed_law_risk=readout(peak,fixed,common)['risk'])
    for k,v in values.items():
        if k not in records:
            records[k] = np.empty_like(v.numpy())
        records[k][rows] = v[rows].numpy()


def main(out,data,group,prep,cap,target,owners,ref,cache,parent,clock):
    dev = setup()
    for path,key in [(ref,sf.curve_score.FIXED_FROM),(cache,sf.CACHE),(parent,sf.PARENT),
                     (clock,ray_score.CLOCK)]:
        f.check(sf.curve.pinned(out,path)==key,'reference edition')
    root,old,material = [json.loads((path/'done.json').read_bytes()) for path in (ref,parent,clock)]
    info = inputs(prep,cap)
    f.check(old['public']==info['public']==material['public'] and old['cache']==sf.CACHE
            and f.sha(clock/'material.npz')==material['files']['material.npz'], 'editions')
    public,groups,masks,_ = wide.read(data,group)
    code = truth(target,owners)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'],public['action'][:39]),'action roster')
        bank = sf.tb.build(src,dev)
        v = ray_motion.estimate(src)
        edge = material_edges.build(src,sf.core_taps.load(cache,dev,producer='m68taps1'))
    torch.cuda.empty_cache()
    panel = Panel(edge,torch.as_tensor(v.normal,device=dev,dtype=torch.float32),
                  torch.as_tensor(v.motion['normal'],device=dev,dtype=torch.float32),
                  torch.as_tensor(v.mask['normal'],device=dev),bank)
    files,curves = {},{}
    for seed in f.SEEDS:
        fixed = sf.curve.anchor(ref,root,seed)
        records = {a:{} for a in ARMS}
        seen = np.zeros(39,int)
        for k,m in enumerate(masks):
            tr,te = (np.flatnonzero(m[q]) for q in ('core','test_core'))
            f.check(np.array_equal(np.sort(np.r_[tr,te]),np.arange(39)),'partition')
            with np.load(clock/'material.npz') as labels:
                mask = torch.as_tensor(labels['mask'][tr],device=dev)
                true_d = labels['past'][tr,:2]-v.point[tr,None]
                normal_d = (true_d*v.normal[tr,None]).sum(-1)
                response = torch.as_tensor(normal_d,dtype=torch.float32,device=dev)
            plan = wide.schedule(groups,m,seed,k)['core']
            geo = sf.recover(parent,old,seed,k,'geometry',tr,te,dev)
            with torch.no_grad():
                source = torch.cat([geo(None,bank.batch(slice(i,i+6)))[0] for i in range(0,39,6)])
            laws = {}
            for a in ARMS:
                net = None
                if a in TRAIN:
                    torch.manual_seed(seed)
                    net,trace = train(a,panel,tr,mask,response,plan)
                pred = forecast(panel,source,net)
                laws[a] = sf.curve.calibrate(-sf.tb.RADIUS*pred['support'][tr].amax(-1),code[tr])
                store(records[a],te,pred,fixed,laws[a],laws['geometry'])
                if net is not None:
                    tag = f'{a}_{seed}_{k}'
                    sf.fit.nested.save(out,tag+'.pt',net,trace,tr,files,seed=seed,fold=k,
                                       arm=a,test=te.tolist(),readout=laws[a])
                    curves[tag] = trace
                    print(tag,trace[-1],flush=True)
            seen[te] += 1
        f.check((seen==1).all(),'OOF coverage')
        for a,row in records.items():
            f.check(all(np.isfinite(x).all() for x in row.values()),'finite OOF')
            name = f'{a}_{seed}.npz'
            with (out/name).open('xb') as stream:
                np.savez_compressed(stream,**row)
            files[name] = f.sha(out/name)
    with (out/'training.json').open('x') as stream:
        json.dump(curves,stream,allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out,architecture='NormalMatch',seeds=f.SEEDS,arms=ARMS,steps=wide.STEPS,files=files,
         group=wide.GROUP,dataset=wide.DATA,public=info['public'],parent=sf.PARENT,
         clock=ray_score.CLOCK,site=sf.probe_edit.SITE,target=TARGET,owners=OWNERS,
         fixed_from=sf.curve_score.FIXED_FROM,cache=sf.CACHE,peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
