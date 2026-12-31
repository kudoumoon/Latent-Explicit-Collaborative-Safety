"""M15d. Conditional within-history and within-action likelihoods on M15b nominations.
OUT DATA GROUP PREP TARGET OWNERS GRID PARENT IDENTITY LABELS CACHE BASE
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import claim_fit as cf, first_claim as fc, signature_fit as sf, wide_score
from .train import f, truth, setup, seal, TARGET, OWNERS

MODES = ('repeat', 'paired', 'shuffle', 'endpoints', 'history', 'action')


def groups(rows, action, code, device):
    """Columns: unique class first, then opposite class. No group in the forward pass."""
    f.check(len(rows) % 3 == 0 and np.array_equal(rows.reshape(-1, 3) % 3,
            np.broadcast_to(np.arange(3), (len(rows)//3, 3))) and
            np.array_equal(rows, (rows[::3,None]+np.arange(3)).ravel()), 'whole triples')
    f.check(np.array_equal(action, action[::3].repeat(3, 0)), 'same candidate bank')
    use = code % 2 == 0
    f.check(np.array_equal(use, use[::3].repeat(3, 0)), 'fixed labels')
    lookup = np.full_like(code, -1, dtype=int)
    lookup[use] = np.arange(use.sum())
    batches = []
    for h in range(0, len(rows), 3):
        for a in np.flatnonzero(use[h]):
            flag = code[h:h+3, a] == 2
            if flag.sum() in (1, 2):
                minority = flag if flag.sum() == 1 else ~flag
                order = np.r_[np.flatnonzero(minority),np.flatnonzero(~minority)]
                batches.append(('history', 1 if flag.sum()==1 else -1,
                                lookup[h:h+3, a][order]))
        for a, b in wide_score.score.equal_alt(action[h]):
            for j in range(h,h+3):
                if use[j,a] and use[j,b] and code[j,a] != code[j,b]:
                    pair = [a,b] if code[j,a]==2 else [b,a]
                    batches.append(('action', 1, lookup[j,pair]))
    result, counts = {}, {}
    for kind in ('history','action'):
        ids = [(sgn, idx) for key,sgn,idx in batches if key == kind]
        f.check(len(ids)>0, 'empty relationship group')
        sign, actual = map(np.asarray,zip(*ids))
        shuffled = actual.copy()
        for flag in (-1,1):
            ids = np.flatnonzero(sign==flag)
            if len(ids):
                neg = slice(1,None) if flag == 1 else slice(0,1)
                shuffled[ids,neg] = actual[np.roll(ids, max(1,len(ids)//2)),neg]
        f.check((actual>=0).all() and np.array_equal(np.sort(shuffled,0),np.sort(actual,0)),
                'unmatched endpoints')
        result[kind] = tuple(torch.as_tensor(v,device=device) for v in (sign,actual,shuffled))
        counts[kind] = dict(n=len(sign), minority_positive=int((sign==1).sum()),
                            unaltered=int((shuffled==actual).all(1).sum()))
    return result, counts


def auxiliary(score, batch):
    sign, actual, shuffled = batch
    logits = score[:, actual]*sign[None,:,None]
    logits_bad = score[:, shuffled]*sign[None,:,None]
    conditional = -logits.log_softmax(-1)[...,0].mean(1)
    permuted = -logits_bad.log_softmax(-1)[...,0].mean(1)
    marginal = .5*(F.softplus(-logits[...,0])+F.softplus(logits[...,1:]).mean(-1)).mean(1)
    return conditional, permuted, marginal


def loss(logits, target, matches):
    logp = logits.log_softmax(-1)
    active = torch.logsumexp(logp[...,1:], -1)
    marginal = torch.where(target == 0, logp[...,0], active)
    exact = logp.gather(-1, target.clamp_min(0)[None,:,None].expand(len(MODES),-1,-1))[...,0]
    primary = -torch.where(target[None] >= 0, exact, marginal).mean(-1)
    odds = torch.logsumexp(logits[...,1:], -1)-logits[...,0]
    h = auxiliary(odds, matches['history'])
    a = auxiliary(odds, matches['action'])
    add = torch.stack([primary.new_zeros(()), (h[0][1]+a[0][1])*.5,
                       (h[1][2]+a[1][2])*.5, (h[2][3]+a[2][3])*.5, h[0][4], a[0][5]])
    return primary+add


def learn(x, chosen, local, member, code, seed, matches):
    use = code % 2 == 0
    target = fc.targets(chosen,local,member,code)[use]
    f.check((target==1).any() and (target==0).any(),'training claims')
    present, features = chosen[use] >= 0, x[:,use]
    torch.manual_seed(seed)
    model = fc.Parallel().to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for _ in range(fc.STEPS):
        per = loss(model(features,present),target,matches)
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        opt.step()
        trace.append(per.detach())
    values = torch.stack(trace)
    f.check(torch.isfinite(values).all() and all(torch.isfinite(p).all() for p in model.parameters()),
            'nonfinite training')
    return model.eval(),values.cpu().tolist()


def main(out,data,group,prep,target,owners,grid,parent,identity,labels,cache,base):
    dev = setup()
    for path, pin in ((grid, cf.fit.GRID), (parent, cf.draw.PARENT), (identity, sf.PARENT),
                      (labels, sf.LABELS), (cache, sf.CACHE), (base, cf.BASE)):
        f.check(sf.curve.pinned(out,path)==pin, 'input receipt')
    f.check(f.sha(prep/'public.npz')==cf.fit.witness_score.PUBLIC, 'public edition')
    meta, old, lab, reference = [json.loads((d/'done.json').read_bytes())
                                 for d in (grid, identity, labels, base)]
    masks, bank, motion, valid, normal, tokens, intrinsics, depth = cf.frozen_data(
        prep,data,group,cache,dev)
    code = truth(target, owners)
    with np.load(prep/'public.npz') as src:
        commands = src['action']
    summary, files = {}, {}
    for seed in f.SEEDS:
        for arm in fc.ARMS:
            rank = f'{arm}_rank_{seed}.npz'
            f.check(f.sha(base/rank) == reference['files'][rank], 'M14b supports')
            with np.load(base/rank) as z:
                frozen = {k:z[k] for k in ('fixed','source','support')}
            row = {m+'_'+suffix: np.full((*code.shape,3),np.nan,np.float32)
                   for m in fc.MODES for suffix in ('prob','blank')}
            row['pick'] = np.full(code.shape,-2,np.int64)
            seen = np.zeros(len(code),int)
            with cf.draw.check_npz(grid,meta,arm,seed) as z:
                for k,mask in enumerate(masks):
                    tr,te = [np.flatnonzero(mask[name]) for name in ('core','test_core')]
                    q = cf.fit.grid_rows(z,k,tr,te,dev)
                    geo = sf.recover(identity,old,seed,k,'geometry',tr,te,dev)
                    pick, x = cf.features(geo,bank,normal,motion,valid,q,tokens,intrinsics,depth,
                                          arm,te,frozen)
                    # Every loss sees exactly the same candidate-conditioned M15b content.
                    x = x[fc.MODES.index('content')][None].expand_as(x).contiguous()
                    local = sf.fold_labels(labels,lab,tr,k,dev)
                    with np.load(labels/f'train_{k}.npz') as data_file:
                        member = torch.as_tensor(data_file['active'],device=dev)
                    match, count = groups(tr,commands[tr],code[tr],dev)
                    net,trace = learn(x[:,tr],pick[tr],local,member,
                                      torch.as_tensor(code[tr],device=dev),seed,match)
                    cf.forecast(net,x,pick,te,row)
                    tag = f'{arm}_{seed}_{k}'
                    sf.fit.nested.save(out,tag+'.pt',net,trace,tr,files,arm=arm,seed=seed,
                                       fold=k,test=te.tolist())
                    summary[tag] = dict(groups=count,final=trace[-1])
                    seen[te] += 1
                    print(tag,count,flush=True)
            f.check((seen==1).all() and (row['pick'] >= -1).all()
                    and all(np.isfinite(v).all() for v in row.values()), 'fold coverage')
            records = {m+'_'+suffix: row[oldname+'_'+suffix]
                       for m,oldname in zip(MODES,fc.MODES,strict=True)
                       for suffix in ('prob','blank')}
            name = f'{arm}_{seed}.npz'
            with (out/name).open('xb') as fp:
                np.savez_compressed(fp,fixed=frozen['fixed'],pick=row['pick'],**records)
            files[name] = f.sha(out/name)
    seal(out,architecture='ContrastClaim',arms=fc.ARMS,modes=MODES,seeds=f.SEEDS,
         base=cf.BASE,grid=cf.fit.GRID,parent=cf.draw.PARENT,labels=sf.LABELS,identity=sf.PARENT,
         group=cf.wide.GROUP,data=cf.wide.DATA,files=files,summary=summary,steps=fc.STEPS,
         target=TARGET,owners=OWNERS,cache=sf.CACHE,public=cf.fit.witness_score.PUBLIC,
         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
